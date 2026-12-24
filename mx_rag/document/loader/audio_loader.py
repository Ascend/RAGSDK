import base64
import math
import os
import re
from typing import Iterator

import av
import soundfile as sf
import numpy as np
from io import BytesIO

from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from pydub import AudioSegment


from pathlib import Path

from tqdm import tqdm

from mx_rag.llm import AudioTextLLM


AUDIO_TARGET_SAMPLE_RATE = 16000
# 默认上限覆盖 24 小时音频按最小合法切片（1s、无重叠）产生的 86400 片；
# 可通过构造参数 max_audio_chunks、配置项 audio.max_audio_chunks 或环境变量覆盖。
DEFAULT_MAX_AUDIO_CHUNKS = 100000
MAX_AUDIO_CHUNKS = DEFAULT_MAX_AUDIO_CHUNKS
MAX_AUDIO_CHUNKS_ENV = "MX_RAG_MAX_AUDIO_CHUNKS"


class AudioLoader(BaseLoader):
    def __init__(self, file_path: str, vlm: AudioTextLLM, batch_size: int = 5,
                 segment_duration: float = 10.0, overlap_duration: float = 2.0,
                 max_audio_chunks: int | None = None):
        self.file_path = file_path
        self.batch_size = batch_size
        self.segment_duration = segment_duration
        self.overlap_duration = overlap_duration
        self.max_audio_chunks = max_audio_chunks
        self.vlm = vlm

    def audiosegment_to_np(self, audio: AudioSegment) -> np.ndarray:
        raw_data = audio.raw_data
        arr_int16 = np.frombuffer(raw_data, dtype=np.int16)
        arr_float32 = arr_int16.astype(np.float32) / 32767.0
        return arr_float32

    def convert_audio_to_np(self,
            input_audio_path: str | Path,
            target_sr: int = 16000,
            target_channels: int = 1,
            sample_width: int = 2
    ) -> tuple[np.ndarray, int]:
        """
        任意音频文件读取 → 重采样转换 → 返回 audio_np(float32), sample_rate
        :return: (audio_np: np.ndarray, sr: int)
        """
        input_path = Path(input_audio_path)
        audio: AudioSegment = AudioSegment.from_file(input_path)

        # 你的原有处理逻辑
        audio = audio.set_frame_rate(target_sr)
        audio = audio.set_channels(target_channels)
        audio = audio.set_sample_width(sample_width)

        # =====关键：转换成numpy数组=====
        audio_np = self.audiosegment_to_np(audio)
        return audio_np, target_sr


    def _resolve_max_audio_chunks(self) -> int:
        value = self.max_audio_chunks
        if value is None:
            raw = os.environ.get(MAX_AUDIO_CHUNKS_ENV)
            if raw not in (None, ""):
                try:
                    value = int(raw)
                except ValueError as exc:
                    raise ValueError(
                        f"环境变量 {MAX_AUDIO_CHUNKS_ENV}={raw!r} 不合法：必须为正整数"
                    ) from exc
            else:
                value = DEFAULT_MAX_AUDIO_CHUNKS
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"音频切片上限 max_audio_chunks={value!r} 不合法：必须为正整数")
        return value

    def _probe_audio_duration_seconds(self) -> float | None:
        """Best-effort metadata-only probe used to reject huge inputs before decoding."""
        try:
            with av.open(str(self.file_path)) as container:
                if not container.streams.audio:
                    return None
                stream = container.streams.audio[0]
                duration = None
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    duration = float(container.duration / av.time_base)
                if duration is not None and math.isfinite(duration) and duration > 0:
                    return duration
        except Exception:
            return None
        return None

    @staticmethod
    def _slice_sample_params(sample_rate: int, segment_duration: float, overlap_duration: float):
        seg_samples = int(segment_duration * sample_rate)
        overlap_samples = int(overlap_duration * sample_rate)
        if seg_samples <= 0:
            raise ValueError(
                f"音频切片时长 segment_duration={segment_duration} 在当前采样率 {sample_rate} 下"
                "不足一个采样点，请增大该值"
            )
        if overlap_samples < 0 or overlap_samples >= seg_samples:
            raise ValueError(
                f"音频切片重叠时长 overlap_duration={overlap_duration} 不合法："
                f"按采样率 {sample_rate} 换算后必须小于切片时长，请检查「音频解析」配置"
            )
        step = seg_samples - overlap_samples
        if step <= 0:
            raise ValueError(
                f"音频切片步长不合法（step={step}）：segment_duration={segment_duration} "
                f"与 overlap_duration={overlap_duration} 相减后必须大于 0"
            )
        return seg_samples, overlap_samples, step

    @staticmethod
    def _raise_too_many_chunks(duration_seconds, step_samples, expected_chunks,
                               max_chunks, segment_duration, overlap_duration,
                               sample_rate):
        step_seconds = step_samples / sample_rate
        raise ValueError(
            f"音频切片数过多：音频时长 {duration_seconds:.2f} 秒，按 "
            f"segment_duration={segment_duration} / overlap_duration={overlap_duration} "
            f"计算步长 {step_seconds:g} 秒（{step_samples} 个采样点），预计切出 {expected_chunks} 片，"
            f"超过上限 {max_chunks}；请调大 segment_duration、调小 overlap_duration 或调大 "
            f"max_audio_chunks（环境变量 {MAX_AUDIO_CHUNKS_ENV}）"
        )

    def slice_audio_file(self,
        segment_duration: float = None,
        overlap_duration: float = None,
    ) -> list[tuple[np.ndarray, int]]:
        """
        将wav切割为重叠音频片段
        return: [(audio_np_array, sample_rate), ...]
        audio_np: float32 [-1,1]
        """
        # 未显式传参时使用构造参数（支持配置驱动）
        if segment_duration is None:
            segment_duration = self.segment_duration
        if overlap_duration is None:
            overlap_duration = self.overlap_duration
        # 先按原始浮点值校验，避免非法配置在解码整段音频后才被拒绝；
        # 同时拦住 int() 截断后变成 0 的小负数 overlap。
        if (
            isinstance(segment_duration, bool)
            or not isinstance(segment_duration, (int, float))
            or not math.isfinite(segment_duration)
            or segment_duration <= 0
        ):
            raise ValueError(
                f"音频切片时长 segment_duration={segment_duration} 不合法：必须为大于 0 的数字，"
                "请检查「音频解析」配置"
            )
        if (
            isinstance(overlap_duration, bool)
            or not isinstance(overlap_duration, (int, float))
            or not math.isfinite(overlap_duration)
            or overlap_duration < 0
            or overlap_duration >= segment_duration
        ):
            raise ValueError(
                f"音频切片重叠时长 overlap_duration={overlap_duration} 不合法：必须在 "
                f"[0, segment_duration={segment_duration}) 内（即小于切片时长），"
                "请检查「音频解析」配置"
            )
        max_audio_chunks = self._resolve_max_audio_chunks()
        # 先按目标采样率校验换算后的步长，并尽量用音频元数据预估切片数，
        # 避免超长音频或极小步长在解码完整音频后才失败。
        _, _, pre_step = self._slice_sample_params(
            AUDIO_TARGET_SAMPLE_RATE, segment_duration, overlap_duration
        )
        probed_duration = self._probe_audio_duration_seconds()
        if probed_duration is not None:
            estimated_total = max(
                1, math.ceil(probed_duration * AUDIO_TARGET_SAMPLE_RATE)
            )
            estimated_chunks = (estimated_total + pre_step - 1) // pre_step
            if estimated_chunks > max_audio_chunks:
                self._raise_too_many_chunks(
                    probed_duration, pre_step, estimated_chunks, max_audio_chunks,
                    segment_duration, overlap_duration, AUDIO_TARGET_SAMPLE_RATE,
                )
        # 读取原始音频：.mp4 走 pyav 提取音轨（无需外部 ffmpeg），
        # 其余音频格式（.mp3/.wav/.aac 等）走 pydub 统一转码
        if Path(self.file_path).suffix.lower() == ".mp4":
            audio_np, sr = self.extract_audio_from_mp4_pyav()
        else:
            audio_np, sr = self.convert_audio_to_np(self.file_path)
        # 多声道转单声道
        if len(audio_np.shape) > 1:
            audio_np = audio_np.mean(axis=1)

        seg_samples, _, step = self._slice_sample_params(
            sr, segment_duration, overlap_duration
        )
        total_len = len(audio_np)
        if total_len == 0:
            return []
        expected_chunks = (total_len + step - 1) // step
        if expected_chunks > max_audio_chunks:
            self._raise_too_many_chunks(
                total_len / sr, step, expected_chunks, max_audio_chunks,
                segment_duration, overlap_duration, sr,
            )

        chunks = []
        for start in range(0, total_len, step):
            end = start + seg_samples
            chunk = audio_np[start: min(end, total_len)]
            chunks.append((chunk, sr))
        return chunks

    def audio_np_to_base64(self, audio_np: np.ndarray, sr: int) -> str:
        """ float32音频数组 -> 16bit PCM wav base64字符串 """
        buf = BytesIO()
        # 范围裁剪防止爆音
        audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
        sf.write(buf, audio_int16, sr, format="WAV", subtype="PCM_16")
        buf.seek(0)

        return base64.b64encode(buf.read()).decode("utf-8")

    def audio_np_to_wav_file(self, audio_np: np.ndarray, sr: int, save_path: str | Path):
        """
        float32音频数组 直接保存为本地16bit PCM wav文件
        :param audio_np: [-1,1] float32 一维音频数组
        :param sr: 采样率
        :param save_path: 输出wav路径
        """
        # 值域截断 + 转int16
        audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
        sf.write(save_path, audio_int16, sr, subtype="PCM_16")

    def extract_audio_from_mp4_pyav(
            self,
            target_sample_rate: int = 16000,
            target_channels: int = 1
    ) -> tuple[np.ndarray, int]:
        """
        pyav提取mp4音频，无subprocess；输出 float32 [-1,1] 一维数组
        """
        all_audio_frames = []

        with av.open(str(self.file_path)) as container:
            if not container.streams.audio:
                raise RuntimeError("MP4 文件不存在音频轨道")
            audio_stream = container.streams.audio[0]

            resampler = av.AudioResampler(
                format='flt',
                layout='mono' if target_channels == 1 else 'stereo',
                rate=target_sample_rate
            )

            for frame in container.decode(audio_stream):
                # resample 返回可能是列表 [frame]
                frames = resampler.resample(frame)
                if frames is None:
                    continue
                # 统一转为列表遍历
                if not isinstance(frames, list):
                    frames = [frames]

                for f in frames:
                    arr = f.to_ndarray()
                    all_audio_frames.append(arr)

        if not all_audio_frames:
            raise RuntimeError("未读取到音频数据")

        audio_np = np.concatenate(all_audio_frames, axis=-1)
        audio_np = audio_np.flatten()
        return audio_np, target_sample_rate

    @staticmethod
    def clean_asr_output(text: str) -> str:
        """清洗 Qwen3-ASR 单批输出：去除 language 语言标记与 <asr_text> 标签。

        真实输出形如 'language Chinese<asr_text>转写内容' —— vLLM 部署的
        Qwen3-ASR 通常不输出 </asr_text> 闭合标签（实测仅输出开标签），
        若原样写入 .md，unstructured.partition_md 会把无闭合的 <asr_text>
        当作 HTML 标签解析并丢弃其后的全部文本，导致切分仅剩语言标记
        （如 'language Chinese' 16 字符）。

        兼容三种格式：
          - 无闭合标签：'language Chinese<asr_text>内容' -> '内容'
          - 标准闭合：  '<asr_text>内容</asr_text>'       -> '内容'
          - 纯文本：    '内容'                            -> '内容'
        """
        text = (text or "").strip()
        if not text:
            return text
        if "<asr_text" in text.lower() or "</asr_text" in text.lower():
            # 标签统一替换为分隔符，逐块清洗（每个 <asr_text> 前的块可能带 language 语言标记）
            blocks = re.split(r"</?asr_text[^>]*>", text, flags=re.IGNORECASE)
            return "".join(
                re.sub(r"^language\s+\S+\s*", "", block, flags=re.IGNORECASE)
                for block in blocks
            ).strip()
        # 无标签：仅去除开头的 language 语言标记（部分模型输出）
        return re.sub(r"^language\s+\S+\s*", "", text, flags=re.IGNORECASE).strip()

    @staticmethod
    def merge_overlapping_transcript(previous: str, current: str) -> str:
        """Remove only a shared suffix/prefix at an overlapping audio boundary.

        Punctuation may differ between ASR calls. Keep the newer boundary text,
        which has more right-hand context, and leave unrelated text untouched.
        """
        def characters(text):
            return [(char.casefold(), index) for index, char in enumerate(text) if char.isalnum()]
        left = characters(previous)
        right = characters(current)
        for size in range(min(len(left), len(right), 64), 3, -1):
            if [c for c, _ in left[-size:]] == [c for c, _ in right[:size]]:
                return previous[:left[-size][1]] + current
        return previous + current

    def lazy_load(self) -> Iterator[Document]:
        """ 加载音频文件，切割为重叠片段 """
        audio_chunks = self.slice_audio_file()
        full_transcript = ""

        # 构造批量迭代范围，套上tqdm进度条
        batch_ranges = range(0, len(audio_chunks), self.batch_size)
        for start_index in tqdm(batch_ranges, desc="Audio chunk transcription", unit="batch"):
            batch = audio_chunks[start_index: start_index + self.batch_size]
            audio_urls = [
                {"url": f"data:audio/wav;base64,{self.audio_np_to_base64(chunk_info[0], chunk_info[1])}"}
                for chunk_info in batch
            ]
            audio_tex = self.vlm.chat(audio_urls, prompt="连贯转写所有音频内容",
                                      llm_config=self.vlm.llm_config)
            # 逐批清洗 ASR 输出中的 language 标记与 <asr_text> 标签（兼容无闭合标签），
            # 避免标签混入转写稿导致后续 MarkdownLoader 解析丢弃正文
            audio_tex = self.clean_asr_output(audio_tex)
            if self.overlap_duration > 0:
                full_transcript = self.merge_overlapping_transcript(full_transcript, audio_tex)
            else:
                full_transcript += audio_tex

        yield Document(page_content=full_transcript, metadata={"source": self.file_path, "file_type":"audio"})
