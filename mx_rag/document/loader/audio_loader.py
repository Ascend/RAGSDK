import base64
from typing import Iterator

import soundfile as sf
import numpy as np
from io import BytesIO

from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from pydub import AudioSegment


from pathlib import Path

from mx_rag.llm import AudioTextLLM


class AudioLoader(BaseLoader):
    def __init__(self, file_path: str, vlm: AudioTextLLM, batch_size: int  = 5):
        self.file_path = file_path
        self.batch_size = batch_size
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


    def slice_audio_file(self,
        segment_duration: float = 10.0,
        overlap_duration: float = 2.0,
    ) -> list[tuple[np.ndarray, int]]:
        """
        将wav切割为重叠音频片段
        return: [(audio_np_array, sample_rate), ...]
        audio_np: float32 [-1,1]
        """
        # 读取原始音频
        audio_np, sr = self.convert_audio_to_np(self.file_path)
        # 多声道转单声道
        if len(audio_np.shape) > 1:
            audio_np = audio_np.mean(axis=1)

        seg_samples = int(segment_duration * sr)
        overlap_samples = int(overlap_duration * sr)
        step = seg_samples - overlap_samples

        chunks = []
        start = 0
        total_len = len(audio_np)
        while start < total_len:
            end = start + seg_samples
            chunk = audio_np[start: min(end, total_len)]
            chunks.append((chunk, sr))
            start += step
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

    def lazy_load(self) -> Iterator[Document]:
        """ 加载音频文件，切割为重叠片段 """
        audio_chunks = self.slice_audio_file()
        full_transcript = ""
        for start_index in range(0, len(audio_chunks), self.batch_size):
            audio_urls = [{"url": f"data:audio/wav;base64,{self.audio_np_to_base64(chunk_info[0], chunk_info[1])}"}
                          for chunk_info in audio_chunks[start_index: start_index + self.batch_size]]
            audio_tex = self.vlm.chat(audio_urls, prompt="连贯转写所有音频内容")
            full_transcript += audio_tex

        yield Document(page_content=full_transcript, metadata={"source": self.file_path, "file_type":"audio"})

