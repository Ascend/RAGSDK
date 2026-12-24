"""音频 ASR 转写与 Markdown 落盘。"""

import asyncio
import os
from http import HTTPStatus

from loguru import logger
from mx_rag.document.loader import AudioLoader
from mx_rag.llm import AudioTextLLM, LLMParameterConfig
from mx_rag.utils import ClientParam

from .runtime import _config_manager, _get_global_token, _log_config_if_changed
from .upload_utils import UploadError


async def _process_audio_to_documents(file_path: str, file_size: int) -> str:
    """音频解析主流程：ASR 语音转写 → 落盘 .md 转写稿，返回转写稿路径。

    使用 SDK 组件 AudioLoader（mx_rag.document.loader）+ AudioTextLLM（mx_rag.llm）：
      1. 将音频切分为重叠片段（默认 10s，重叠 2s，参数由 audio 配置控制）
      2. 批量调用 ASR 服务（OpenAI 兼容 /v1/chat/completions，Qwen3-ASR-1.7B）转写
      3. 全量转写文本写入 {音频文件同目录}/{stem}.md
      4. 返回 .md 路径，由 _parse_file_from_disk 继续走常规 Loader/Splitter
         切分 → 片段预览 → 入库 → 知识图谱全流程

    返回值：
      - 成功：转写稿 .md 路径
    异常：
      - UploadError：音频解析未启用 / 服务未配置 / 转写为空 / 转写失败
    """
    audio_cfg = _config_manager.get_audio_config()
    # 打印实际生效的音频解析配置（变化时打印一次），便于测试时确认「多模态解析」面板音频配置已生效
    _log_config_if_changed("音频解析配置生效", audio_cfg)
    if not audio_cfg.get("enabled", True):
        raise UploadError(
            HTTPStatus.BAD_REQUEST,
            "音频解析服务未启用，请在多模态解析面板中启用并配置音频解析服务",
        )
    service_url = audio_cfg.get("service_url", "")
    model_name = audio_cfg.get("model_name", "")
    if not service_url or not model_name:
        raise UploadError(HTTPStatus.BAD_GATEWAY, "音频解析服务未配置（service_url/model_name 为空）")

    def _transcribe() -> str:
        """同步转写：切分 → 批量 ASR → 拼接全文（在线程池执行，不阻塞事件循环）。"""
        # ClientParam.timeout 上限 600s，超过则截断
        asr_timeout = min(int(audio_cfg.get("timeout", 300)), 600)
        # max_tokens 防御钳制：Qwen3-ASR 服务 max_model_len=8192，请求校验
        # 「输入音频 tokens + max_tokens > 8192」会直接返回 400（vLLM BadRequestError），
        # 实测单批 5×10s 音频输入约 700 tokens，转写输出 1024 足够；超限截断为 2048。
        asr_max_tokens = min(int(audio_cfg.get("max_tokens", 1024)), 2048)
        vlm = AudioTextLLM(
            base_url=service_url,
            model_name=model_name,
            token=audio_cfg.get("token") or _get_global_token(),
            client_param=ClientParam(use_http=True, timeout=asr_timeout),
            llm_config=LLMParameterConfig(
                max_tokens=asr_max_tokens,
                temperature=float(audio_cfg.get("temperature", 0.1)),
            ),
        )
        loader = AudioLoader(
            file_path=file_path,
            vlm=vlm,
            batch_size=int(audio_cfg.get("batch_size", 5)),
            segment_duration=float(audio_cfg.get("segment_duration", 10.0)),
            overlap_duration=float(audio_cfg.get("overlap_duration", 2.0)),
            max_audio_chunks=audio_cfg.get("max_audio_chunks"),
        )
        docs = loader.load()
        if not docs:
            return ""
        return docs[0].page_content or ""

    try:
        transcript = await asyncio.to_thread(_transcribe)
    except UploadError:
        raise
    except Exception as e:
        logger.exception(f"audio transcription failed for {file_path}: {e}")
        raise UploadError(HTTPStatus.BAD_GATEWAY, f"音频解析失败: {e}")

    transcript = (transcript or "").strip()
    if not transcript:
        raise UploadError(HTTPStatus.BAD_REQUEST,
                          "音频解析未产生有效转写文本，请检查音频内容或 ASR 服务状态")

    # 转写稿落盘为 .md（与图片分支同模式：{原文件名}.md），复用后续文档加载/切分流程
    transcript_path = os.path.splitext(file_path)[0] + ".md"
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    logger.info(f"audio transcription completed, transcript saved to: {transcript_path}, "
                f"length={len(transcript)}")
    return transcript_path

