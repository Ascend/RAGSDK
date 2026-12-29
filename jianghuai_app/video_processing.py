"""视频服务调用、结果转换与上传流式写入。"""

import asyncio
import os
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, Dict, List, Optional

import httpx
from fastapi import UploadFile
from langchain_core.documents import Document
from loguru import logger

from .runtime import _config_manager, _log_config_if_changed
from .upload_utils import UploadError
from .long_video import process_long_video
from mx_rag.long_video import (
    LongVideoBadRequestError,
    LongVideoConcurrencyError,
    LongVideoError,
    LongVideoServiceUnavailableError,
    LongVideoTimeoutError,
)


# 大文件流式写入块大小
VIDEO_CHUNK_SIZE = 1024 * 1024  # 1MB per chunk
# 视频文件大小上限：2GB
VIDEO_MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024


def _parse_duration(value: Any) -> float:
    """解析视频服务返回的时间值。

    服务实际返回 "16.64s" 这类字符串（文档假设为 float，但实测带 's' 后缀），
    去掉后缀转 float；兼容 int/float；解析失败返回 0.0。
    """
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if s.endswith("s"):
            s = s[:-1]
        try:
            return float(s)
        except ValueError:
            return 0.0
    return 0.0


@dataclass
class SegmentResult:
    """视频片段处理结果（与外部视频服务返回字段对齐）"""
    segment_index: int
    start_time: float
    end_time: float
    description: str
    sample_count: int
    dedup_count: int


@dataclass
class VideoSummaryResult:
    """视频处理服务返回的完整结果"""
    video_id: str
    video_path: str
    total_segments: int
    total_duration: float
    segments: List[SegmentResult] = field(default_factory=list)
    processing_time: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoSummaryResult":
        """从外部服务返回的字典构造实例。

        优化点1：视频服务实际返回的时间字段为 "16.64s" 字符串（非文档假设的 float），
        统一用 _parse_duration 解析为 float，避免下游 _format_timestamp 的 // 运算对 str 报错。
        优化点2：按显式字段构造 SegmentResult，自然忽略服务可能新增的额外字段（如 status）。
        """
        segments = [
            SegmentResult(
                segment_index=seg.get("segment_index", 0),
                start_time=_parse_duration(seg.get("start_time", 0.0)),
                end_time=_parse_duration(seg.get("end_time", 0.0)),
                description=seg.get("description", ""),
                sample_count=seg.get("sample_count", 0),
                dedup_count=seg.get("dedup_count", 0),
            )
            for seg in data.get("segments", [])
        ]
        return cls(
            video_id=data.get("video_id", ""),
            video_path=data.get("video_path", ""),
            total_segments=data.get("total_segments", 0),
            total_duration=_parse_duration(data.get("total_duration", 0.0)),
            segments=segments,
            processing_time=_parse_duration(data.get("processing_time", 0.0)),
        )


@dataclass
class VideoServiceConfig:
    """视频处理服务配置"""
    service_url: str
    base_timeout: int = 300
    per_mb_timeout: float = 0.5
    max_timeout: int = 3600
    max_retries: int = 2
    retry_delay: float = 5.0
    segment_interval: float = 60.0
    sample_fps: float = 1.0
    path_mapping: Dict[str, str] = field(default_factory=dict)


class VideoServiceTimeoutError(Exception):
    """视频处理服务超时（所有重试耗尽）时抛出，供上层映射为 504 状态码。

    优化点：文档示例将超时与其他失败统一返回 None→502，与 §2.2/§7.1 接口规范
    （超时→504）矛盾。这里以异常类型区分超时，使状态码与接口规范对齐。
    """


def _get_video_service_configs() -> List[VideoServiceConfig]:
    """从 ConfigManager 读取视频处理服务配置列表，支持多实例并发"""
    video_list = _config_manager.get_video_configs()
    # 打印实际生效的视频服务配置（变化时打印一次），便于测试时确认「多模态解析」面板的视频配置已生效
    _log_config_if_changed("视频服务配置生效", video_list)
    configs = []
    for vc in video_list:
        configs.append(VideoServiceConfig(
            service_url=vc["service_url"],
            base_timeout=vc.get("base_timeout", 300),
            per_mb_timeout=vc.get("per_mb_timeout", 0.5),
            max_timeout=vc.get("max_timeout", 3600),
            max_retries=vc.get("max_retries", 2),
            retry_delay=vc.get("retry_delay", 5.0),
            segment_interval=vc.get("segment_interval", 60.0),
            sample_fps=vc.get("sample_fps", 1.0),
            path_mapping=vc.get("path_mapping", {}),
        ))
    return configs


def _map_video_path(local_path: str, config: VideoServiceConfig) -> str:
    """将本地文件路径映射为视频处理服务可访问的路径。

    如果未配置 path_mapping 或前后缀相同，直接返回原路径。
    """
    if not config.path_mapping:
        return local_path
    local_prefix = config.path_mapping.get("local_prefix", "")
    remote_prefix = config.path_mapping.get("remote_prefix", "")
    if not local_prefix or local_prefix == remote_prefix:
        return local_path
    if local_path.startswith(local_prefix):
        return remote_prefix + local_path[len(local_prefix):]
    return local_path


def _format_timestamp(seconds: float) -> str:
    """将秒数格式化为 HH:MM:SS 格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _video_result_to_documents(result: VideoSummaryResult) -> List[Document]:
    """将 VideoSummaryResult 转换为 Document 列表。

    每个 SegmentResult 构造为一个 Document：
      - page_content: 片段语义描述（description）
      - metadata: 视频元信息 + 片段元信息

    无需经过 Loader/Splitter，服务端已完成语义切分。
    """
    docs = []
    for seg in result.segments:
        # page_content 使用描述文本
        page_content = seg.description.strip()
        if not page_content:
            logger.warning(
                f"empty description for segment {seg.segment_index}, skipping"
            )
            continue

        # metadata 包含视频全局信息 + 片段详细信息
        metadata = {
            "source": result.video_path,
            "type": "video",
            "video_id": result.video_id,
            "video_path": result.video_path,
            "total_segments": result.total_segments,
            "total_duration": result.total_duration,
            "processing_time": result.processing_time,
            "segment_index": seg.segment_index,
            "start_time": seg.start_time,
            "end_time": seg.end_time,
            "start_time_str": _format_timestamp(seg.start_time),
            "end_time_str": _format_timestamp(seg.end_time),
            "sample_count": seg.sample_count,
            "dedup_count": seg.dedup_count,
        }

        docs.append(Document(page_content=page_content, metadata=metadata))

    logger.info(
        f"video result converted to {len(docs)} documents, "
        f"video_id: {result.video_id}, segments: {result.total_segments}"
    )
    return docs


async def _save_upload_file_stream(file: UploadFile, dest_path: str,
                                   max_size: int = None) -> int:
    """流式写入上传文件到磁盘，返回文件总字节数。

    分块读取避免一次性加载大文件到内存，每块 1MB。
    优化点：任何异常（超限 / IO 错误 / 上传中断）均清理已写入的部分文件，
    避免大文件残留；文档示例仅在超限时清理（§2.3.3 超限清理/临时文件按需清理）。

    Args:
        file: 上传文件对象。
        dest_path: 目标路径。
        max_size: 大小上限（字节）。默认沿用视频上限；压缩包等场景可传更大值。
    """
    limit = max_size if max_size is not None else VIDEO_MAX_FILE_SIZE
    total_size = 0
    try:
        with open(dest_path, "wb") as f:
            while True:
                chunk = await file.read(VIDEO_CHUNK_SIZE)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > limit:
                    raise ValueError(
                        f"File size exceeds limit ({limit} bytes)"
                    )
                f.write(chunk)
        # 写入完成后显式置为 644，确保 NFS 对端（视频服务可能是不同用户）可读
        os.chmod(dest_path, 0o644)
    except Exception:
        # 清理已写入的部分文件，避免残留
        if os.path.exists(dest_path):
            try:
                os.remove(dest_path)
            except OSError as cleanup_err:
                logger.warning(
                    f"failed to remove partial video file {dest_path}: {cleanup_err}"
                )
        raise
    return total_size


def _calc_video_timeout(file_size_bytes: int, config: VideoServiceConfig) -> float:
    """根据文件大小动态计算超时时间"""
    file_size_mb = file_size_bytes / (1024 * 1024)
    timeout = config.base_timeout + file_size_mb * config.per_mb_timeout
    return min(timeout, config.max_timeout)


async def _call_video_service(
    file_path: str,
    file_size: int,
    config: VideoServiceConfig,
) -> Optional[VideoSummaryResult]:
    """调用外部视频处理服务，带重试机制。

    请求流程：
      1. 将本地文件路径映射为视频服务可访问路径
      2. 以 JSON body 向 http://{service_url}/video_summarize 发起 POST 请求
      3. 服务端内部完成关键帧提取→文字提取→VLM理解→分段总结
      4. 返回 VideoSummaryResult 字典

    异常处理：
      - httpx.TimeoutException → 重试，重试耗尽后抛出 VideoServiceTimeoutError（→504）
      - httpx.ConnectError → 返回 None（服务不可达，→502），不重试
      - 响应状态码非 2xx / JSON 解析失败 → 返回 None（→502），不重试
    优化点：文档示例将超时也返回 None（→502），与 §2.2/§7.1 接口规范矛盾，
    这里以 VideoServiceTimeoutError 区分超时，使状态码对齐接口规范。
    """
    timeout = _calc_video_timeout(file_size, config)
    # 路径映射：确保视频服务能通过 video_path 访问到文件
    remote_video_path = _map_video_path(file_path, config)

    request_body = {
        "video_path": remote_video_path,
        "segment_interval": config.segment_interval,
        "sample_fps": config.sample_fps,
    }

    last_exception: Optional[Exception] = None
    for attempt in range(config.max_retries + 1):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
                response = await client.post(
                    f"{config.service_url}/video_summarize",
                    json=request_body,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                result_data = response.json()
                return VideoSummaryResult.from_dict(result_data)
        except httpx.TimeoutException as e:
            last_exception = e
            logger.warning(
                f"video service timeout (attempt {attempt + 1}/"
                f"{config.max_retries + 1}): {e}"
            )
            if attempt < config.max_retries:
                await asyncio.sleep(config.retry_delay)
        except httpx.ConnectError as e:
            last_exception = e
            logger.error(f"video service unreachable: {e}")
            break  # 服务不可达不重试
        except httpx.HTTPStatusError as e:
            # 非 2xx（如 404 视频文件不存在）：记录状态码与响应体，便于定位路径/参数问题
            last_exception = e
            logger.error(
                f"video service returned {e.response.status_code} "
                f"for {e.request.url}: {e.response.text}"
            )
            break  # 非 2xx 不重试（§3.3 仅超时重试）
        except Exception as e:
            last_exception = e
            logger.error(f"video service call failed: {e}")
            break

    # 所有重试耗尽：仅超时映射为 504，其余失败返回 None → 502
    if isinstance(last_exception, httpx.TimeoutException):
        logger.error(f"video service timeout after all retries: {last_exception}")
        raise VideoServiceTimeoutError(str(last_exception))
    logger.error(f"video service call failed after all retries: {last_exception}")
    return None


async def _process_video_to_documents(file_path: str, file_size: int) -> Optional[List[Document]]:
    """视频解析主流程：调用外部服务 → 解析结果 → 构造 Document 列表。

    返回值：
      - 成功：List[Document]（可能为空列表，表示服务返回了 0 个片段）
      - 失败：None（服务调用异常，调用方返回 502）
    异常：
      - VideoServiceTimeoutError：服务超时，向上透传由调用方返回 504
    优化点：透传 VideoServiceTimeoutError，避免被通用 except 吞掉为 None → 502。
    """
    try:
        configs = _get_video_service_configs()
        if not configs:
            raise UploadError(HTTPStatus.BAD_GATEWAY, "No video service configured")
        config = configs[0]  # 使用第一个视频服务实例
        result = await _call_video_service(file_path, file_size, config)

        if result is None:
            return None

        if result.total_segments == 0:
            logger.warning(f"video service returned 0 segments for: {file_path}")
            return []

        # 将 VideoSummaryResult 转换为 Document 列表
        docs = _video_result_to_documents(result)

        logger.info(
            f"video processing completed, documents: {len(docs)}, "
            f"video_id: {result.video_id}, "
            f"segments: {result.total_segments}, "
            f"duration: {result.total_duration:.1f}s"
        )
        return docs

    except VideoServiceTimeoutError:
        raise
    except Exception as e:
        logger.error(f"video to documents conversion failed: {e}")
        return None


async def _process_long_video_to_documents(file_path: str, file_size: int) -> List[Document]:
    """长视频新链路（KTS 语义分段）：LV-Service 分段 + VLM 段描述 → Document 列表。

    错误映射（集成 RFC v0.9 §5.2）：400 输入非法 / 502 服务不可达 / 504 超时 /
    429 并发满。服务侧故障且 fallback_to_legacy_video_service=true 时，
    由编排模块内部降级旧视频分支（输入错误类故障不降级）。
    """
    try:
        docs = await process_long_video(file_path, file_size, legacy_fallback=_process_video_to_documents)
    except LongVideoBadRequestError as e:
        raise UploadError(HTTPStatus.BAD_REQUEST, str(e))
    except LongVideoTimeoutError as e:
        raise UploadError(HTTPStatus.GATEWAY_TIMEOUT, str(e))
    except LongVideoConcurrencyError as e:
        raise UploadError(HTTPStatus.TOO_MANY_REQUESTS, str(e))
    except (LongVideoServiceUnavailableError, LongVideoError) as e:
        raise UploadError(HTTPStatus.BAD_GATEWAY, str(e))
    if docs is None:
        raise UploadError(HTTPStatus.BAD_GATEWAY, "Long video processing failed, please retry later")
    if not docs:
        raise UploadError(HTTPStatus.BAD_REQUEST, "Long video processing produced no valid content")
    return docs
