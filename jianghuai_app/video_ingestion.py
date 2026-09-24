"""独立上传视频的分段关键帧视觉入库。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
from loguru import logger

from .image_ingestion import FINGERPRINT_VERSION, _document_id, image_phash
from .media_index import MediaIndex, MediaRecord
from .media_store import MediaAssetStore
from .runtime import _config_manager
from .upload_utils import VIDEO_EXTENSIONS
from .visual_embedding import MAX_BATCH_IMAGES, VisualEmbeddingClient, VisualEmbeddingSettings


MAX_VIDEO_FRAMES = 1024
MAX_FRAME_SIDE = 1024
FALLBACK_SEGMENT_SECONDS = 30.0


def _segments(docs: list, duration: float) -> list[tuple[int, float, float]]:
    """优先沿用解析片段；元数据不完整时统一按 30 秒固定分段。"""
    segments = []
    for position, doc in enumerate(docs):
        metadata = getattr(doc, "metadata", None) or {}
        try:
            index = int(metadata["segment_index"])
            start = float(metadata["start_time"])
            end = float(metadata["end_time"])
        except (KeyError, TypeError, ValueError):
            break
        if (index < 0 or not math.isfinite(start) or not math.isfinite(end)
                or start < 0 or end <= start or start >= duration):
            break
        segments.append((index, start, min(end, duration)))
    else:
        if segments and len({item[0] for item in segments}) == len(segments):
            return segments
    count = math.ceil(duration / FALLBACK_SEGMENT_SECONDS)
    return [(index, index * FALLBACK_SEGMENT_SECONDS,
             min((index + 1) * FALLBACK_SEGMENT_SECONDS, duration))
            for index in range(count)]


def _frame_jpeg(capture, timestamp: float) -> bytes | None:
    try:
        if not capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000):
            return None
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        if not height or not width:
            return None
        scale = min(1.0, MAX_FRAME_SIDE / max(height, width))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(width * scale)),
                                       max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return encoded.tobytes() if ok else None
    except (cv2.error, ValueError):
        return None


def index_uploaded_video(knowledge_name: str, source_file: str, original_path: str,
                         knowledge_db, docs: list, *,
                         media_index: MediaIndex | None = None,
                         prune_assets: bool = True) -> int:
    """按片段写入视频帧；任何失败都不激活不完整的新索引代。"""
    if not original_path or Path(original_path).suffix.lower() not in VIDEO_EXTENSIONS:
        return 0
    document_id = _document_id(knowledge_db, source_file)
    settings = VisualEmbeddingSettings.from_multimodal_config(
        _config_manager.get_multimodal_config(),
    )
    store = MediaAssetStore(knowledge_name)
    asset = store.put_file(original_path)
    capture = cv2.VideoCapture(str(asset.path))
    try:
        if not capture.isOpened():
            raise ValueError("无法解码独立上传的视频")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or not math.isfinite(frame_count) or fps <= 0 or frame_count <= 0:
            raise ValueError("无法确定视频时长")
        duration = frame_count / fps
        segments = _segments(docs, duration)
        if len(segments) * 2 > MAX_VIDEO_FRAMES:
            raise ValueError(f"视频片段过多，视觉索引最多处理 {MAX_VIDEO_FRAMES} 帧")

        encoder = VisualEmbeddingClient(settings)
        records: list[MediaRecord] = []
        vectors: list[list[float]] = []
        batch_data: list[bytes] = []
        batch_records: list[MediaRecord] = []

        def flush_batch() -> None:
            if batch_data:
                vectors.extend(encoder.embed_images(batch_data))
                records.extend(batch_records)
                batch_data.clear()
                batch_records.clear()

        for segment_index, start, end in segments:
            for frame_index, fraction in enumerate((1 / 3, 2 / 3)):
                data = _frame_jpeg(capture, start + (end - start) * fraction)
                if data is None:
                    logger.warning("视频视觉索引跳过解码失败的帧: {} 片段={} 帧={}",
                                   source_file, segment_index, frame_index)
                    continue
                batch_data.append(data)
                batch_records.append(MediaRecord(
                    document_id=document_id,
                    source_file=source_file,
                    source_type="video",
                    asset_key=asset.key,
                    sha256=hashlib.sha256(data).hexdigest(),
                    phash=image_phash(data),
                    fingerprint_version=FINGERPRINT_VERSION,
                    model_id=settings.model_id,
                    segment_index=segment_index,
                    frame_index=frame_index,
                    start_time=start,
                    end_time=end,
                ))
                if len(batch_data) == MAX_BATCH_IMAGES:
                    flush_batch()
        flush_batch()
    finally:
        capture.release()
    if not records:
        raise ValueError("视频未抽取到有效关键帧")
    index = media_index or MediaIndex(knowledge_name)
    index.replace_file(source_file, records, vectors)
    if prune_assets:
        try:
            store.prune({row["asset_key"] for row in index.iter_metadata()})
        except Exception:
            logger.exception("视频重处理后的旧视觉素材清理失败，可稍后巡检")
    return len(records)
