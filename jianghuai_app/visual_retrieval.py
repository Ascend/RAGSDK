"""纯视觉媒体召回；不调用文本检索、图谱检索或 VLM。"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError

from mx_rag.utils.common import MAX_IMAGE_PIXELS, MB

from .image_ingestion import FINGERPRINT_VERSION, image_phash
from .media_index import MediaIndex
from .runtime import _config_manager
from .upload_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from .video_ingestion import _frame_jpeg
from .visual_embedding import VisualEmbeddingClient, VisualEmbeddingSettings


MAX_QUERY_IMAGE_BYTES = 50 * MB
MAX_QUERY_VIDEO_BYTES = 100 * MB
MAX_QUERY_VIDEO_SECONDS = 30.0
MAX_QUERY_VIDEO_FRAMES = 8
MAX_QUERY_TOP_K = 20
MAX_PHASH_DISTANCE = 8


class VisualQueryInputError(ValueError):
    """查询媒体格式、内容或参数不合法。"""


class VisualQueryTooLargeError(VisualQueryInputError):
    """查询媒体字节数或视频时长超过契约上限。"""


@dataclass(frozen=True)
class _QueryFrame:
    data: bytes
    sha256: str
    phash: str


_MATCH_PRIORITY = {"exact": 0, "near_duplicate": 1, "visual": 2}


def _validate_parameters(top_k: int, score_threshold: float) -> tuple[int, float]:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_QUERY_TOP_K:
        raise VisualQueryInputError(f"top_k 须为 1～{MAX_QUERY_TOP_K} 的整数")
    if (isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(float(score_threshold))
            or not 0 <= float(score_threshold) <= 1):
        raise VisualQueryInputError("score_threshold 须为 0～1 的有限数")
    return top_k, float(score_threshold)


def _read_query_image(path: Path) -> list[_QueryFrame]:
    size = path.stat().st_size
    if size > MAX_QUERY_IMAGE_BYTES:
        raise VisualQueryTooLargeError("查询图片超过 50 MiB")
    data = path.read_bytes()
    if not data:
        raise VisualQueryInputError("查询图片为空")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise VisualQueryInputError("查询图片实际格式必须为 JPEG/PNG")
            if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_IMAGE_PIXELS:
                raise VisualQueryInputError("查询图片像素数超出限制")
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise VisualQueryInputError("无法解码查询图片") from exc
    return [_QueryFrame(data, hashlib.sha256(data).hexdigest(), image_phash(data))]


def _video_duration(capture) -> float:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (not math.isfinite(fps) or not math.isfinite(frame_count)
            or fps <= 0 or frame_count <= 0):
        raise VisualQueryInputError("无法确定查询视频时长")
    duration = frame_count / fps
    if not math.isfinite(duration) or duration <= 0:
        raise VisualQueryInputError("无法确定查询视频时长")
    if duration > MAX_QUERY_VIDEO_SECONDS:
        raise VisualQueryTooLargeError("查询视频时长超过 30 秒")
    return duration


def _read_query_video(path: Path) -> list[_QueryFrame]:
    size = path.stat().st_size
    if size > MAX_QUERY_VIDEO_BYTES:
        raise VisualQueryTooLargeError("查询视频超过 100 MiB")
    if size == 0:
        raise VisualQueryInputError("查询视频为空")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VisualQueryInputError("无法解码查询视频")
        duration = _video_duration(capture)
        frames = []
        # 固定八等分的内部采样点包含 1/3 和 2/3，可与入库单片段的两帧对齐。
        for position in range(1, MAX_QUERY_VIDEO_FRAMES + 1):
            data = _frame_jpeg(capture, duration * position / (MAX_QUERY_VIDEO_FRAMES + 1))
            if data is not None:
                frames.append(_QueryFrame(
                    data=data,
                    sha256=hashlib.sha256(data).hexdigest(),
                    phash=image_phash(data),
                ))
    finally:
        capture.release()
    if not frames:
        raise VisualQueryInputError("查询视频未抽取到有效画面")
    return frames


def _query_frames(file_path: str | Path) -> list[_QueryFrame]:
    path = Path(file_path)
    if not path.is_file():
        raise VisualQueryInputError("查询媒体文件不存在")
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return _read_query_image(path)
    if suffix in VIDEO_EXTENSIONS:
        return _read_query_video(path)
    raise VisualQueryInputError("查询媒体只支持 JPEG/PNG 图片或受支持的视频格式")


def _hamming_distance(left: str, right: str) -> int | None:
    try:
        if len(left) != 16 or len(right) != 16:
            return None
        return (int(left, 16) ^ int(right, 16)).bit_count()
    except (TypeError, ValueError):
        return None


def _public_cosine_score(score: float) -> float:
    """Milvus COSINE 为 [-1, 1]；接口统一公开为 [0, 1]。"""
    return max(0.0, min(1.0, (float(score) + 1.0) / 2.0))


def _dedupe_key(row: dict) -> tuple:
    if row.get("source_type") == "video":
        return "video", row.get("asset_key"), int(row.get("segment_index", -1))
    return "image", row.get("asset_key")


def _candidate(row: dict, match_type: str, score: float) -> dict:
    return {
        "id": row["id"],
        "match_type": match_type,
        "score": round(float(score), 6),
        "document_id": row["document_id"],
        "source_type": row["source_type"],
        "source_file": row["source_file"],
        "asset_key": row["asset_key"],
        "segment_index": row.get("segment_index") if row.get("source_type") == "video" else None,
        "start_time": row.get("start_time") if row.get("source_type") == "video" else None,
        "end_time": row.get("end_time") if row.get("source_type") == "video" else None,
    }


def _prefer(current: dict | None, proposed: dict) -> dict:
    if current is None:
        return proposed
    current_key = (_MATCH_PRIORITY[current["match_type"]], -current["score"], int(current["id"]))
    proposed_key = (_MATCH_PRIORITY[proposed["match_type"]], -proposed["score"], int(proposed["id"]))
    return proposed if proposed_key < current_key else current


def retrieve_visual(knowledge_name: str, file_path: str | Path, *, top_k: int = 5,
                    score_threshold: float = 0.5, media_index: MediaIndex | None = None,
                    settings: VisualEmbeddingSettings | None = None,
                    embedding_client: VisualEmbeddingClient | None = None) -> list[dict]:
    """仅根据查询媒体召回图片/视频片段，返回已去重且稳定排序的结果。"""
    if not isinstance(knowledge_name, str) or not knowledge_name.strip():
        raise VisualQueryInputError("knowledge_name 不合法")
    top_k, threshold = _validate_parameters(top_k, score_threshold)
    frames = _query_frames(file_path)
    settings = settings or VisualEmbeddingSettings.from_multimodal_config(
        _config_manager.get_multimodal_config(),
    )
    encoder = embedding_client or VisualEmbeddingClient(settings)
    vectors = encoder.embed_images([frame.data for frame in frames])
    index = media_index or MediaIndex(knowledge_name)

    frame_hashes = {frame.sha256 for frame in frames}
    frame_phashes = [frame.phash for frame in frames]
    selected: dict[tuple, dict] = {}

    # SHA 与感知指纹不是文本召回。流式读取生效元数据，避免加载向量或非生效代。
    for row in index.iter_metadata():
        proposal = None
        if row.get("sha256") in frame_hashes:
            proposal = _candidate(row, "exact", 1.0)
        elif row.get("fingerprint_version") == FINGERPRINT_VERSION:
            distances = [_hamming_distance(query, row.get("phash")) for query in frame_phashes]
            valid = [distance for distance in distances if distance is not None]
            if valid and min(valid) <= MAX_PHASH_DISTANCE:
                proposal = _candidate(row, "near_duplicate", 1.0 - min(valid) / 64.0)
        if proposal is not None and proposal["score"] >= threshold:
            key = _dedupe_key(row)
            selected[key] = _prefer(selected.get(key), proposal)

    # 多帧分别做视觉向量召回，再按素材/视频片段聚合。扩大内部 top_k，降低多帧
    # 命中同一片段挤占最终结果的概率，但最终仍严格受请求 top_k 限制。
    search_k = min(100, max(32, top_k * MAX_QUERY_VIDEO_FRAMES))
    for vector in vectors:
        for row in index.search(vector, settings.model_id, FINGERPRINT_VERSION, search_k):
            score = _public_cosine_score(row["score"])
            if score < threshold:
                continue
            proposal = _candidate(row, "visual", score)
            key = _dedupe_key(row)
            selected[key] = _prefer(selected.get(key), proposal)

    ranked = sorted(
        selected.values(),
        key=lambda item: (
            _MATCH_PRIORITY[item["match_type"]], -item["score"],
            item["source_file"], item["segment_index"] if item["segment_index"] is not None else -1,
            int(item["id"]),
        ),
    )
    return ranked[:top_k]
