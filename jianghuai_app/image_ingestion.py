"""独立上传图片的视觉索引入库；文档内嵌图片不进入此流程。"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from loguru import logger

from .media_index import MediaIndex, MediaRecord
from .media_store import MediaAssetStore
from .runtime import _config_manager
from .upload_utils import IMAGE_EXTENSIONS
from .visual_embedding import VisualEmbeddingClient, VisualEmbeddingSettings


FINGERPRINT_VERSION = "phash-color-v1"


def image_phash(data: bytes) -> str:
    """48 位结构 + 16 位平均颜色；查询阶段必须复用相同版本。"""
    with Image.open(io.BytesIO(data)) as image:
        small = image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(small)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low = cv2.dct(gray)[:6, :8]
    median = float(np.median(low.flat[1:]))
    bits = 0
    for value in low.flat:
        bits = (bits << 1) | int(float(value) > median)
    red, green, blue = (int(channel) for channel in pixels.mean(axis=(0, 1)))
    color = ((red >> 3) << 11) | ((green >> 2) << 5) | (blue >> 3)
    return f"{((bits << 16) | color):016x}"


def _document_id(knowledge_db, source_file: str) -> int:
    matches = [doc.document_id for doc in knowledge_db.get_all_documents()
               if doc.document_name == source_file]
    if len(matches) != 1:
        raise ValueError("无法确定独立图片对应的已入库文档 ID")
    return int(matches[0])


def index_uploaded_image(knowledge_name: str, source_file: str, original_path: str,
                         knowledge_db, *, media_index: MediaIndex | None = None,
                         prune_assets: bool = True) -> int:
    """返回新增视觉记录数；非独立图片返回 0。"""
    if not original_path or Path(original_path).suffix.lower() not in IMAGE_EXTENSIONS:
        return 0
    document_id = _document_id(knowledge_db, source_file)
    settings = VisualEmbeddingSettings.from_multimodal_config(
        _config_manager.get_multimodal_config(),
    )
    store = MediaAssetStore(knowledge_name)
    asset = store.put_file(original_path)
    data = asset.path.read_bytes()
    vector = VisualEmbeddingClient(settings).embed_image(data)
    record = MediaRecord(
        document_id=document_id,
        source_file=source_file,
        source_type="image",
        asset_key=asset.key,
        sha256=asset.sha256,
        phash=image_phash(data),
        fingerprint_version=FINGERPRINT_VERSION,
        model_id=settings.model_id,
    )
    index = media_index or MediaIndex(knowledge_name)
    index.replace_file(source_file, [record], [vector])
    if prune_assets:
        try:
            store.prune({row["asset_key"] for row in index.iter_metadata()})
        except Exception:
            logger.exception("图片重处理后的旧视觉素材清理失败，可稍后巡检")
    return 1
