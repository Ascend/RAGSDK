"""视觉索引删除、素材清理与显式存量回填。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from loguru import logger

from .image_ingestion import index_uploaded_image
from .media_index import MediaIndex
from .media_store import MediaAssetStore
from .resources import get_chunk_store, get_knowledge_db
from .runtime import _config_manager
from .upload_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, upload_file_dir
from .video_ingestion import index_uploaded_video
from .visual_embedding import VisualEmbeddingSettings


def source_file_candidates(file_name: str) -> list[str]:
    """兼容独立图片被解析成同名 .md 的历史入库名称。"""
    name = Path(file_name).name
    if name != file_name or not name:
        raise ValueError("file_name 必须是文件名")
    candidates = [name]
    if Path(name).suffix.lower() in IMAGE_EXTENSIONS:
        candidates.append(f"{Path(name).stem}.md")
    return list(dict.fromkeys(candidates))


def _active_asset_keys(index: MediaIndex) -> set[str]:
    return {row["asset_key"] for row in index.iter_metadata()}


def prune_visual_assets(knowledge_name: str, index: MediaIndex | None = None) -> list[str]:
    index = index or MediaIndex(knowledge_name)
    return MediaAssetStore(knowledge_name).prune(_active_asset_keys(index))


def delete_visual_files(knowledge_name: str, file_names: list[str]) -> dict:
    """先切断记录可见性，再尽力清理物理记录与无引用素材。"""
    index = MediaIndex(knowledge_name)
    deleted = []
    cleanup_errors = []
    collection_name = index.name
    for source_file in dict.fromkeys(file_names):
        has_generation = index.generations.active_generation(
            knowledge_name, source_file, collection_name,
        ) is not None
        physical = list(index.iter_file(source_file, include_inactive=True))
        if not has_generation and not physical:
            continue
        try:
            index.delete_file(source_file)
        except Exception as exc:
            # delete_file 已先取消生效代；Milvus 清理失败不能让记录重新可见。
            cleanup_errors.append(f"{source_file}: {exc}")
            logger.exception("视觉索引物理记录清理失败，记录已隐藏: {}", source_file)
        deleted.append(source_file)
    try:
        removed_assets = prune_visual_assets(knowledge_name, index)
    except Exception as exc:
        removed_assets = []
        cleanup_errors.append(f"素材清理: {exc}")
        logger.exception("视觉素材清理失败: {}", knowledge_name)
    return {"source_files": deleted, "removed_assets": removed_assets,
            "cleanup_errors": cleanup_errors}


def drop_visual_knowledge(knowledge_name: str) -> None:
    """按集合、版本指针、素材的顺序删除一个知识库的视觉数据。"""
    index = MediaIndex(knowledge_name)
    active = index.name
    names = index.generations.collection_names(knowledge_name, index.base_name)
    # 非生效集合先清理，生效集合最后删除；前置清理失败时当前查询仍完整可用。
    for collection_name in [name for name in names if name != active] + [active]:
        MediaIndex(
            knowledge_name, client=index.client, generations=index.generations,
            collection_name=collection_name,
        ).drop()
    index.generations.delete_knowledge(knowledge_name)
    MediaAssetStore(knowledge_name).drop()


def _controlled_file(name: str) -> Path | None:
    root = Path(upload_file_dir).resolve()
    path = (root / name).resolve()
    if path.is_relative_to(root) and path.is_file():
        return path
    return None


def _original_media(source_file: str) -> tuple[str, Path] | tuple[None, None]:
    suffix = Path(source_file).suffix.lower()
    direct = _controlled_file(source_file)
    if direct is not None and suffix in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        return ("image" if suffix in IMAGE_EXTENSIONS else "video"), direct
    if suffix != ".md":
        return None, None
    matches = [path for ext in sorted(IMAGE_EXTENSIONS)
               if (path := _controlled_file(f"{Path(source_file).stem}{ext}")) is not None]
    if len(matches) == 1:
        return "image", matches[0]
    return None, None


def preview_backfill(knowledge_name: str, rebuild: bool = False) -> dict:
    settings = VisualEmbeddingSettings.from_multimodal_config(
        _config_manager.get_multimodal_config(),
    )
    knowledge_db = get_knowledge_db(knowledge_name)
    index = MediaIndex(knowledge_name)
    active_collection = index.name
    candidates = []
    unavailable = []
    for document in knowledge_db.get_all_documents():
        source_file = str(document.document_name)
        source_type, original = _original_media(source_file)
        if original is None:
            unavailable.append(source_file)
            continue
        rows = list(index.iter_file(source_file))
        stat = original.stat()
        candidates.append({
            "source_file": source_file,
            "source_type": source_type,
            "original_path": str(original),
            "document_id": int(document.document_id),
            "indexed_records": len(rows),
            "action": "rebuild" if rebuild else ("skip_existing" if rows else "backfill"),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    physical_rows = list(index.iter_metadata(include_inactive=True))
    active_rows = [row for row in physical_rows
                   if index._is_active(row, active_collection)]
    asset_keys = set(MediaAssetStore(knowledge_name).list_keys())
    active_keys = {row["asset_key"] for row in active_rows}
    maintenance = {
        "active_collection": active_collection,
        "pending_collection": index.generations.pending_collection(knowledge_name),
        "retired_collections": index.generations.retired_collections(knowledge_name),
        "physical_records": len(physical_rows),
        "active_records": len(active_rows),
        "inactive_records": len(physical_rows) - len(active_rows),
        "orphan_assets": sorted(asset_keys - active_keys),
        "unrebuildable_indexed_files": sorted(
            {row["source_file"] for row in active_rows}
            - {item["source_file"] for item in candidates}
        ),
    }
    token_maintenance = {
        key: maintenance[key] for key in (
            "active_collection", "physical_records", "active_records",
            "inactive_records", "unrebuildable_indexed_files",
        )
    }
    token_payload = {
        "knowledge_name": knowledge_name,
        "rebuild": rebuild,
        "model_id": settings.model_id,
        "candidates": candidates, "maintenance": token_maintenance,
    }
    token = hashlib.sha256(json.dumps(
        token_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return {"knowledge_name": knowledge_name, "rebuild": rebuild,
            "model_id": settings.model_id, "candidates": candidates,
            "unavailable_documents": unavailable, "maintenance": maintenance,
            "confirmation_token": token}


def execute_backfill(knowledge_name: str, file_names: list[str], *, rebuild: bool,
                     confirmation_token: str) -> dict:
    preview = preview_backfill(knowledge_name, rebuild=rebuild)
    if confirmation_token != preview["confirmation_token"]:
        raise ValueError("回填预览已变化，请重新预览后确认")
    requested = list(dict.fromkeys(file_names))
    by_name = {item["source_file"]: item for item in preview["candidates"]}
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        raise ValueError(f"文件不在当前回填预览中: {unknown}")
    actionable = [item for item in preview["candidates"]
                  if item["action"] in {"backfill", "rebuild"}]
    if rebuild and set(requested) != {item["source_file"] for item in actionable}:
        raise ValueError("显式重建必须包含预览中的全部媒体文件")
    if rebuild and preview["maintenance"]["unrebuildable_indexed_files"]:
        raise ValueError("现有索引包含无法从原始媒体重建的文件，不能切换集合")

    knowledge_db = get_knowledge_db(knowledge_name)
    chunk_store = get_chunk_store(knowledge_name)
    active_index = MediaIndex(knowledge_name)
    staging_index = None
    old_collection = active_index.name
    new_collection = None
    if rebuild:
        stale_pending = active_index.generations.pending_collection(knowledge_name)
        if stale_pending:
            MediaIndex(
                knowledge_name, client=active_index.client,
                generations=active_index.generations,
                collection_name=stale_pending,
            ).drop()
            active_index.generations.delete_collection_generations(
                knowledge_name, stale_pending,
            )
            active_index.generations.abort_collection(knowledge_name, stale_pending)
        old_collection, new_collection = active_index.generations.reserve_collection(
            knowledge_name, active_index.base_name,
        )
        staging_index = MediaIndex(
            knowledge_name, client=active_index.client,
            generations=active_index.generations, collection_name=new_collection,
        )
    completed = []
    skipped = []
    failed = []
    for source_file in requested:
        item = by_name[source_file]
        if item["action"] == "skip_existing":
            skipped.append(source_file)
            continue
        try:
            if item["source_type"] == "image":
                count = index_uploaded_image(
                    knowledge_name, source_file, item["original_path"], knowledge_db,
                    media_index=staging_index if rebuild else None,
                    prune_assets=not rebuild,
                )
            else:
                docs = chunk_store.search_by_document_id(item["document_id"])
                count = index_uploaded_video(
                    knowledge_name, source_file, item["original_path"], knowledge_db, docs,
                    media_index=staging_index if rebuild else None,
                    prune_assets=not rebuild,
                )
            completed.append({"source_file": source_file, "visual_index_count": count})
        except Exception as exc:
            failed.append({"source_file": source_file, "error": str(exc)})
            logger.exception("视觉索引回填失败: {}", source_file)
            if rebuild:
                break
    removed_assets = []
    inactive_records_removed = 0
    retired_collections_removed = []
    cleanup_errors = []
    switched = False
    discarded = []
    if (rebuild and not failed
            and preview_backfill(knowledge_name, rebuild=True)["confirmation_token"]
            != confirmation_token):
        failed.append({
            "source_file": "*",
            "error": "重建期间知识库状态已变化，已放弃临时集合",
        })
    if rebuild and failed:
        discarded = completed
        completed = []
        try:
            staging_index.drop()
        except Exception as exc:
            cleanup_errors.append(f"临时集合清理: {exc}")
            logger.exception("失败重建的临时视觉集合清理失败: {}", new_collection)
        active_index.generations.delete_collection_generations(
            knowledge_name, new_collection,
        )
        active_index.generations.abort_collection(knowledge_name, new_collection)
        try:
            removed_assets = prune_visual_assets(knowledge_name, active_index)
        except Exception as exc:
            cleanup_errors.append(f"失败重建素材清理: {exc}")
    elif rebuild:
        try:
            active_index.generations.activate_collection(
                knowledge_name, old_collection, new_collection,
            )
        except Exception:
            try:
                staging_index.drop()
            finally:
                active_index.generations.delete_collection_generations(
                    knowledge_name, new_collection,
                )
                active_index.generations.abort_collection(knowledge_name, new_collection)
            raise
        switched = True
        for retired in active_index.generations.retired_collections(knowledge_name):
            try:
                MediaIndex(
                    knowledge_name, client=active_index.client,
                    generations=active_index.generations, collection_name=retired,
                ).drop()
                active_index.generations.finish_retired(knowledge_name, retired)
                retired_collections_removed.append(retired)
            except Exception as exc:
                cleanup_errors.append(f"退休集合 {retired}: {exc}")
                logger.exception("退休视觉集合清理失败，已不参与查询: {}", retired)
    if not failed:
        index = MediaIndex(knowledge_name)
        inactive_records_removed = index.cleanup_inactive()
        removed_assets = prune_visual_assets(knowledge_name, index)
    return {"knowledge_name": knowledge_name, "rebuild": rebuild,
            "completed": completed, "skipped": skipped, "failed": failed,
            "discarded": discarded, "switched": switched,
            "old_collection": old_collection if rebuild else None,
            "new_collection": new_collection,
            "retired_collections_removed": retired_collections_removed,
            "cleanup_errors": cleanup_errors,
            "removed_assets": removed_assets,
            "inactive_records_removed": inactive_records_removed}
