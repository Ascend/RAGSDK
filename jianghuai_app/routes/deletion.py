"""图谱清空与单文件删除接口。"""

import os
from http import HTTPStatus

from fastapi import APIRouter
from loguru import logger
from starlette.responses import JSONResponse

from ..ingestion_service import _clear_ingest_markers, _clear_knowledge_ingest_markers
from ..media_lifecycle import (
    delete_visual_files,
    drop_visual_knowledge,
    source_file_candidates,
)
from ..pipelines import get_pipeline, remove_pipeline_cache
from ..resources import (
    get_all_vector_store,
    get_chunk_store,
    get_chunk_vector_store,
    get_knowledge_db,
)
from ..subgraphs import _remove_file_from_graph, _safe_filename
from ..upload_utils import IMAGE_EXTENSIONS, upload_file_dir
from .route_locks import with_ingest_lock


# 两个路由需在主程序原有位置分别注册，以保持接口顺序。
graph_router = APIRouter()
file_router = APIRouter()


@graph_router.delete("/delete_graph")
@with_ingest_lock
async def delete_graph(knowledge_name: str="test"):
    logger.info(f"doing delete graph, knowledge_name: {knowledge_name}")
    pipeline = get_pipeline(knowledge_name)
    try:
        pipeline.delete_graph()
        get_all_vector_store(knowledge_name)

        knowledge_db = get_knowledge_db(knowledge_name)
        # 先删除视觉集合，避免文本删除后仍可从视觉索引召回旧媒体。
        drop_visual_knowledge(knowledge_name)
        knowledge_db.delete_all()

        vector_store = get_chunk_vector_store(knowledge_name)
        chunk_store = get_chunk_store(knowledge_name)

        vector_store.drop_collection()
        chunk_store.drop_collection()

        # upload_file_dir 是全部知识库共享目录，不能在清理单个知识库时递归删除。
        # 当前知识库的隔离视觉素材已由 drop_visual_knowledge 精确清理；无法可靠
        # 归属的历史共享原文件保留，避免误删其他知识库仍在使用的文件。

    except Exception as e:
        logger.error(f"delete all files failed: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error_info": f"Failed to delete all files: {e}"},
        )
    finally:
        # 图谱与向量集合清理完再失效缓存：提前失效会让并发请求在删除过程中
        # 用半清理状态的存储重建 Pipeline；finally 保证异常路径也不会留下旧实例。
        remove_pipeline_cache(knowledge_name)

    _clear_knowledge_ingest_markers(knowledge_name)
    return JSONResponse({"message": "ok"})


@file_router.delete("/delete_file")
@with_ingest_lock
async def delete_file(knowledge_name: str, file_name: str):
    """删除指定文件及其关联的所有数据（磁盘文件、知识库记录、子图谱、向量索引）。

    Args:
        knowledge_name: 知识库名称
        file_name: 文件名（basename）
    """
    logger.info(f"delete file: {file_name} from knowledge: {knowledge_name}")

    knowledge_db = get_knowledge_db(knowledge_name)
    visual_candidates = source_file_candidates(file_name)
    document_names = {doc.document_name for doc in knowledge_db.get_all_documents()}
    document_file = next((name for name in visual_candidates if name in document_names), file_name)

    # 1. 先取消视觉索引可见性；图片原文件名兼容同名 .md 入库记录。
    try:
        visual_deleted = delete_visual_files(
            knowledge_name, visual_candidates,
        )
    except Exception as e:
        logger.error(f"Failed to deactivate visual index: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"删除视觉索引失败，未继续删除文档: {e}"},
        )

    # 2. 删除知识库文档记录（含 chunks + vectors）
    try:
        knowledge_db.delete_file(document_file)
    except Exception as e:
        logger.error(f"Failed to delete document record: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"删除文档记录失败: {e}"},
        )

    # 3. 删除子图谱文件
    pipeline = get_pipeline(knowledge_name)
    safe_name = _safe_filename(document_file)
    subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)
    subgraph_removed = False
    for suffix in ["_subgraph.json"]:
        sp = os.path.join(subgraph_dir, f"{safe_name}{suffix}")
        if os.path.exists(sp):
            os.remove(sp)
            subgraph_removed = True

    # 4. 从主图谱中移除该文件的节点和边，并重建向量索引
    try:
        _remove_file_from_graph(pipeline, document_file)
        pipeline.graph.save(pipeline.graph_save_path)

        # 5. 清理磁盘文件
        removed_disk_files = []
        disk_candidates = {file_name}
        if document_file.endswith(".md") and document_file in visual_deleted["source_files"]:
            disk_candidates.update(f"{os.path.splitext(document_file)[0]}{ext}"
                                   for ext in IMAGE_EXTENSIONS)
        for candidate in disk_candidates:
            disk_path = os.path.join(upload_file_dir, candidate)
            if os.path.isfile(disk_path):
                os.remove(disk_path)
                removed_disk_files.append(candidate)

        # 6. 重建向量索引（图谱结构变化后需重建）
        try:
            pipeline.triples_chunks_store.delete(0)
        except Exception as e:
            logger.debug(f"clear triples chunks store skipped: {e}")
        pipeline._init_vector_db(batch_size=8)
        for marker_name in sorted({file_name, document_file}):
            _clear_ingest_markers(knowledge_name, marker_name)
    finally:
        # 向量索引重建完再失效缓存；finally 保证图谱已改写但后续步骤抛错时
        # 也不会把持有旧图的实例继续留在缓存里。
        remove_pipeline_cache(knowledge_name)

    return JSONResponse(content={
        "message": "ok",
        "deleted": {
            "file": file_name,
            "disk_removed": bool(removed_disk_files),
            "removed_disk_files": sorted(removed_disk_files),
            "db_removed": True,
            "subgraph_removed": subgraph_removed,
            "vector_cleaned": True,
            "visual_index": visual_deleted,
        },
    })
