"""图谱清空与单文件删除接口。"""

import os
import shutil
from http import HTTPStatus

from fastapi import APIRouter
from loguru import logger
from starlette.responses import JSONResponse

from ..pipelines import get_pipeline
from ..resources import (
    get_all_vector_store,
    get_chunk_store,
    get_chunk_vector_store,
    get_knowledge_db,
)
from ..subgraphs import _remove_file_from_graph, _safe_filename
from ..upload_utils import upload_file_dir


# 两个路由需在主程序原有位置分别注册，以保持接口顺序。
graph_router = APIRouter()
file_router = APIRouter()


@graph_router.delete("/delete_graph")
async def delete_graph(knowledge_name: str="test"):
    logger.info(f"doing delete graph, knowledge_name: {knowledge_name}")
    pipeline = get_pipeline(knowledge_name)
    pipeline.delete_graph()
    get_all_vector_store(knowledge_name)

    knowledge_db = get_knowledge_db(knowledge_name)
    try:
        knowledge_db.delete_all()

        vector_store = get_chunk_vector_store(knowledge_name)
        chunk_store = get_chunk_store(knowledge_name)

        vector_store.drop_collection()
        chunk_store.drop_collection()

        # 删除从文件解析出来的图片
        try:
            if os.path.exists(upload_file_dir):
                shutil.rmtree(upload_file_dir)
        except Exception as e:
            logger.info(f"delete directories failed: {e}")

    except Exception as e:
        logger.error(f"delete all files failed: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error_info": f"Failed to delete all files: {e}"},
        )

    return JSONResponse({"message": "ok"})


@file_router.delete("/delete_file")
async def delete_file(knowledge_name: str, file_name: str):
    """删除指定文件及其关联的所有数据（磁盘文件、知识库记录、子图谱、向量索引）。

    Args:
        knowledge_name: 知识库名称
        file_name: 文件名（basename）
    """
    logger.info(f"delete file: {file_name} from knowledge: {knowledge_name}")

    # 1. 删除知识库文档记录（含 chunks + vectors）
    knowledge_db = get_knowledge_db(knowledge_name)
    try:
        knowledge_db.delete_file(file_name)
    except Exception as e:
        logger.error(f"Failed to delete document record: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"删除文档记录失败: {e}"},
        )

    # 2. 删除子图谱文件
    pipeline = get_pipeline(knowledge_name)
    safe_name = _safe_filename(file_name)
    subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)
    subgraph_removed = False
    for suffix in ["_subgraph.json"]:
        sp = os.path.join(subgraph_dir, f"{safe_name}{suffix}")
        if os.path.exists(sp):
            os.remove(sp)
            subgraph_removed = True

    # 3. 从主图谱中移除该文件的节点和边
    _remove_file_from_graph(pipeline, file_name)
    pipeline.graph.save(pipeline.graph_save_path)

    # 4. 清理磁盘文件
    disk_removed = False
    disk_path = os.path.join(upload_file_dir, file_name)
    if os.path.exists(disk_path):
        os.remove(disk_path)
        disk_removed = True

    # 5. 重建向量索引（图谱结构变化后需重建）
    try:
        pipeline.triples_chunks_store.delete(0)
    except Exception as e:
        logger.debug(f"clear triples chunks store skipped: {e}")
    pipeline._init_vector_db(batch_size=8)

    return JSONResponse(content={
        "message": "ok",
        "deleted": {
            "file": file_name,
            "disk_removed": disk_removed,
            "db_removed": True,
            "subgraph_removed": subgraph_removed,
            "vector_cleaned": True,
        },
    })
