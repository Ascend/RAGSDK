"""知识库创建与删除接口。"""

from http import HTTPStatus

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from ..constants import DEFAULT_USER_ID
from ..ingestion_service import _clear_knowledge_ingest_markers
from ..pipelines import get_pipeline, remove_pipeline_cache
from ..media_lifecycle import drop_visual_knowledge
from ..resources import (
    get_all_vector_store,
    get_chunk_store,
    get_chunk_vector_store,
    get_knowledge_db,
    get_knowledge_store,
)
from .route_locks import with_ingest_lock


# 分别在知识库列表接口前后注册，保持原有路由顺序。
create_router = APIRouter()
delete_router = APIRouter()


class CreateKBParam(BaseModel):
    knowledge_name: str


@create_router.post("/create_knowledge_base")
async def create_knowledge_base(param: CreateKBParam):
    """创建知识图谱数据库，初始化独立存储与 pipeline。"""
    logger.info(f"create knowledge base: {param.knowledge_name}")
    ks = get_knowledge_store()
    user_id = DEFAULT_USER_ID
    if not param.knowledge_name.isidentifier():
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error": "知识库名称需为合法标识符（字母/数字/下划线）"},
        )
    if ks.check_knowledge_exist(param.knowledge_name, user_id):
        return JSONResponse(
            status_code=HTTPStatus.CONFLICT,
            content={"error": f"知识库 '{param.knowledge_name}' 已存在"},
        )
    knowledge_id = ks.add_knowledge(param.knowledge_name, user_id, role="admin")
    # 初始化该知识库的 Milvus collection 与 pipeline
    get_all_vector_store(param.knowledge_name)
    get_pipeline(param.knowledge_name)
    logger.info(f"knowledge base created: {param.knowledge_name} (id={knowledge_id})")
    return JSONResponse(content={
        "knowledge_id": knowledge_id,
        "knowledge_name": param.knowledge_name,
        "message": "知识库创建成功",
    })


@delete_router.delete("/delete_knowledge_base")
@with_ingest_lock
async def delete_knowledge_base(knowledge_name: str):
    """删除知识图谱数据库：清理图谱、向量、元数据。"""
    logger.info(f"delete knowledge base: {knowledge_name}")
    ks = get_knowledge_store()
    user_id = DEFAULT_USER_ID
    if not ks.check_knowledge_exist(knowledge_name, user_id):
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"知识库 '{knowledge_name}' 不存在"},
        )
    try:
        # 视觉集合先删除，避免文本数据清理期间仍可召回旧媒体。
        drop_visual_knowledge(knowledge_name)
        # 删除图谱与向量集合
        pipeline = get_pipeline(knowledge_name)
        pipeline.delete_graph()
        get_all_vector_store(knowledge_name)
        # 删除知识库内所有文档与成员关系
        kdb = get_knowledge_db(knowledge_name)
        kdb.delete_all()
        # 删除 chunk 向量与文档块 collection
        vector_store = get_chunk_vector_store(knowledge_name)
        chunk_store = get_chunk_store(knowledge_name)
        vector_store.drop_collection()
        chunk_store.drop_collection()
        # 从 pipeline 缓存移除
        remove_pipeline_cache(knowledge_name)
        _clear_knowledge_ingest_markers(knowledge_name)
        logger.info(f"knowledge base deleted: {knowledge_name}")
    except Exception as e:
        logger.error(f"delete knowledge base failed: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"删除失败: {e}"},
        )
    return JSONResponse(content={"message": "ok", "deleted": knowledge_name})

