"""存储、知识库及其底层资源的创建与复用。"""

import os
from typing import Optional

from pymilvus import MilvusClient
from sqlalchemy import URL, create_engine

from mx_rag.knowledge import KnowledgeDB, KnowledgeStore
from mx_rag.storage.document_store import MilvusDocstore
from mx_rag.storage.vectorstore import MilvusDB, OpenGaussDB

from .constants import DEFAULT_USER_ID
from .model_clients import get_embedding_dim
from .runtime import WORK_DIR, _get_milvus_url, _get_opengauss_config


def get_opengauss_vector(collection_name):
    opengauss_cfg = _get_opengauss_config()
    required = ["username", "password", "host", "port", "database"]
    if not all(opengauss_cfg.get(field) for field in required):
        raise ValueError("OpenGauss 配置不完整，请先配置 username/password/host/port/database")
    dim = get_embedding_dim()
    url = URL.create(
        "opengauss+psycopg2",
        **opengauss_cfg
    )
    engine = create_engine(url)
    vector_store = OpenGaussDB.create(
        engine=engine,
        dense_dim=dim,
        collection_name=collection_name
    )
    return vector_store


# 获取向量数据库对象
def get_milvus_vector(collection_name):
    milvus_client = MilvusClient(_get_milvus_url())
    dim = get_embedding_dim()
    vector_store = MilvusDB.create(
        client=milvus_client,
        x_dim=dim,
        collection_name=collection_name
    )
    return vector_store


def get_chunk_store(knowledge_name: str):
    milvus_client = MilvusClient(_get_milvus_url())
    return MilvusDocstore(milvus_client, collection_name=f"{knowledge_name}_chunk")


def get_chunk_vector_store(knowledge_name: str):
    return get_milvus_vector(f"{knowledge_name}_chunk_vector")


def get_graph_triples_chunks_store(knowledge_name: str):
    milvus_client = MilvusClient(_get_milvus_url())
    return MilvusDocstore(milvus_client, collection_name=f"{knowledge_name}_graph_triples_chunk")


# 获取向量数据库对象
def get_graph_triple_vector_store(knowledge_name: str):
    return get_milvus_vector(f"{knowledge_name}_graph_triple_vector")


# 获取向量数据库对象
def get_graph_chunk_vector_store(knowledge_name: str):
    return get_milvus_vector(f"{knowledge_name}_graph_chunk_vector")


# 获取向量数据库对象
def get_graph_node_vector_store(knowledge_name: str):
    return get_milvus_vector(f"{knowledge_name}_graph_node_vector")


# 获取向量数据库对象
def get_graph_concept_vector_store(knowledge_name: str):
    return get_milvus_vector(f"{knowledge_name}_graph_concept_vector")


def get_all_vector_store(knowledge_name: str):
    get_chunk_store(knowledge_name)
    get_chunk_vector_store(knowledge_name)

    get_graph_triples_chunks_store(knowledge_name)
    get_graph_triple_vector_store(knowledge_name)
    get_graph_chunk_vector_store(knowledge_name)
    get_graph_node_vector_store(knowledge_name)
    get_graph_concept_vector_store(knowledge_name)


# 获取知识库对象
def get_knowledge_db(knowledge_name: str):
    chunk_store = get_chunk_store(knowledge_name)
    vector_store = get_chunk_vector_store(knowledge_name)
    knowledge_store = KnowledgeStore(db_path=os.path.join(WORK_DIR,"knowledge_store_sql.db"))
    knowledge_store.add_knowledge(knowledge_name, user_id=DEFAULT_USER_ID)

    # 初始化知识库管理
    knowledge_db = KnowledgeDB(
        knowledge_store=knowledge_store,
        chunk_store=chunk_store,
        vector_store=vector_store,
        knowledge_name=knowledge_name,
        white_paths=["/home"],
        user_id=DEFAULT_USER_ID,
    )

    return knowledge_db


# --------------------------- 知识库元数据管理（多知识库支持） ---------------------------
_knowledge_store_cache: Optional[KnowledgeStore] = None


def get_knowledge_store() -> KnowledgeStore:
    """返回单例 KnowledgeStore（SQLite 元数据管理器），用于多知识库的创建/列表/删除。"""
    global _knowledge_store_cache
    if _knowledge_store_cache is None:
        db_path = os.path.join(WORK_DIR, "knowledge_store_sql.db")
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        _knowledge_store_cache = KnowledgeStore(db_path)
    return _knowledge_store_cache
