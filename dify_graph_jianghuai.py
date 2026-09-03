import json
import os
import re
import time
import shutil
import asyncio
import zipfile
import tarfile
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from collections import defaultdict
from dataclasses import dataclass, field

from paddle.base import libpaddle
import uvicorn
import httpx
from http import HTTPStatus
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from starlette.responses import JSONResponse
from pymilvus import MilvusClient, DataType

from mx_rag.document.splitter import MarkdownTextSplitter, MarkdownTableSplitter
from mx_rag.knowledge import KnowledgeStore, KnowledgeDB
from mx_rag.retrievers import FullTextRetriever, Retriever
from mx_rag.storage.vectorstore import OpenGaussDB, SearchMode
from sqlalchemy import URL, create_engine

from mx_rag.embedding.service import TEIEmbedding
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from mx_rag.document import LoaderMng
from mx_rag.reranker.service import TEIReranker
from mx_rag.utils import ClientParam
from mx_rag.llm import LLMParameterConfig, Text2TextLLM, AudioTextLLM
from mx_rag.graphrag import GraphRAGPipeline
from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph
from mx_rag.graphrag.multimodal import MultimodalPrepare, MultimodalConfig
from mx_rag.utils import Lang
from mx_rag.utils.common import read_graph_file, MB
from mx_rag.document.loader import DocxLoader, CsvLoader, PowerPointLoader, MarkdownLoader, ImageLoader, \
    XlsLoader, XlsxLoader, PdfLoader, AudioLoader
from mx_rag.storage.document_store import MilvusDocstore
from mx_rag.storage.vectorstore import MilvusDB
from mx_rag.graphrag.config_manager import ConfigManager, normalize_service_url, \
    QUERY_ENTITY_EXACT_PROMPT_DEFAULT, TEXT_RAG_TEMPLATE_DEFAULT

import sys

sys.tracebacklimit = 1000
# 上传文件存储目录：默认 /home/data/files（与 video.path_mapping.local_prefix对齐）
# 可通过环境变量 UPLOAD_FILE_DIR 覆盖
upload_file_dir = os.environ.get("UPLOAD_FILE_DIR", "/home/data/files")

logger.remove(0)

logger.add(
    sink="app.log",
    enqueue=True,
    rotation="1 day",
    retention="7 day",
    encoding="utf-8",
    backtrace=True,
    diagnose=True,
    compression="zip",
)

logger.add(
    sink=sys.stdout,
    enqueue=True,
)

logger.success("start to run the server")

# --------------------------- 配置 ---------------------------
# --------------------------- 配置管理器（热更新支持） ---------------------------
WORK_DIR = os.environ.get("RAGSDK_WORK_DIR", "./data")
_config_manager = ConfigManager(work_dir=WORK_DIR)


def _get_app_config() -> Dict[str, Any]:
    return _config_manager.get_app_config()


def _get_global_token() -> str:
    return _get_app_config().get("token", "")


def _get_opengauss_config() -> Dict[str, str]:
    return _get_app_config().get("opengauss", {})


def _get_milvus_url() -> str:
    return _get_app_config().get("milvus", {}).get("url", "./data/milvus.db")

# --------------------------- API ---------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 配置生效日志：仅在配置值变化时打印一次（避免高频调用（如每次检索构建 embedding/reranker）刷屏）
_last_logged_config: Dict[str, Any] = {}


def _log_config_if_changed(tag: str, cfg_dict: Any) -> None:
    """配置值变化时打印一次生效日志，便于测试时确认控制台修改已真正生效。"""
    if _last_logged_config.get(tag) != cfg_dict:
        _last_logged_config[tag] = cfg_dict
        logger.info(f"[{tag}] {json.dumps(cfg_dict, ensure_ascii=False)}")


@app.get("/task_progress/{progress_id}")
async def get_task_progress(progress_id: str):
    """查询长任务进度。"""
    _cleanup_stale_task_progress()
    with _TASK_PROGRESS_LOCK:
        rec = deepcopy(_TASK_PROGRESS.get(progress_id))
    if not rec:
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"progress not found: {progress_id}"},
        )
    return JSONResponse(content=rec)


@app.delete("/task_progress/{progress_id}")
async def delete_task_progress(progress_id: str):
    """清理长任务进度。"""
    with _TASK_PROGRESS_LOCK:
        _TASK_PROGRESS.pop(progress_id, None)
    return JSONResponse(content={"message": "ok"})


class MultiTEIEmbedding(Embeddings):
    """多个 TEI embedding 服务的轻量负载均衡包装，保持 Embeddings 常用接口。"""

    def __init__(self, instances: List[Dict[str, str]], default_token: str):
        self.instances = [
            {
                "url": item["url"].rstrip("/"),
                "model_name": item.get("model_name", ""),
                "token": item.get("token") or default_token,
            }
            for item in instances
            if item.get("url")
        ]
        self._clients = [
            TEIEmbedding(
                url=item["url"],
                client_param=ClientParam(use_http=True, response_limit_size=10 * MB),
                token=item["token"],
                model_name=item["model_name"],
            )
            for item in self.instances
        ]
        self._rr_index = 0
        self._rr_lock = threading.Lock()

    def _next_client(self):
        with self._rr_lock:
            client = self._clients[self._rr_index % len(self._clients)]
            self._rr_index += 1
            return client

    def embed_query(self, text: str) -> List[float]:
        return self._next_client().embed_query(text)

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        batches = [
            (start, texts[start:start + batch_size])
            for start in range(0, len(texts), batch_size)
        ]
        result = [None] * len(texts)
        task_queue = queue.Queue()
        for batch_info in batches:
            task_queue.put(batch_info)

        def _run_client(client_idx: int):
            client = self._clients[client_idx]
            while True:
                try:
                    start, batch = task_queue.get_nowait()
                except queue.Empty:
                    return
                logger.info(
                    "Embedding batch submitted: server={}, model={}, start={}, size={}",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                )
                batch_start = time.time()
                vectors = client.embed_documents(batch, batch_size=batch_size)
                if len(vectors) != len(batch):
                    raise ValueError(
                        f"embedding server {self.instances[client_idx]['url']} returned {len(vectors)} "
                        f"vectors for {len(batch)} texts"
                    )
                result[start:start + len(batch)] = vectors
                logger.info(
                    "Embedding batch completed: server={}, model={}, start={}, size={}, elapsed={:.2f}s",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                    time.time() - batch_start,
                )
                task_queue.task_done()

        workers = min(len(self._clients), len(batches))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_client, idx) for idx in range(workers)]
            for future in futures:
                future.result()
        return result


class MultiTEIReranker:
    """多个 TEI reranker 服务的轻量负载均衡包装，失败时沿用空分数降级语义。"""

    def __init__(self, instances: List[Dict[str, str]], default_token: str):
        self.instances = [
            {
                "url": item["url"].rstrip("/"),
                "model_name": item.get("model_name", ""),
                "token": item.get("token") or default_token,
            }
            for item in instances
            if item.get("url")
        ]
        self._clients = [
            TEIReranker(
                url=item["url"],
                client_param=ClientParam(timeout=10, retries=0, use_http=True),
                token=item["token"],
                model_name=item["model_name"],
            )
            for item in self.instances
        ]
        self._rr_index = 0
        self._rr_lock = threading.Lock()

    def _next_client(self):
        with self._rr_lock:
            client = self._clients[self._rr_index % len(self._clients)]
            self._rr_index += 1
            return client

    def rerank(self, query: str, texts: List[str], batch_size: int = 32):
        if not texts:
            return []
        batches = [
            (start, texts[start:start + batch_size])
            for start in range(0, len(texts), batch_size)
        ]
        result = [0.0] * len(texts)
        task_queue = queue.Queue()
        for batch_info in batches:
            task_queue.put(batch_info)

        def _run_client(client_idx: int):
            client = self._clients[client_idx]
            while True:
                try:
                    start, batch = task_queue.get_nowait()
                except queue.Empty:
                    return
                logger.info(
                    "Reranker batch submitted: server={}, model={}, start={}, size={}",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                )
                batch_start = time.time()
                scores = client.rerank(query, batch, batch_size=batch_size)
                if len(scores) != len(batch):
                    raise ValueError(
                        f"reranker server {self.instances[client_idx]['url']} returned {len(scores)} "
                        f"scores for {len(batch)} texts"
                    )
                result[start:start + len(batch)] = [float(score) for score in scores]
                logger.info(
                    "Reranker batch completed: server={}, model={}, start={}, size={}, elapsed={:.2f}s",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                    time.time() - batch_start,
                )
                task_queue.task_done()

        workers = min(len(self._clients), len(batches))
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_run_client, idx) for idx in range(workers)]
                for future in futures:
                    future.result()
        except Exception as e:
            logger.error(f"multi reranker failed, fallback to empty scores: {e}")
            return []
        return result


# 获取向量模型对象
def get_embedding():
    # 初始化embedding客户端对象
    emb_cfg = _config_manager.get_embedding_config()
    instances = emb_cfg.get("instances") or [{
        "url": url,
        "model_name": emb_cfg.get("model_name", ""),
        "token": emb_cfg.get("token", ""),
    } for url in (emb_cfg.get("urls") or ([emb_cfg.get("url")] if emb_cfg.get("url") else []))]
    instances = [
        item for item in instances
        if item.get("url") and (item.get("model_name") or emb_cfg.get("model_name"))
    ]
    _log_config_if_changed("Embedding 配置生效",
                           {"instances": [
                               {"url": item.get("url"), "model_name": item.get("model_name")}
                               for item in instances
                           ]})
    if not instances:
        raise ValueError("Embedding 服务未配置，请先在服务配置中填写 Embedding 服务URL和模型名称并保存")
    # response_limit_size 放大到上限 10MB：TEIEmbedding.embed_documents 默认 32 文本/批，
    # 高维 embedding 模型（如 Qwen3-VL-Embedding-2B，2048+ 维）单批响应 JSON 可达 1MB+，
    # 超过 ClientParam 默认 1MB 会触发 RequestUtils.post "content length exceed limit"，
    # 导致入库 embedding 失败（tei get response failed）。
    # 实测 32×2048 维 ≈ 1.3MB、32×8192 维 ≈ 5.2MB，10MB 上限可覆盖主流模型；
    # 检索场景 embed_query 单文本不受影响。
    default_token = emb_cfg.get("token") or _get_global_token()
    if len(instances) > 1:
        return MultiTEIEmbedding(instances=instances, default_token=default_token)
    instance = instances[0]
    return TEIEmbedding(url=instance["url"],
                        client_param=ClientParam(use_http=True, response_limit_size=10 * MB),
                        token=instance.get("token") or default_token,
                        model_name=instance.get("model_name") or emb_cfg["model_name"])

# 获取向量模型对象
def get_embedding_dim():
    # 初始化embedding客户端对象
    emb = get_embedding()
    return len(emb.embed_query("The capital of China is Beijing."))

# 获取排序模型对象
def get_reranker():
    # 初始化embedding客户端对象
    rerank_cfg = _config_manager.get_reranker_config()
    instances = rerank_cfg.get("instances") or [{
        "url": url,
        "model_name": rerank_cfg.get("model_name", ""),
        "token": rerank_cfg.get("token", ""),
    } for url in (rerank_cfg.get("urls") or ([rerank_cfg.get("url")] if rerank_cfg.get("url") else []))]
    instances = [
        item for item in instances
        if item.get("url") and (item.get("model_name") or rerank_cfg.get("model_name"))
    ]
    _log_config_if_changed("Reranker 配置生效",
                           {"instances": [
                               {"url": item.get("url"), "model_name": item.get("model_name")}
                               for item in instances
                           ]})
    default_token = rerank_cfg.get("token") or _get_global_token()
    if not instances:
        raise ValueError("Reranker 服务未配置，请先在服务配置中填写 Reranker 服务URL和模型名称并保存")
    if len(instances) > 1:
        return MultiTEIReranker(instances=instances, default_token=default_token)
    instance = instances[0]
    return TEIReranker(url=instance["url"], client_param=ClientParam(timeout=10, retries=0, use_http=True),
                        token=instance.get("token") or default_token,
                        model_name=instance.get("model_name") or rerank_cfg["model_name"])

def get_llms():
    """从配置管理器动态构建 LLM 实例列表，支持用户自定义多实例"""
    llms = []
    llm_configs = [
        cfg for cfg in _config_manager.get_llm_configs()
        if cfg.get("base_url") and cfg.get("model_name")
    ]
    # 打印实际生效的 LLM 配置，便于测试时确认「LLM 模型配置」面板已生效
    _log_config_if_changed("LLM 配置生效", [
        {"base_url": c.get("base_url"), "model_name": c.get("model_name"),
         "max_tokens": c.get("max_tokens"), "temperature": c.get("temperature"),
         "top_p": c.get("top_p"), "timeout": c.get("timeout")} for c in llm_configs
    ])
    if not llm_configs:
        raise ValueError("LLM 服务未配置，请先在服务配置中填写 LLM 服务URL和模型名称并保存")
    for llm_config in llm_configs:
        llm = Text2TextLLM(
            base_url=llm_config["base_url"],
            model_name=llm_config["model_name"],
            llm_config=LLMParameterConfig(
                max_tokens=llm_config["max_tokens"],
                temperature=llm_config["temperature"],
                top_p=llm_config["top_p"]
            ),
            client_param=ClientParam(timeout=llm_config["timeout"], use_http=True),
            token=llm_config.get("token") or _get_global_token()
        )
        llms.append(llm)
    return llms


def _get_query_llm() -> Optional[Text2TextLLM]:
    """获取检索问答专用 LLM（graph_query/normal_query/fusion_query 的回答生成）。

    配置了检索问答模型（query_llm.enabled=True 且 service_url/model_name 完整）时返回
    对应实例；未配置/参数不完整时返回 None，调用方回退到 pipeline.primary_llm，
    完全不影响原有流程。
    """
    qcfg = _config_manager.get_query_llm_config()
    # 打印实际生效的检索问答模型配置（变化时打印一次），便于测试时确认面板已生效
    _log_config_if_changed("检索问答模型配置生效", qcfg)
    if not qcfg.get("enabled", False):
        return None
    service_url = qcfg.get("service_url", "")
    model_name = qcfg.get("model_name", "")
    if not service_url or not model_name:
        logger.warning("检索问答模型已启用但 service_url/model_name 不完整，回退到默认 LLM")
        return None
    return Text2TextLLM(
        base_url=service_url,
        model_name=model_name,
        token=qcfg.get("token", "") or _get_global_token(),
        llm_config=LLMParameterConfig(
            max_tokens=int(qcfg.get("max_tokens", 8192)),
            temperature=float(qcfg.get("temperature", 0.01)),
        ),
        client_param=ClientParam(timeout=int(qcfg.get("timeout", 180)), use_http=True),
    )


def _query_llm_answer(prompt: str, fallback_llm: Text2TextLLM, max_retries: int = 3) -> str:
    """使用检索问答专用 LLM 生成回答；未配置时回退到默认 LLM（原流程）。

    两个 LLM 均可能返回空串（服务失败），按原逻辑重试。
    """
    query_llm = _get_query_llm()
    response = ""
    for attempt in range(1, max_retries + 1):
        if query_llm is not None:
            response = query_llm.chat(prompt)
        else:
            response = fallback_llm.chat(prompt)
        if response.strip():
            break
        logger.warning(f"Failed to get response, retry {attempt}")
    if response == "":
        logger.warning(f'No response from LLM after {max_retries} attempts.')
    return response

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

# 获取文档加载器，和切分器
def get_loader_mng():
    # 初始化文档加载切分管理器
    loader_mng = LoaderMng()
    # 从配置管理器加载用户自定义切分参数
    chunk_config = _config_manager.load_chunk_config()
    # 打印实际生效的文档切分参数（变化时打印一次），便于测试时确认「文档切分」面板已生效
    _log_config_if_changed("文档切分配置生效", chunk_config)

    # 注册文档加载器，可以使用mxrag提供的，也可以使用langchain提供的，同时也可实现langchain_community.document_loaders.base.BaseLoader
    # 接口类自定义实现文档解析功能
    loader_mng.register_loader(loader_class=TextLoader, file_types=[".txt"])
    loader_mng.register_loader(loader_class=MarkdownLoader, file_types=[".md"])
    loader_mng.register_loader(loader_class=DocxLoader, file_types=[".docx"])
    loader_mng.register_loader(loader_class=XlsLoader, file_types=[".xls"])
    loader_mng.register_loader(loader_class=XlsxLoader, file_types=[".xlsx"])
    loader_mng.register_loader(loader_class=CsvLoader, file_types=[".csv"])
    loader_mng.register_loader(loader_class=PdfLoader, file_types=[".pdf"])
    loader_mng.register_loader(loader_class=PowerPointLoader, file_types=[".pptx"])

    # 图片 Loader（VLM 解析失败时的降级路径，以 base64 形式存储原图）
    loader_mng.register_loader(loader_class=ImageLoader, file_types=[".jpg", ".jpeg", ".png"])

    # 注册文档切分器，可自定义实现langchain_text_splitters.base.TextSplitter基类对文档进行切分
    # 通用文档切分器
    general_cfg = chunk_config.get("通用文档", {})
    loader_mng.register_splitter(splitter_class=CharacterTextSplitter,
                                 file_types=[".docx", ".txt", ".pdf",  ".pptx"],
                                 splitter_params={"separator": general_cfg.get("separator", r"(?<=[.?!。！？])\s*"),
                                                    "chunk_size": general_cfg.get("chunk_size", 50),
                                                    "chunk_overlap": general_cfg.get("chunk_overlap", 0),
                                                    "length_function": len,
                                                    "is_separator_regex": general_cfg.get("is_separator_regex", True)
                                                  }
                                 )
    # Markdown 切分器
    md_cfg = chunk_config.get("Markdown", {})
    loader_mng.register_splitter(splitter_class=MarkdownTextSplitter,
                                 file_types=[".md"],
                                 splitter_params={
                                                    "chunk_size": md_cfg.get("chunk_size", 200),
                                                    "chunk_overlap": md_cfg.get("chunk_overlap", 50),
                                                  }
                                 )
    # CSV XLS XLSX 切分器
    csv_cfg = chunk_config.get("CSV", {})
    loader_mng.register_splitter(splitter_class=MarkdownTableSplitter,
                                 file_types=[".csv", ".xls", ".xlsx"],
                                 splitter_params={
                                                    "chunk_size": csv_cfg.get("chunk_size", 500),
                                                    "chunk_overlap": csv_cfg.get("chunk_overlap", 0),
                                                  }
                                 )
    return loader_mng


# 获取知识库对象
def get_knowledge_db(knowledge_name: str):
    chunk_store = get_chunk_store(knowledge_name)
    vector_store = get_chunk_vector_store(knowledge_name)
    knowledge_store = KnowledgeStore(db_path=os.path.join(WORK_DIR,"knowledge_store_sql.db"))
    knowledge_store.add_knowledge(knowledge_name, user_id="knowledge_demo")

    # 初始化知识库管理
    knowledge_db = KnowledgeDB(
        knowledge_store=knowledge_store,
        chunk_store=chunk_store,
        vector_store=vector_store,
        knowledge_name=knowledge_name,
        white_paths=["/home"],
        user_id="knowledge_demo",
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


# --------------------------- Pipeline 工厂（按知识库缓存） ---------------------------
# 缓存：knowledge_name -> GraphRAGPipeline 实例
_pipeline_cache: Dict[str, "GraphRAGPipeline"] = {}


def init_global_pipeline(knowledge_name: str):
    llms = get_llms()
    # 模型
    # rerank_model = get_reranker()
    embedding_model = get_embedding()
    if not os.path.lexists(WORK_DIR):
        os.makedirs(WORK_DIR)
    # Pipeline：使用知识库专属 graph_name，确保不同知识库的图谱文件相互隔离
    safe_kb = re.sub(r'\W', '_', knowledge_name)
    graph_name = f"dify_graph_{safe_kb}"
    pipeline = GraphRAGPipeline(
        os.path.abspath(WORK_DIR), llms, embedding_model, get_embedding_dim(),
        # rerank_model=rerank_model,
        graph_name=graph_name,
        node_vector_store=get_graph_node_vector_store(knowledge_name),
        triples_vector_store=get_graph_triple_vector_store(knowledge_name),
        triples_chunks_store=get_graph_triples_chunks_store(knowledge_name),
        concept_vector_store=get_graph_concept_vector_store(knowledge_name),
    )
    return pipeline


def get_pipeline(knowledge_name: str):
    """按 knowledge_name 获取（必要时创建并缓存）GraphRAGPipeline 实例。"""
    if knowledge_name not in _pipeline_cache:
        _pipeline_cache[knowledge_name] = init_global_pipeline(knowledge_name)
    return _pipeline_cache[knowledge_name]


# 根据问题从数据库中检索相似片段
def _get_collection_dim(milvus_client, collection_name: str) -> Optional[int]:
    """读取 Milvus 集合的向量维度（首个 FLOAT/BINARY_VECTOR 字段的 dim）；读取失败返回 None。

    兼容 pymilvus 各版本 describe_collection 返回形态：
    CollectionSchema 对象（FieldSchema.dtype/.params）或 dict（fields[].dtype|type/.params）。
    """
    try:
        schema = milvus_client.describe_collection(collection_name)
    except Exception as e:
        logger.warning(f"describe_collection failed for {collection_name}: {e}")
        return None
    fields = getattr(schema, "fields", None)
    if not fields and isinstance(schema, dict):
        fields = schema.get("fields")
    if not fields:
        return None
    for f in fields:
        dtype = getattr(f, "dtype", None)
        if dtype is None and isinstance(f, dict):
            dtype = f.get("dtype") or f.get("type")  # 不同版本键名可能为 dtype/type
        try:
            dtype_val = int(dtype) if dtype is not None else None
        except (TypeError, ValueError):
            dtype_val = None
        if dtype_val in (int(DataType.FLOAT_VECTOR), int(DataType.BINARY_VECTOR)):
            params = getattr(f, "params", None)
            if params is None and isinstance(f, dict):
                params = f.get("params")
            dim = (params or {}).get("dim")
            if dim:
                return int(dim)
    return None


def _milvus_dim_error_message(e: Exception) -> Optional[str]:
    """将 Milvus 向量维度不匹配异常转换为中文提示；非维度问题返回 None（继续原异常）。"""
    msg = str(e)
    if "dimension mismatch" in msg or "dimension is not equal" in msg:
        return ("知识库向量集合维度与当前 Embedding 模型维度不一致，检索无法执行。"
                "请恢复原来的 Embedding 模型配置，或删除知识库后重新上传文档构建。"
                f"（Milvus: {msg[:120]}）")
    return None


def _check_vector_dim_mismatch(knowledge_name: str) -> Optional[str]:
    """检查知识库主向量集合维度与当前 Embedding 模型维度是否一致。

    背景：Milvus 集合维度在首次创建时固定（create_collection 对已存在集合直接跳过），
    若用户修改了 Embedding 模型配置（模型输出维度变化），检索时查询向量维度
    与集合维度不一致会抛 "vector dimension mismatch"（500 内部错误）。

    本检查在检索前执行：维度一致返回 None（正常流程零影响）；
    不一致返回中文提示（含两个集合的实际维度与处理建议）。
    """
    try:
        collection_name = f"{knowledge_name}_chunk_vector"
        milvus_client = MilvusClient(_get_milvus_url())
        if not milvus_client.has_collection(collection_name):
            return None  # 集合不存在（未入库），首次检索会按当前维度创建
        col_dim = _get_collection_dim(milvus_client, collection_name)
        if col_dim is None:
            logger.warning(f"[向量维度检查] 无法读取集合 {collection_name} 的维度，跳过预检查")
            return None  # 读取失败不阻塞检索（由 invoke 层的 MilvusException 兜底转换）
        cur_dim = get_embedding_dim()
        if col_dim != cur_dim:
            logger.warning(f"[向量维度不匹配] knowledge={knowledge_name}, collection={collection_name}, "
                           f"collection_dim={col_dim}, embedding_dim={cur_dim}")
            return (f"知识库向量集合维度（{col_dim}）与当前 Embedding 模型维度（{cur_dim}）不一致，"
                    f"检索无法执行。请恢复原来的 Embedding 模型配置，"
                    f"或删除知识库「{knowledge_name}」后重新上传文档构建。")
    except Exception as e:
        logger.warning(f"check vector dim failed: {e}")
    return None


def retrieve_similarity_docs(query, top_k, score_threshold, knowledge_name: str):
    # 检索前检查向量集合维度与当前 Embedding 模型维度是否一致：
    # 维度不匹配时 Milvus 直接抛 "vector dimension mismatch"（500），此处提前给出明确提示
    dim_msg = _check_vector_dim_mismatch(knowledge_name)
    if dim_msg:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=dim_msg)
    # 获取embedding对象
    emb = get_embedding()
    # 获取文本和向量数据库对象
    chunk_store = get_chunk_store(knowledge_name)
    vector_store = get_chunk_vector_store(knowledge_name)
    # 配置向量检索器，
    dense_retriever = Retriever(
        vector_store=vector_store,
        document_store=chunk_store,
        embed_func=emb.embed_documents,
        k=top_k,
        score_threshold=score_threshold,
    )

    # 调用检索器从向量数据库中查找出和query最相近的tok个文档chunk
    # 兜底：即使预检查未拦截（如集合维度读取失败），Milvus 抛出的维度不匹配异常
    # 也转换为 400 中文提示，避免 500 内部错误
    try:
        dense_res = dense_retriever.invoke(query)
    except Exception as e:
        dim_msg = _milvus_dim_error_message(e)
        if dim_msg:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=dim_msg)
        raise

    # 配置全文检索器，其实现原理为BM25检索
    full_text_retriever = FullTextRetriever(document_store=chunk_store, k=top_k)

    full_text_res = full_text_retriever.invoke(query)

    # 合并检索结果
    docs = dense_res + full_text_res

    # 两路检索，可能检索到重复的片段，去重处理
    contents = set()
    new_docs = []
    for doc in docs:
        if doc.page_content not in contents:
            new_docs.append(doc)
            contents.add(doc.page_content)

    logger.info("retrieve similarity chunks from knowledge successfully")
    return new_docs


def _get_multimodal_config():
    """从 ConfigManager 读取多模态配置，创建 MultimodalConfig 实例"""
    mm_cfg = _config_manager.get_multimodal_config()
    parser_servers = [
        server for server in (mm_cfg.get("parser_servers") or [mm_cfg.get("parser_server")])
        if server
    ]
    # 打印实际生效的多模态解析配置（变化时打印一次），便于测试时确认「多模态解析」面板已生效
    _log_config_if_changed("多模态解析配置生效", {
        "enabled": mm_cfg.get("enabled"),
        "parser_server": mm_cfg.get("parser_server"),
        "parser_servers": parser_servers,
        "output_folder": mm_cfg.get("output_folder"),
        "image_parser": mm_cfg.get("image_parser"),
        "vlm_servers": mm_cfg.get("vlm_servers"),
        "vlm_model_name": mm_cfg.get("vlm_model_name"),
        "vlm_max_tokens": mm_cfg.get("vlm_max_tokens"),
        "vlm_temperature": mm_cfg.get("vlm_temperature"),
        "vlm_timeout": mm_cfg.get("vlm_timeout"),
    })
    output_folder = mm_cfg.get("output_folder")
    # SecDirCheck 要求 output_folder 必须为绝对路径，将相对路径转换为绝对路径
    if output_folder and not os.path.isabs(output_folder):
        output_folder = os.path.abspath(output_folder)
    # MultimodalConfig 仅在 output_folder 为空时创建默认目录，自定义路径需预先创建
    # 否则 SecDirCheck 会因目录不存在抛出 PathNotDirException
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    if not mm_cfg.get("enabled", False):
        raise ValueError("多模态解析未启用，请先在服务配置中启用并保存多模态解析配置")
    if not parser_servers:
        raise ValueError("MinerU 解析服务未配置，请先填写 MinerU 服务URL并保存")
    if not mm_cfg.get("vlm_servers") or not mm_cfg.get("vlm_model_name"):
        raise ValueError("VLM 服务未配置，请先填写 VLM 服务URL和模型名称并保存")
    return MultimodalConfig(
        parser_server=mm_cfg.get("parser_server") or parser_servers[0],
        parser_servers=parser_servers,
        vlm_servers=mm_cfg["vlm_servers"],
        vlm_model_name=mm_cfg["vlm_model_name"],
        vlm_token=mm_cfg.get("vlm_token", ""),
        output_folder=output_folder,
        merge_type=mm_cfg.get("merge_type", "replace"),
        # 以下为可选配置项，若 CONFIG 未设置则使用 MultimodalConfig 默认值
        vlm_model_path=mm_cfg.get("vlm_model_path"),
        vlm_headers=mm_cfg.get("vlm_headers", {"Content-Type": "application/json"}),
        emb_model_path=mm_cfg.get("emb_model_path"),
        emb_server_url=mm_cfg.get("emb_server_url"),
        emb_model_name=mm_cfg.get("emb_model_name"),
        filter_type=mm_cfg.get("filter_type", 4),
        truncate_dim=mm_cfg.get("truncate_dim", 512),
        num_workers_per_server=mm_cfg.get("num_workers_per_server", 8),
        batch_size=mm_cfg.get("batch_size", 64),
        prompt_path=mm_cfg.get("prompt_path"),
        vlm_result_name=mm_cfg.get("vlm_result_name", "tmp"),
        device=mm_cfg.get("device", "npu:0"),
        timeout=mm_cfg.get("vlm_timeout", mm_cfg.get("timeout", 300)),
    )


def _check_multimodal_needed(file_path):
    """判断文件是否需要多模态解析（支持 .pdf、.pptx、.docx、图片、音频及视频格式）。

    注意：.xls / .xlsx / .csv 不再走 MinerU —— 大表格经 MinerU 转 md 后切分质量差，
    改由 get_loader_mng 的 XlsLoader/XlsxLoader/CsvLoader + MarkdownTableSplitter 直接按
    数据行切分（每片为合法子表格），再走后续入库流程。

    音频文件不受 multimodal.enabled 总开关约束：是否解析由音频解析配置
    （audio.enabled）单独控制，未启用时在音频分支给出明确错误提示。
    """
    if _is_audio_file(file_path):
        return True
    mm_cfg = _config_manager.get_multimodal_config()
    if not mm_cfg.get("enabled", False):
        return False
    multimodal_exts = {
        ".pdf", ".pptx", ".docx",
        ".jpg", ".jpeg", ".png",
        ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    }
    file_ext = Path(file_path).suffix.lower()
    return file_ext in multimodal_exts


# 图片文件扩展名集合，用于区分图片分支与文档分支
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# 视频文件扩展名集合，用于区分视频分支与文档/图片分支
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

# 音频文件扩展名集合（纯音频格式，走 ASR 语音转写分支）。
# 注意：.mp4 同时是视频容器格式，继续走视频解析分支以保持原有行为；
# .acc 为用户侧常见笔误扩展名（标准为 .aac），一并纳入兼容。
AUDIO_EXTENSIONS = {".aac", ".acc", ".mp3", ".wav"}

# 多模态解析后入库文档名变为 {stem}.md 的文件类型（与 _process_multimodal_upload
# 的转换规则一致：pdf/pptx/docx 走 MinerU、图片走 md 路径、音频走 ASR 转写稿）。
# 图片还可能在解析失败时降级为 ImageLoader（按原文件名入库），因此图片查重需双候选。
MD_INGEST_EXTENSIONS = {".pdf", ".pptx", ".docx", ".jpg", ".jpeg", ".png",
                        ".aac", ".acc", ".mp3", ".wav"}

# 可合并进入一次 MinerU batch 的文档类型。图片、音频、视频和表格仍走原链路。
MINERU_BATCH_EXTENSIONS = {".pdf", ".pptx", ".docx"}


def _is_audio_file(file_path):
    """判断文件是否为音频文件（ASR 语音转写分支）"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in AUDIO_EXTENSIONS


def _is_image_file(file_path):
    """判断文件是否为独立图片文件（非文档中嵌入的图片）"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in IMAGE_EXTENSIONS


def _html_table_to_markdown(text: str) -> str:
    """将文本中的 HTML 表格（<table>...<tr>...<td>...</td>...</tr>...</table>）转换为 Markdown 表格。

    用于清洗 VLM 输出——部分 VLM 会无视 prompt 中"禁止 HTML"的要求输出 HTML 表格。
    采用字符串扫描实现，不引入 BeautifulSoup 等重度依赖。
    支持自闭合标签 <td/> 和列数补齐（空单元格用空字符串填充）。
    """
    import re
    # 匹配 <table ...>...</table>（非贪婪，允许属性）
    table_pattern = re.compile(r"<table[^>]*>(.*?)</table>", re.DOTALL | re.IGNORECASE)
    row_pattern = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
    cell_pattern = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
    # 自闭合标签 <td/> <td /> <th/>
    self_closing_pattern = re.compile(r"<t[dh][^>]*/>", re.IGNORECASE)

    def _convert_table(match):
        inner = match.group(1)
        rows = row_pattern.findall(inner)
        if not rows:
            return match.group(0)
        md_rows = []
        max_cols = 0
        for row in rows:
            # 先把自闭合标签 <td/> 替换为 <td></td>，确保正则能匹配到空单元格
            row_normalized = self_closing_pattern.sub(
                lambda m: m.group(0).replace("/>", "></t" + m.group(0)[2] + ">"), row
            )
            cells = cell_pattern.findall(row_normalized)
            # 清理单元格内 HTML 标签和首尾空白
            cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
            if cells:
                md_rows.append(cells)
                max_cols = max(max_cols, len(cells))
        if not md_rows:
            return match.group(0)
        # 补齐列数：所有行对齐到最大列数，缺失的单元格用空字符串填充
        for cells in md_rows:
            while len(cells) < max_cols:
                cells.append("")
        # 转为 Markdown 表格行
        md_lines = ["| " + " | ".join(cells) + " |" for cells in md_rows]
        # 在第一行（表头）后插入分隔行 |---|---|...
        separator = "| " + " | ".join(["---"] * max_cols) + " |"
        md_lines.insert(1, separator)
        return "\n".join(md_lines)

    return table_pattern.sub(_convert_table, text)


def _strip_chain_of_thought(text: str) -> str:
    """剥离 VLM 输出中的思维链过程文字。

    部分模型会无视 prompt 输出"第一步：判断图片类型..."等过程性段落，
    这些是检索噪声，需剔除。策略：删除以"第X步："开头的行及其后续说明段落，
    保留 Markdown 表格（| 开头）和正常描述段落。
    """
    import re
    lines = text.split("\n")
    result_lines = []
    skip_mode = False
    final_marker_pattern = re.compile(r"^(最终描述|最终结果|最终结论|图片描述|识别结果|整理结果|最终|结果|结论|描述)[：:]")
    step_marker_pattern = re.compile(r"^第[一二三四五六七八九十0-9]+步[：:]")
    process_marker_pattern = re.compile(r"^(判断图片类型|按类型提取|提取与整理|校验|核查)[：:]")
    for line in lines:
        stripped = line.strip()
        # 检测"第X步："引导行（中英文数字）
        if step_marker_pattern.match(stripped):
            skip_mode = True
            continue
        # 检测其他常见过程性引导
        if process_marker_pattern.match(stripped):
            skip_mode = True
            continue
        # 遇到表格行（| 开头）或非空非引导行时，结束跳过模式
        if stripped.startswith("|") or (stripped and (not skip_mode or final_marker_pattern.match(stripped))):
            skip_mode = False
            if final_marker_pattern.match(stripped):
                result_lines.append(final_marker_pattern.sub("", stripped).strip())
            else:
                result_lines.append(line)
        elif not stripped:
            # 空行：若在跳过模式中则忽略，否则保留
            if not skip_mode:
                result_lines.append(line)
        # 在 skip_mode 中的非空非表格行继续跳过
    return "\n".join(result_lines)


async def _process_image_to_md(file_path):
    """对单张图片执行 VLM 多轮推理生成精确描述，并写入 .md 文件供后续切分入库流程使用。

    流程：
      1. 调用 VLMInferenceEngine 对图片执行多轮推理（init_prompt → fine_prompt）
      2. 清洗描述文本：剥离思维链过程、HTML表格转Markdown、截断检测
      3. 写入与图片同名的 .md 文件（md_splitter 已支持该格式作为 image_caption 受保护块）
    返回：生成的 .md 文件路径；失败时返回 None
    """
    try:
        multimodal_config = _get_multimodal_config()
        # 延迟导入，避免服务启动时即加载多模态依赖
        from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine
        from mx_rag.graphrag.prompts.multimodal_prompt import (
            IMAGE_INIT_PROMPT_CN,
            IMAGE_FINE_PROMPT_CN,
        )

        engine = VLMInferenceEngine(multimodal_config)
        loop_count = len(multimodal_config.vlm_servers)

        # 第1轮：init_prompt 生成初步描述
        batch = [[IMAGE_INIT_PROMPT_CN, file_path]]
        descriptions = await engine.run(batch, idx=0)
        text = descriptions[0] if descriptions else ""

        # 第2~N轮：基于上一轮结果用 fine_prompt 精炼
        for i in range(1, loop_count):
            fine_batch = [[text + IMAGE_FINE_PROMPT_CN, file_path]]
            fine_results = await engine.run(fine_batch, idx=i)
            if fine_results and fine_results[0]:
                text = fine_results[0]

        if not text:
            logger.warning(f"VLM produced empty description for image: {file_path}")
            return None

        # ===== 清洗阶段 =====
        # 1. 统一换行符
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. HTML 表格转 Markdown 表格（VLM 可能无视 prompt 要求输出 HTML）
        text = _html_table_to_markdown(text)

        # 3. 剥离思维链过程文字（"第一步："/"第二步："/"第X步："引导段落）
        #    这些过程性说明是检索噪声，需剔除只保留最终数据
        text = _strip_chain_of_thought(text)

        # 4. 常规清洗：去每行首尾空格、合并连续空行、行内合并连续空格（保留表格 | 对齐）
        lines = text.split("\n")
        cleaned_lines = [line.rstrip() for line in lines]
        deduped_lines = []
        prev_empty = False
        for line in cleaned_lines:
            if not line.strip():
                if not prev_empty:
                    deduped_lines.append("")
                prev_empty = True
            else:
                # 表格行（以 | 开头或包含多个 |）保留原始对齐，不合并空格
                # 非表格行合并连续空格
                if line.lstrip().startswith("|") or line.count("|") >= 2:
                    deduped_lines.append(line)
                else:
                    deduped_lines.append(" ".join(line.split()))
                prev_empty = False
        cleaned_text = "\n".join(deduped_lines).strip()

        if not cleaned_text:
            logger.warning(f"cleaned description is empty for image: {file_path}")
            return None

        # 5. 截断检测：若结果以 "..." / "......" / "等等" 结尾，记录 warning 便于运维定位
        stripped_tail = cleaned_text.rstrip()
        if stripped_tail.endswith(("......", "...", "等等", "等")):
            logger.warning(
                f"image description may be truncated for: {file_path}, "
                f"tail={stripped_tail[-20:]}"
            )

        # 6. 保底检查：若清洗后仍含 HTML 表格标签，强制再转换一次
        #    防止多轮推理中后续轮次把已转换的 Markdown 又变回 HTML
        if "<table" in cleaned_text.lower():
            logger.warning(
                f"HTML table residue detected after cleaning for: {file_path}, "
                f"forcing second conversion"
            )
            cleaned_text = _html_table_to_markdown(cleaned_text)

        # 写入 .md 文件：
        # - 若提取结果含 Markdown 表格语法（|）或 HTML 表格，直接写入结构化内容，保留表格便于检索
        # - 否则写为普通文本，避免前端 Markdown 渲染把 ![](描述) 当图片吞掉
        md_path = os.path.splitext(file_path)[0] + ".md"
        with open(md_path, "w", encoding="utf-8") as f:
            if "|" in cleaned_text and cleaned_text.count("|") >= 4:
                # 表格类内容：直接写入结构化 Markdown
                f.write(cleaned_text + "\n")
            else:
                # 非表格类内容：写为可直接展示、可检索的语义描述
                single_line = cleaned_text.replace("\n", " ").strip()
                while "  " in single_line:
                    single_line = single_line.replace("  ", " ")
                f.write(f"图片描述：{single_line}\n")
        logger.info(f"image description generated, markdown file: {md_path}")
        return md_path
    except Exception as e:
        logger.error(f"image to markdown conversion failed: {e}")
        return None


def _looks_like_real_image_reference(value: str) -> bool:
    """判断 Markdown 图片目标是否为真实图片引用，而不是描述文本。"""
    normalized = value.strip().split("?", 1)[0].split("#", 1)[0]
    suffix = Path(normalized).suffix.lower()
    return (
        normalized.lower().startswith(("http://", "https://", "data:image/"))
        or suffix in IMAGE_EXTENSIONS
        or "/" in normalized
        or "\\" in normalized
    )


def _remove_standalone_markdown_images(markdown: str) -> str:
    """移除真实图片占位；若 ![](文本) 中是描述，则转成普通文本保留。"""
    lines = []
    image_line_pattern = re.compile(r"^\s*!\[[^\]]*\]\(([^\)]*)\)\s*$")
    for line in markdown.splitlines():
        match = image_line_pattern.match(line)
        if match:
            image_target = match.group(1).strip()
            if image_target and not _looks_like_real_image_reference(image_target):
                if image_target.startswith("图片描述："):
                    lines.append(image_target)
                else:
                    lines.append(f"图片描述：{image_target}")
            continue
        lines.append(line)
    return "\n".join(lines)


def _remove_mineru_flowchart_noise(markdown: str) -> str:
    """移除 MinerU 偶发生成的 flowchart/mermaid 噪声块。"""
    if not markdown:
        return markdown

    markdown = re.sub(
        r"<details>\s*<summary>\s*flowchart\s*</summary>.*?</details>",
        "",
        markdown,
        flags=re.IGNORECASE | re.DOTALL,
    )
    markdown = re.sub(
        r"```mermaid\s+.*?```",
        "",
        markdown,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return markdown


IMAGE_SEMANTIC_DESCRIPTION_MAX_LEN = 160


def _trim_image_semantic_description(description: str, max_len: int = IMAGE_SEMANTIC_DESCRIPTION_MAX_LEN) -> str:
    """将整图语义描述压到单个短 chunk 内，避免水印尾巴被单独切出。"""
    if len(description) <= max_len:
        return description

    boundary = max(
        description.rfind("。", 0, max_len + 1),
        description.rfind("；", 0, max_len + 1),
        description.rfind("，", 0, max_len + 1),
    )
    if boundary >= max_len * 0.65:
        return description[:boundary + 1].strip()
    return description[:max_len].rstrip("，；、 ") + "。"


def _normalize_image_semantic_description(text: str) -> str:
    """清洗 VLM 整图描述，输出可直接展示的单段图片语义文本。"""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _html_table_to_markdown(text)
    text = _strip_chain_of_thought(text)
    text = _remove_standalone_markdown_images(text)
    text = _remove_mineru_flowchart_noise(text)

    kept_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "水印" in stripped or stripped.startswith("@") or "知乎" in stripped:
            continue
        # 整图语义描述只保留自然语言，表格明细仍由 MinerU 表格片段承载。
        if stripped.startswith("|") or stripped.startswith(("#", "-", "*")):
            continue
        kept_lines.append(" ".join(stripped.split()))

    description = " ".join(kept_lines).strip()
    while "  " in description:
        description = description.replace("  ", " ")
    description = _trim_image_semantic_description(description)
    if description.startswith("图片描述："):
        return description
    return f"图片描述：{description}" if description else ""


async def _generate_image_semantic_description(file_path: str) -> str:
    """为独立图片生成整图语义描述，用于补齐 MinerU 表格解析缺失的图片说明。"""
    try:
        multimodal_config = _get_multimodal_config()
        from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine

        prompt = (
            "请用不超过120字的一段中文描述这张图片的整体视觉语义，重点说明非表格图像区域中的主体、"
            "空间关系、标注含义和关键可见文字。若图片同时包含表格，只需概括表格存在，不要输出表格明细。"
            "不要输出水印、账号名或来源署名。直接输出最终描述，不要输出分析过程。"
        )
        engine = VLMInferenceEngine(multimodal_config)
        descriptions = await engine.run([[prompt, file_path]], idx=0)
        return _normalize_image_semantic_description(descriptions[0] if descriptions else "")
    except Exception as e:
        logger.warning(f"image semantic description generation failed for {file_path}: {e}")
        return ""


async def _process_image_via_mineru(file_path: str):
    """使用 MinerU 服务解析图片为 Markdown（复用 8382 端口的 DocumentParser）。

    与 _process_image_to_md 并列，由 _process_multimodal_upload 根据
    mm_cfg["image_parser"]（ConfigManager 多模态配置）分流调用。

    流程：
      1. 复用 mx_rag.graphrag.multimodal.parser.DocumentParser 提交 MinerU 任务
         （POST /tasks → 轮询 GET /tasks/{id} → 下载 ZIP → 解压）
      2. 读取 MinerU 输出的 .md，复用 _html_table_to_markdown + _strip_chain_of_thought 清洗
      3. 重命名为 {图片名}.md，与 VLM 路径产出格式一致，下游 MarkdownLoader 无感知

    Args:
        file_path: 图片文件绝对路径

    Returns:
        成功时返回生成的 .md 文件绝对路径；失败时返回 None（由调用方降级到 VLM）
    """
    try:
        multimodal_config = _get_multimodal_config()
        # 图片解析专用输出目录，与文档解析输出隔离，避免文件污染
        mm_cfg = _config_manager.get_multimodal_config()
        image_output_folder = mm_cfg.get(
            "image_output_folder",
            os.path.join(multimodal_config.output_folder, "images"),
        )
        image_output_folder = os.path.abspath(image_output_folder)
        os.makedirs(image_output_folder, exist_ok=True)

        # 构造图片解析专用 config（仅覆盖 output_folder，其余参数复用）
        from copy import deepcopy
        image_config = deepcopy(multimodal_config)
        image_config.output_folder = image_output_folder

        # 复用 DocumentParser（MinerU 客户端，已封装任务提交/轮询/下载/解压）
        # 注：parse 是同步阻塞操作（含 HTTP 轮询），用 asyncio.to_thread 包装避免阻塞事件循环
        from mx_rag.graphrag.multimodal.parser import DocumentParser
        parser = DocumentParser(image_config)
        md_files, _image_files = await asyncio.to_thread(parser.parse, [file_path])

        if not md_files:
            logger.warning(f"MinerU produced no markdown for image: {file_path}")
            return None

        # 按 basename 精确匹配本次图片对应的 .md，避免取到 image_output_folder 中
        # 上一次解析遗留的历史 .md 文件（image_output_folder 为共享目录，不会自动清理）
        expected_md_name = Path(file_path).stem + ".md"
        matched = [m for m in md_files if Path(m).name == expected_md_name]
        if matched:
            source_md = matched[0]
            logger.info(f"MinerU image md matched by filename: {source_md} "
                        f"(total candidates: {len(md_files)})")
        else:
            # 兜底：MinerU 偶发将 md 命名为 full_dump/model_output 等通用名时，
            # 取 image_output_folder 下最新修改的 .md（按 mtime 排序）
            md_files_by_mtime = sorted(md_files, key=lambda p: os.path.getmtime(p), reverse=True)
            source_md = md_files_by_mtime[0]
            logger.warning(
                f"MinerU image md no match for '{expected_md_name}', "
                f"using latest by mtime: {source_md}, all candidates: {md_files}"
            )

        # MinerU 输出的 .md 文件名可能与原图片名不一致，统一重命名为 {图片名}.md
        # 以兼容下游 md_splitter 的 image_caption 保护逻辑（与 VLM 路径行为一致）
        target_md = os.path.splitext(file_path)[0] + ".md"

        # 读取 MinerU 输出，复用现有清洗逻辑（HTML→Markdown、剥离思维链）
        with open(source_md, "r", encoding="utf-8") as f:
            raw_content = f.read()

        # 清洗：HTML 表格转 Markdown（MinerU 输出表格为 HTML 格式嵌入 Markdown）
        cleaned_content = _html_table_to_markdown(raw_content)
        # 保底剥离思维链（MinerU 一般不输出，保底防御）
        cleaned_content = _strip_chain_of_thought(cleaned_content)
        # MinerU 对独立图片常保留 ![](images/xxx) 占位，前端 st.write 会渲染为空图。
        cleaned_content = _remove_standalone_markdown_images(cleaned_content)
        # MinerU 偶发把图片箭头/编号误转成 Mermaid flowchart，属于检索噪声。
        cleaned_content = _remove_mineru_flowchart_noise(cleaned_content)

        semantic_description = await _generate_image_semantic_description(file_path)
        if semantic_description and semantic_description not in cleaned_content:
            cleaned_content = f"{semantic_description}\n\n{cleaned_content.strip()}"

        if not cleaned_content.strip():
            logger.warning(f"MinerU output is empty after cleaning for: {file_path}")
            return None

        # 写入与图片同名的 .md 文件，下游链路零感知
        with open(target_md, "w", encoding="utf-8") as f:
            f.write(cleaned_content.strip() + "\n")

        logger.info(f"MinerU image description generated, markdown file: {target_md}")
        return target_md
    except Exception as e:
        logger.error(f"MinerU image parsing failed for {file_path}: {e}")
        return None


# ── 视频处理：常量、数据结构、工具函数（与 _process_image_to_md 同级）──

# 大文件流式写入块大小
VIDEO_CHUNK_SIZE = 1024 * 1024  # 1MB per chunk
# 视频文件大小上限：2GB
VIDEO_MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024
# 视频上传并发控制（可通过环境变量 VIDEO_UPLOAD_CONCURRENCY 调整）
VIDEO_UPLOAD_CONCURRENCY = int(os.environ.get("VIDEO_UPLOAD_CONCURRENCY", "3"))
_video_upload_semaphore = asyncio.Semaphore(VIDEO_UPLOAD_CONCURRENCY)

# ── 批量上传并行控制 ──
# 解析阶段并行度：限制同时解析（VLM/MinerU/切分）的文件数，防止内存/VLM服务过载
# 可通过环境变量 PARSE_CONCURRENCY 调整
PARSE_CONCURRENCY = int(os.environ.get("PARSE_CONCURRENCY", "4"))
_parse_semaphore = asyncio.Semaphore(PARSE_CONCURRENCY)
# 入库阶段互斥锁：build_graph 共享 pipeline.docs/self.graph，必须串行
_ingest_lock = asyncio.Lock()

# ==================== 待确认入库的解析结果暂存区 ====================
# 两阶段上传（ingest_mode="manual"）：
#   阶段1  /upload_file 只解析+切分，结果暂存于此（含 knowledge_name 与 parse_results）
#   阶段2  /confirm_ingest 用暂存结果执行抽取+入库；/cancel_ingest 丢弃
# 键为 task_id(uuid)；确认/取消后即删除；每次 manual 上传顺带清理超过 1 小时的陈旧暂存。
_PENDING_INGEST: Dict[str, dict] = {}
_PENDING_INGEST_TTL_SECONDS = 3600
_PENDING_INGEST_LOCK = threading.RLock()

# ==================== 长任务进度暂存区 ====================
# 前端上传/入库请求仍保持阻塞返回；progress_id 用于另一路轮询真实阶段与当前文件。
_TASK_PROGRESS: Dict[str, dict] = {}
_TASK_PROGRESS_TTL_SECONDS = 3600
_TASK_PROGRESS_LOCK = threading.RLock()


def _cleanup_stale_task_progress() -> None:
    """清理超过 TTL 的任务进度（防止异常断开后长期占用内存）。"""
    now = time.time()
    with _TASK_PROGRESS_LOCK:
        stale = [pid for pid, rec in _TASK_PROGRESS.items()
                 if now - rec.get("updated_at", rec.get("created_at", 0)) > _TASK_PROGRESS_TTL_SECONDS]
        for pid in stale:
            _TASK_PROGRESS.pop(pid, None)
            logger.info(f"[_TASK_PROGRESS] cleaned stale task progress: {pid}")


def _progress_init(progress_id: Optional[str], *, total_files: int, message: str) -> None:
    """初始化长任务进度；progress_id 为空时保持旧行为。"""
    if not progress_id:
        return
    _cleanup_stale_task_progress()
    now = time.time()
    with _TASK_PROGRESS_LOCK:
        _TASK_PROGRESS[progress_id] = {
            "progress_id": progress_id,
            "status": "running",
            "stage": "准备",
            "current_file": "",
            "total_files": max(int(total_files or 0), 0),
            "completed_files": 0,
            "failed_files": 0,
            "percent": 0.02,
            "message": message,
            "details": [],
            "created_at": now,
            "updated_at": now,
        }


def _progress_update(progress_id: Optional[str], **updates) -> None:
    """更新长任务进度；不存在时静默忽略，保证不影响主流程。"""
    if not progress_id:
        return
    with _TASK_PROGRESS_LOCK:
        rec = _TASK_PROGRESS.get(progress_id)
        if not rec:
            return
        rec.update(updates)
        rec["updated_at"] = time.time()


def _progress_step(progress_id: Optional[str], *, stage: str, current_file: str,
                   message: Optional[str] = None, percent: Optional[float] = None) -> None:
    """记录当前正在处理的文件与阶段。"""
    updates = {
        "status": "running",
        "stage": stage,
        "current_file": current_file or "",
        "message": message or f"{stage}: {current_file}",
    }
    if percent is not None:
        updates["percent"] = min(max(float(percent), 0.0), 0.99)
    _progress_update(progress_id, **updates)


def _progress_file_done(progress_id: Optional[str], *, filename: str, success: bool,
                        message: str) -> None:
    """记录单文件处理结束并推进文件级进度。"""
    if not progress_id:
        return
    with _TASK_PROGRESS_LOCK:
        rec = _TASK_PROGRESS.get(progress_id)
        if not rec:
            return
        rec["completed_files"] = int(rec.get("completed_files", 0)) + 1
        if not success:
            rec["failed_files"] = int(rec.get("failed_files", 0)) + 1
        total = max(int(rec.get("total_files", 0)), 1)
        rec["percent"] = min(0.98, max(float(rec.get("percent", 0.0)), rec["completed_files"] / total))
        rec["message"] = message
        rec["details"] = (rec.get("details") or []) + [{
            "file": filename,
            "success": success,
            "message": message,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }]
        rec["updated_at"] = time.time()


def _progress_finish(progress_id: Optional[str], *, success: bool, message: str) -> None:
    """标记长任务结束。"""
    if not progress_id:
        return
    _progress_update(
        progress_id,
        status="complete" if success else "error",
        stage="完成" if success else "失败",
        current_file="",
        percent=1.0,
        message=message,
    )


def _cleanup_stale_pending_ingest() -> None:
    """清理超过 TTL 的陈旧暂存（防止长期未确认导致内存泄漏）。"""
    now = time.time()
    with _PENDING_INGEST_LOCK:
        stale = [tid for tid, rec in _PENDING_INGEST.items()
                 if now - rec.get("created_at", 0) > _PENDING_INGEST_TTL_SECONDS]
        for tid in stale:
            _PENDING_INGEST.pop(tid, None)
            logger.info(f"[_PENDING_INGEST] cleaned stale task: {tid}")


def _preview_parse_result(parse_result: dict) -> dict:
    """把内部 parse_result 转成前端可安全轮询展示的轻量结构。"""
    item = {
        "filename": parse_result.get("filename"),
        "info": parse_result.get("info"),
        "error_info": parse_result.get("error_info"),
        "skipped": parse_result.get("skipped", False),
    }
    if not item["error_info"] and not item["skipped"] and parse_result.get("docs"):
        item["chunks"] = [
            {"page_content": d.page_content, "metadata": d.metadata}
            for d in parse_result["docs"]
        ]
    return item


def _pending_snapshot(task_id: str) -> Optional[dict]:
    """返回 pending 任务快照，files 按上传顺序排序。"""
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return None
        snapshot = {
            "task_id": task_id,
            "knowledge_name": record.get("knowledge_name"),
            "status": record.get("status", "complete"),
            "total_files": int(record.get("total_files", len(record.get("files", []))) or 0),
            "parsed_files": int(record.get("parsed_files", len(record.get("files", []))) or 0),
            "failed_files": int(record.get("failed_files", 0) or 0),
            "message": record.get("message", ""),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at", record.get("created_at")),
        }
        files = deepcopy(record.get("files", []))
        files.sort(key=lambda item: item.get("_upload_index", 10 ** 9))
        for item in files:
            item.pop("_upload_index", None)
        snapshot["files"] = files
        snapshot["ready_files"] = [
            item.get("filename") for item in files
            if item.get("filename") and not item.get("error_info") and not item.get("skipped")
        ]
        return snapshot


def _pending_add_parse_result(task_id: str, parse_result: dict) -> None:
    """追加一个已解析文件到 pending 任务，供前端立即确认入库。"""
    preview = _preview_parse_result(parse_result)
    upload_index = parse_result.get("_upload_index", 10 ** 9)
    preview["_upload_index"] = upload_index
    now = time.time()
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return
        record.setdefault("results", []).append(parse_result)
        record.setdefault("files", []).append(preview)
        record["parsed_files"] = int(record.get("parsed_files", 0) or 0) + 1
        if parse_result.get("error_info"):
            record["failed_files"] = int(record.get("failed_files", 0) or 0) + 1
        record["updated_at"] = now
        record["message"] = parse_result.get("error_info") or f"解析完成：{parse_result.get('filename', '')}"


def _pending_finish(task_id: str, status: str, message: str) -> None:
    """标记 pending 解析任务结束。"""
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return
        record["status"] = status
        record["message"] = message
        record["updated_at"] = time.time()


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


def _is_video_file(file_path: str) -> bool:
    """判断文件是否为支持的视频格式"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in VIDEO_EXTENSIONS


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


async def _save_upload_file_stream(file: UploadFile, dest_path: str) -> int:
    """流式写入上传文件到磁盘，返回文件总字节数。

    分块读取避免一次性加载大文件到内存，每块 1MB。
    优化点：任何异常（超限 / IO 错误 / 上传中断）均清理已写入的部分文件，
    避免大文件残留；文档示例仅在超限时清理（§2.3.3 超限清理/临时文件按需清理）。
    """
    total_size = 0
    try:
        with open(dest_path, "wb") as f:
            while True:
                chunk = await file.read(VIDEO_CHUNK_SIZE)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > VIDEO_MAX_FILE_SIZE:
                    raise ValueError(
                        f"File size exceeds limit ({VIDEO_MAX_FILE_SIZE} bytes)"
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


class UploadError(Exception):
    """上传过程中可预期的错误，携带 HTTP 状态码与错误信息。"""
    def __init__(self, status_code: int, error_info: str):
        self.status_code = status_code
        self.error_info = error_info
        super().__init__(error_info)


# 上传文件白名单与大小限制
_UPLOAD_ALLOWED_EXTENSIONS = {
    ".txt", ".md", ".docx", ".pdf", ".pptx", ".xls", ".xlsx", ".csv",
    ".jpg", ".jpeg", ".png",
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    ".aac", ".acc", ".mp3", ".wav",
    ".zip", ".tar", ".gz", ".tgz",
}
_UPLOAD_MAX_FILE_SIZE = 50 * 1024 * 1024  # 非视频文件 50MB

# 压缩包扩展名集合，用于区分压缩包分支与普通文件分支
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz"}
# 压缩包安全限制：文件数上限、解压后总大小上限、嵌套深度
MAX_ARCHIVE_FILE_COUNT = 500
MAX_ARCHIVE_TOTAL_SIZE = 2 * 1024 * 1024 * 1024  # 2GB
MAX_ARCHIVE_DEPTH = 3  # 嵌套压缩包最大解压层数（防 zip bomb 递归）

# 诊断日志：启动时打印上传白名单，确认新代码已加载（用于排查 zip 被拒问题）
logger.info(f"[DIAG] _UPLOAD_ALLOWED_EXTENSIONS loaded {len(_UPLOAD_ALLOWED_EXTENSIONS)} extensions: "
            f"{sorted(_UPLOAD_ALLOWED_EXTENSIONS)}")
logger.info(f"[DIAG] ARCHIVE_EXTENSIONS = {sorted(ARCHIVE_EXTENSIONS)}")
logger.info(f"[DIAG] .zip in whitelist? {'.zip' in _UPLOAD_ALLOWED_EXTENSIONS}")


def _repair_filename_encoding(filename: str) -> str:
    """修复 multipart 上传时中文文件名编码错误。

    问题：requests 库在前端将中文文件名编码为 GBK 字节放入 Content-Disposition 头，
    python-multipart 在后端按 latin-1/CP437 解码，导致乱码。

    修复策略：尝试多种 src→dst 编码路径，若结果包含中文字符则视为修复成功。
    """
    if not filename or filename.isascii():
        return filename
    # 已经是正常中文（直接可读），无需修复
    if any('\u4e00' <= c <= '\u9fff' for c in filename):
        return filename
    # 尝试多种编码修复路径
    for src_enc, dst_enc in [
        ('latin-1', 'utf-8'),
        ('latin-1', 'gbk'),
        ('cp437', 'gbk'),
        ('cp437', 'utf-8'),
        ('cp1252', 'gbk'),
    ]:
        try:
            repaired = filename.encode(src_enc).decode(dst_enc)
            # 验证结果是否包含常见中文字符
            if any('\u4e00' <= c <= '\u9fff' for c in repaired):
                logger.info(f"filename encoding repaired: {src_enc}→{dst_enc}, "
                            f"'{filename}' → '{repaired}'")
                return repaired
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            continue
    # 无法修复，返回原始文件名
    logger.warning(f"filename encoding repair failed for: {filename}")
    return filename


def _validate_upload_extension(filename: str) -> str:
    """校验文件扩展名，返回小写扩展名。"""
    file_ext = Path(filename).suffix.lower()
    # 诊断日志：打印文件名、解析出的扩展名、是否在白名单中
    logger.info(f"[DIAG] _validate_upload_extension: filename='{filename}', "
                f"file_ext='{file_ext}', in_whitelist={file_ext in _UPLOAD_ALLOWED_EXTENSIONS}, "
                f"whitelist_size={len(_UPLOAD_ALLOWED_EXTENSIONS)}, "
                f"whitelist_has_zip={'.zip' in _UPLOAD_ALLOWED_EXTENSIONS}")
    if file_ext not in _UPLOAD_ALLOWED_EXTENSIONS:
        raise UploadError(
            HTTPStatus.BAD_REQUEST,
            f"File type not allowed (ext='{file_ext}'). Allowed types: {', '.join(sorted(_UPLOAD_ALLOWED_EXTENSIONS))}",
        )
    return file_ext


def _is_archive_file(filename: str) -> bool:
    """判断文件是否为压缩包格式（zip/tar/gz/tgz）。

    .gz 可能是 .tar.gz（tar 压缩包）或普通 gzip 单文件，
    统一视为压缩包，由 _extract_archive 内部判断解压方式。
    """
    file_ext = Path(filename).suffix.lower()
    result = file_ext in ARCHIVE_EXTENSIONS
    logger.info(f"[DIAG] _is_archive_file: filename='{filename}', file_ext='{file_ext}', "
                f"is_archive={result}, ARCHIVE_EXTENSIONS={sorted(ARCHIVE_EXTENSIONS)}")
    return result


def _repair_archive_filename(name: str) -> str:
    """修复 zip 内非 UTF-8 编码的文件名（Windows 压缩的 GBK 中文名）。

    Python zipfile 对未设置 UTF-8 flag（0x800）的条目按 CP437 解码文件名，
    GBK 中文会变成乱码（如 药品清单.jpg → ╥⌐╞╖╟σ╡Ñ.jpg，日志中表现为 ????）。
    尝试 CP437 字节还原后按 GBK / UTF-8 重新解码，成功且含中文字符则返回修复名，
    否则原样返回（ASCII 名或已正确解码的名不受影响）。
    """
    if not name or name.isascii():
        return name
    try:
        raw = name.encode("cp437")
    except UnicodeEncodeError:
        return name
    for enc in ("gbk", "utf-8"):
        try:
            fixed = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if any('\u4e00' <= c <= '\u9fff' for c in fixed):
            return fixed
    return name


def _safe_extract_zip(archive_path: str, dest_dir: str, stats: dict = None):
    """安全解压 ZIP：校验文件数、总大小（跨层累计）、防路径穿越。

    嵌套压缩包成员同样提取（不再跳过），由 _recursive_extract 递归解压。
    解压前修复非 UTF-8（GBK）编码的中文文件名，避免乱码贯穿解析/入库/预览全流程。
    stats: 跨层累计统计 {"file_count": int, "total_size": int}，None 时本层独立校验。
    """
    stats = stats or {"file_count": 0, "total_size": 0}
    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.infolist()
        if stats["file_count"] + len(members) > MAX_ARCHIVE_FILE_COUNT:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                f"压缩包文件数超限（>{MAX_ARCHIVE_FILE_COUNT}）",
            )
        total_size = sum(m.file_size for m in members)
        if stats["total_size"] + total_size > MAX_ARCHIVE_TOTAL_SIZE:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                "压缩包解压后总大小超限（>2GB）",
            )
        stats["file_count"] += len(members)
        stats["total_size"] += total_size
        for member in members:
            # 修复非 UTF-8 文件名（Windows GBK zip；UTF-8 flag 已设置的条目不受影响）
            if not (member.flag_bits & 0x800):
                fixed = _repair_archive_filename(member.filename)
                if fixed != member.filename:
                    logger.info(f"zip member filename repaired: {member.filename} → {fixed}")
                    member.filename = fixed
            # 防路径穿越：跳过绝对路径和 .. 逃逸
            member_path = os.path.normpath(member.filename)
            if member_path.startswith("..") or os.path.isabs(member_path):
                logger.warning(f"跳过可疑路径的压缩包成员: {member.filename}")
                continue
            zf.extract(member, dest_dir)


def _safe_extract_tar(archive_path: str, dest_dir: str, stats: dict = None):
    """安全解压 TAR/TAR.GZ：校验文件数、总大小（跨层累计）、防路径穿越。

    嵌套压缩包成员同样提取（不再跳过），由 _recursive_extract 递归解压。
    stats: 跨层累计统计 {"file_count": int, "total_size": int}，None 时本层独立校验。
    """
    stats = stats or {"file_count": 0, "total_size": 0}
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        if stats["file_count"] + len(members) > MAX_ARCHIVE_FILE_COUNT:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                f"压缩包文件数超限（>{MAX_ARCHIVE_FILE_COUNT}）",
            )
        total_size = sum(m.size for m in members if m.isfile())
        if stats["total_size"] + total_size > MAX_ARCHIVE_TOTAL_SIZE:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                "压缩包解压后总大小超限（>2GB）",
            )
        stats["file_count"] += len(members)
        stats["total_size"] += total_size
        for member in members:
            # 防路径穿越
            member_path = os.path.normpath(member.name)
            if member_path.startswith("..") or os.path.isabs(member_path):
                logger.warning(f"跳过可疑路径的压缩包成员: {member.name}")
                continue
            try:
                tf.extract(member, dest_dir)
            except Exception as e:
                logger.warning(f"解压成员 {member.name} 失败: {e}")


def _recursive_extract(archive_path: str, dest_dir: str, depth: int = 0, stats: dict = None):
    """递归解压压缩包：支持嵌套压缩包与目录结构，安全限制跨层累计生效。

    - 解压后扫描新出现的压缩包文件，逐个递归解压到其所在目录（保持目录结构），
      递归完成后删除嵌套压缩包文件，避免其被当作普通文件收集
    - stats["seen"] 记录已处理过的压缩包绝对路径：外层压缩包自身常驻解压目录，
      内层扫描会再次发现它（同一路径的副本），命中 seen 直接删除跳过，防互相发现死循环
    - 深度上限 MAX_ARCHIVE_DEPTH 兜底（如不同路径的深层嵌套）
    - stats: 跨层累计 {"file_count", "total_size", "seen"}，各层共享同一统计
    """
    stats = stats or {"file_count": 0, "total_size": 0, "seen": set()}
    if depth > MAX_ARCHIVE_DEPTH:
        raise UploadError(
            HTTPStatus.BAD_REQUEST,
            f"压缩包嵌套层级过深（>{MAX_ARCHIVE_DEPTH} 层），已停止解压",
        )
    stats["seen"].add(os.path.abspath(archive_path))
    archive_ext = Path(archive_path).suffix.lower()
    if archive_ext == ".zip":
        _safe_extract_zip(archive_path, dest_dir, stats)
    elif archive_ext in (".tar", ".tgz"):
        _safe_extract_tar(archive_path, dest_dir, stats)
    elif archive_ext == ".gz":
        # .gz 可能是 .tar.gz 或普通 gzip 单文件
        try:
            _safe_extract_tar(archive_path, dest_dir, stats)
        except tarfile.ReadError:
            logger.info(f"not a tar.gz, trying plain gzip decompress: {archive_path}")
            import gzip
            inner_name = Path(archive_path).stem  # 去掉 .gz 后缀
            inner_path = os.path.join(dest_dir, inner_name)
            with gzip.open(archive_path, "rb") as gz_f:
                with open(inner_path, "wb") as out_f:
                    out_f.write(gz_f.read())
            stats["file_count"] += 1
            stats["total_size"] += os.path.getsize(inner_path)
            if stats["total_size"] > MAX_ARCHIVE_TOTAL_SIZE:
                raise UploadError(HTTPStatus.BAD_REQUEST, "压缩包解压后总大小超限（>2GB）")
    else:
        raise UploadError(HTTPStatus.BAD_REQUEST, f"不支持的压缩包格式: {archive_ext}")

    # 扫描解压目录中的压缩包文件，逐个递归解压（保持目录结构）；
    # 已处理过的（含当前压缩包自身及其同路径副本）由 seen 机制删除跳过
    nested_archives = []
    for root, dirs, files in os.walk(dest_dir):
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            if _is_archive_file(fname):
                nested_archives.append(fpath)
    for nested_path in nested_archives:
        if os.path.abspath(nested_path) in stats["seen"]:
            # 已处理过的压缩包（自身副本/外层包被内层扫描再次发现），删除避免误收集
            if os.path.exists(nested_path):
                os.remove(nested_path)
            continue
        _recursive_extract(nested_path, os.path.dirname(nested_path), depth + 1, stats)
        # 解压完成后删除嵌套压缩包，避免其被当作普通文件收集
        if os.path.exists(nested_path):
            os.remove(nested_path)


def _plan_archive_parse(extracted_files: List[str]) -> tuple:
    """压缩包内文件解析规划：内容去重（跨嵌套层/跨目录）+ 目标文件名预分配。

    背景：嵌套压缩包解压后，外层与内层可能出现同内容文件（同一批文件被重复打包），
    逐一解析会造成预览/入库重复；不同目录的同名文件（内容不同）直接拷贝同名会互相覆盖。

    本函数在解析前（单线程）完成两类处理，消除并行解析阶段的重名竞态：
      1. 内容去重：按文件内容 md5，同内容只保留第一个，其余记入 skipped
      2. 目标文件名预分配：同名（内容不同）文件追加序号（a.pdf → a_1.pdf），
         每个源文件对应唯一目标文件名，_parse_one 拷贝时不再做检查-改名

    Returns:
        (parse_plans, skipped_files)
        parse_plans: List[(源路径, 目标文件名)] —— 每个计划对应一次解析
        skipped_files: 跳过的文件记录（扩展名不合规 / 内容重复）
    """
    import hashlib

    parse_plans = []
    skipped_files = []
    seen_hashes = set()   # 已纳入解析的内容 md5
    used_names = set()    # 已分配的目标文件名（小写不敏感，兼容 Windows 文件系统）
    for fpath in extracted_files:
        fname = os.path.basename(fpath)
        try:
            _validate_upload_extension(fname)
        except UploadError as e:
            skipped_files.append({
                "file": fname,
                "info": None,
                "error_info": f"压缩包内文件跳过: {e.error_info}",
            })
            continue
        # 内容去重：跨嵌套层/跨目录的同内容文件只保留第一个
        h = hashlib.md5()
        with open(fpath, "rb") as f:
            while True:
                block = f.read(1024 * 1024)
                if not block:
                    break
                h.update(block)
        file_hash = h.hexdigest()
        if file_hash in seen_hashes:
            skipped_files.append({
                "file": fname,
                "info": None,
                "error_info": "压缩包内重复文件已跳过（内容与已解析文件相同）",
            })
            continue
        seen_hashes.add(file_hash)
        # 目标文件名预分配：同名（内容不同）追加序号，保证每个源文件目标唯一
        dest_fn = fname
        if dest_fn.lower() in used_names:
            stem, suffix = os.path.splitext(fname)
            seq = 1
            while f"{stem}_{seq}{suffix}".lower() in used_names:
                seq += 1
            dest_fn = f"{stem}_{seq}{suffix}"
        used_names.add(dest_fn.lower())
        parse_plans.append((fpath, dest_fn))
    return parse_plans, skipped_files


async def _extract_archive(file: UploadFile, knowledge_name: str, ingest_mode: str = "auto",
                           progress_id: Optional[str] = None) -> tuple:
    """解压压缩包并对包内合规文件执行解析，返回每个解压文件的解析结果列表。

    Args:
        ingest_mode: "auto"=解析后直接入库（原行为）；"manual"=仅解析不入库，
            返回 (results, pending_parse_results)，由 upload_file 暂存供前端确认。

    Returns:
        (results, pending_parse_results)：results 为展示用结果列表（含压缩包头部信息）；
        pending_parse_results 为待入库的 parse_result 列表（manual 模式非空，auto 模式为空）。
    """
    archive_stem = Path(file.filename).stem
    temp_dir = os.path.join(upload_file_dir, "_temp_archive", archive_stem)
    os.makedirs(temp_dir, exist_ok=True)
    archive_path = os.path.join(temp_dir, file.filename)

    # 保存压缩包到临时目录
    content = await file.read()
    with open(archive_path, "wb") as f:
        f.write(content)
    file.file.close()

    results = []
    pending_parse_results = []
    try:
        # 安全校验 + 递归解压（支持嵌套压缩包与目录结构，安全限制跨层累计）
        _recursive_extract(archive_path, temp_dir, 0)

        # 遍历解压后的文件（排除压缩包本身；嵌套压缩包已被递归解压并删除）
        extracted_files = []
        for root, dirs, files in os.walk(temp_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                if os.path.abspath(fpath) == os.path.abspath(archive_path):
                    continue
                extracted_files.append(fpath)

        if not extracted_files:
            results.append({
                "file": file.filename,
                "info": None,
                "error_info": "压缩包内无可支持的文件",
            })
            return results, pending_parse_results

        # 解析规划：内容去重（跨嵌套层）+ 目标文件名预分配（防并行重名竞态）
        parse_plans, skipped_files = _plan_archive_parse(extracted_files)
        if progress_id and parse_plans:
            with _TASK_PROGRESS_LOCK:
                rec = _TASK_PROGRESS.get(progress_id)
                if rec:
                    rec["total_files"] = int(rec.get("total_files", 0)) + max(len(parse_plans) - 1, 0)
                    rec["updated_at"] = time.time()

        # 对每个规划文件执行解析（并行解析阶段 + 串行入库阶段）
        parse_tasks = []
        for fpath, dest_fn in parse_plans:
            # 解析阶段：并行执行（受 _parse_semaphore 限流）；目标文件名已在规划阶段
            # 预分配唯一，拷贝不再做检查-改名，天然无竞态
            async def _parse_one(fp=fpath, fn=dest_fn):
                async with _parse_semaphore:
                    _progress_step(
                        progress_id,
                        stage="解析切分",
                        current_file=fn,
                        message=f"正在解析压缩包内文件：{fn}",
                    )
                    # 拷贝到上传目录（与 _upload_file_from_path 步骤2一致）
                    dest_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, fn)))
                    upload_dir_abs = os.path.abspath(upload_file_dir)
                    if not dest_path.startswith(upload_dir_abs):
                        return {"filename": fn, "error_info": "解析失败: Invalid file path"}
                    dest_dir = os.path.dirname(dest_path)
                    if dest_dir and not os.path.exists(dest_dir):
                        os.makedirs(dest_dir, exist_ok=True)
                    if os.path.abspath(fp) != os.path.abspath(dest_path):
                        shutil.copy2(fp, dest_path)
                    file_size = os.path.getsize(dest_path)
                    parse_result = await _parse_file_from_disk(
                        dest_path, file_size, knowledge_name, fn, progress_id=progress_id
                    )
                    if ingest_mode == "manual":
                        _progress_file_done(
                            progress_id,
                            filename=fn,
                            success=parse_result.get("error_info") is None,
                            message=parse_result.get("error_info") or f"解析完成：{fn}",
                        )
                    return parse_result

            parse_tasks.append(_parse_one())

        # 并行解析所有合规文件
        parse_results = await asyncio.gather(*parse_tasks) if parse_tasks else []

        # 串行入库（_ingest_lock 保护，防止 pipeline 共享资源竞争）或仅暂存（manual 模式）
        sub_succeeded = 0
        ingest_results = []
        for pr in parse_results:
            if ingest_mode == "manual":
                # 仅解析：结果暂存，由前端确认后统一入库
                pending_parse_results.append(pr)
                if pr.get("error_info"):
                    ingest_results.append({"file": pr.get("filename"), "info": None,
                                           "error_info": pr.get("error_info")})
                elif pr.get("skipped"):
                    ingest_results.append({"file": pr.get("filename"),
                                           "info": pr.get("info"), "error_info": None})
                else:
                    ingest_results.append({"file": pr.get("filename"),
                                           "info": "解析完成，待确认入库", "error_info": None})
                    sub_succeeded += 1
            else:
                ir = await _ingest_file(pr, knowledge_name, progress_id=progress_id)
                ingest_results.append(ir)
                if ir.get("info") and not ir.get("error_info"):
                    sub_succeeded += 1

        results.extend(skipped_files)
        results.extend(ingest_results)

        results.insert(0, {
            "file": file.filename,
            "info": f"archive extracted: {sub_succeeded}/{len(extracted_files)} succeeded",
            "error_info": None,
            "archive_details": True,
        })
    except UploadError as e:
        results.append({"file": file.filename, "info": None, "error_info": e.error_info})
    except Exception as e:
        logger.exception(f"解压压缩包 {file.filename} 失败: {e}")
        results.append({"file": file.filename, "info": None, "error_info": f"解压失败: {e}"})
    finally:
        # 清理临时解压目录
        shutil.rmtree(temp_dir, ignore_errors=True)

    return results, pending_parse_results


# ── 分阶段并行：解析阶段（可并行）与入库阶段（需串行） ──


async def _parse_file_from_disk(file_path: str, file_size: int, knowledge_name: str,
                                 original_name: str = None,
                                 force_reprocess: bool = False,
                                 progress_id: Optional[str] = None,
                                 preprocessed_md: str = None) -> dict:
    """解析阶段：从磁盘文件执行多模态预处理、加载切分、准备文本元数据、检查重复。

    纯解析操作，无共享资源竞争，可并行调用（受 _parse_semaphore 限流）。
    返回 dict：
        - 成功: {filename, file_obj, texts, meta_data, docs, skipped, error_info=None}
        - 跳过(已入库): {filename, ..., skipped=True, error_info=None}
        - 失败: {filename, error_info="解析失败: ..."}

    Args:
        force_reprocess: True 时跳过 check_document_exist 检查，强制重新处理。
            用于用户在前端确认对重复文件重新执行构建流程的场景。
    """
    filename = original_name or os.path.basename(file_path)
    result = {
        "filename": filename,
        "error_info": None,
        "skipped": False,
        "force_reprocess": force_reprocess,
    }
    try:
        _progress_step(
            progress_id,
            stage="多模态预处理",
            current_file=filename,
            message=f"正在预处理文件：{filename}",
        )
        # 3. 多模态预处理（视频直接生成 docs；图片/文档更新 file_path）
        original_path = file_path
        if preprocessed_md:
            logger.info(f"[_parse_file_from_disk] use preprocessed markdown: "
                        f"original={file_path}, md={preprocessed_md}")
            file_path, docs = preprocessed_md, None
        else:
            file_path, docs = await _process_multimodal_upload(file_path, file_size)
        file_obj = Path(file_path)
        # 判断是否为多模态转换生成的 md（pdf/pptx/docx/图片/音频 → {stem}.md）：
        # 是则切分参数使用「通用文档」组（与界面默认分组对齐），直接上传的 .md 仍用 Markdown 组
        converted_md = (
            Path(file_path).suffix.lower() == ".md"
            and Path(original_path).suffix.lower() != ".md"
        )

        # 4. 加载并切分文档（视频分支跳过，docs 已就绪）
        #    _load_and_split_documents 是同步阻塞操作，用 to_thread 避免阻塞事件循环
        if docs is None:
            _progress_step(
                progress_id,
                stage="解析切分",
                current_file=filename,
                message=f"正在加载并切分文档：{filename}",
            )
            docs = await asyncio.to_thread(_load_and_split_documents, file_obj, converted_md)

        # 5. 验证埋点
        _log_split_chunks(docs)

        # 6. 准备文本与元数据
        _progress_step(
            progress_id,
            stage="准备入库数据",
            current_file=filename,
            message=f"正在整理文本片段：{filename}",
        )
        texts, meta_data = _prepare_texts_and_metadata(docs)
        if not texts:
            result["error_info"] = "解析失败: 文件未产生有效文本片段，请检查文件内容"
            return result

        # 7. 检查文件是否已入库（force_reprocess=True 时跳过检查，强制重处理）
        if not force_reprocess:
            knowledge_db = get_knowledge_db(knowledge_name)
            db_exists = knowledge_db.check_document_exist(os.path.basename(file_path))
            logger.info(f"[_parse_file_from_disk] check_document_exist: "
                        f"file={os.path.basename(file_path)}, "
                        f"db_exists={db_exists}, "
                        f"force_reprocess={force_reprocess}")
            if db_exists:
                logger.warning(f"[_parse_file_from_disk] file {os.path.basename(file_path)} "
                               f"exists in knowledge db, skip ingest")
                result["skipped"] = True
                result["info"] = "文件已在知识库中存在，已跳过处理（如需重新处理，请在上传时勾选确认）"
                return result
            logger.info(f"[_parse_file_from_disk] file {os.path.basename(file_path)} "
                        f"not in knowledge db, proceed to ingest")
        else:
            logger.info(f"[_parse_file_from_disk] force_reprocess=True, "
                        f"skip check_document_exist for {os.path.basename(file_path)}")

        result["file_obj"] = file_obj
        result["texts"] = texts
        result["meta_data"] = meta_data
        result["docs"] = docs
        return result
    except UploadError as e:
        result["error_info"] = f"解析失败: {e.error_info}"
        return result
    except Exception as e:
        logger.exception(f"parse stage failed for {filename}: {e}")
        result["error_info"] = f"解析失败: {e}"
        return result


# 嵌入模型输入长度兜底上限（字符数）：
# 当前嵌入模型 bge-large-zh-v1.5 最大上下文 512 tokens，中文最坏约 1 token/字符，
# 取 450 字符留有裕量。正常切分片段（chunk_size + 标题，一般 <450 字符）不受影响。
# 超长片段（用户配置 chunk_size 较大 / 历史数据 / 超大表格代码块残留）先按行分片
# 信息零丢失地适配嵌入模型上限，避免嵌入请求被服务端 400 拒绝导致整个文件入库失败
# （tei get response failed）。
_EMBED_MAX_TEXT_CHARS = 450


def _split_long_text(text: str, max_chars: int) -> List[str]:
    """按行边界把超长文本切成 ≤max_chars 的片段（行保持完整）；单行超长时按字符硬切。

    与 splitter 的按行切分保持一致：表格行/代码行不拆散，仅文本超长时按行分组，
    拼接各段可还原原文本（信息零丢失）。
    """
    parts = []
    buf = []
    buf_len = 0
    for line in text.split("\n"):
        line_len = len(line) + 1  # +1 计入行间换行符
        if len(line) > max_chars:
            # 单行超长（无行边界可用）：先清空缓冲，再按字符硬切（唯一的信息丢失点）
            if buf:
                parts.append("\n".join(buf))
                buf = []
                buf_len = 0
            for i in range(0, len(line), max_chars):
                parts.append(line[i:i + max_chars])
            continue
        if buf and buf_len + line_len > max_chars:
            parts.append("\n".join(buf))
            buf = []
            buf_len = 0
        buf.append(line)
        buf_len += line_len
    if buf:
        parts.append("\n".join(buf))
    return parts


def _guard_embed_texts(texts: List[str], meta_data: List[dict]) -> tuple:
    """嵌入前处理超长文本：按行分片（信息零丢失），极端单行才截断。

    返回 (new_texts, new_meta)，两者长度一致（meta_data 随分片同步扩展，
    并加 part_index 标记分片序号便于追溯）。不修改入参。
    """
    new_texts = []
    new_meta = []
    for t, m in zip(texts, meta_data):
        if len(t) <= _EMBED_MAX_TEXT_CHARS:
            new_texts.append(t)
            new_meta.append(m)
            continue
        parts = _split_long_text(t, _EMBED_MAX_TEXT_CHARS)
        logger.warning(f"[嵌入长度保护] 文本长度 {len(t)} 超过上限 {_EMBED_MAX_TEXT_CHARS}，"
                       f"已按行分片为 {len(parts)} 段（信息零丢失，避免嵌入模型 400 拒绝）")
        for idx, part in enumerate(parts):
            new_texts.append(part)
            nm = dict(m)
            nm["part_index"] = idx
            new_meta.append(nm)
    return new_texts, new_meta


async def _ingest_file(parse_result: dict, knowledge_name: str,
                       progress_id: Optional[str] = None) -> dict:
    """入库阶段：存储向量 + 构建知识图谱。

    存在共享资源竞争（pipeline.docs/self.graph），用 _ingest_lock 保护串行执行。
    add_file 和 build_graph 是同步阻塞操作，用 asyncio.to_thread 包装避免阻塞事件循环。
    返回 {filename, info, error_info}。
    """
    filename = parse_result["filename"]
    # 跳过入库的情况（文件已存在）
    if parse_result.get("skipped"):
        _progress_file_done(
            progress_id,
            filename=filename,
            success=True,
            message=parse_result.get("info") or f"文件已跳过：{filename}",
        )
        return {"file": filename, "info": parse_result.get("info"), "error_info": None}

    if parse_result.get("error_info"):
        _progress_file_done(
            progress_id,
            filename=filename,
            success=False,
            message=parse_result["error_info"],
        )
        return {"file": filename, "info": None, "error_info": parse_result["error_info"]}

    async with _ingest_lock:
        _progress_step(
            progress_id,
            stage="抽取实体关系",
            current_file=filename,
            message=f"正在抽取实体关系：{filename}",
        )
        file_obj = parse_result["file_obj"]
        texts = parse_result["texts"]
        meta_data = parse_result["meta_data"]
        docs = parse_result["docs"]
        # 嵌入长度兜底：超长片段按行分片（信息零丢失），meta_data 同步扩展；
        # 正常片段不受影响，避免嵌入请求 400 整体失败。
        # 注意：必须在此处（_do_ingest 定义之前）处理并赋值——若在闭包内
        # 执行 "texts, meta_data = ..." 赋值，Python 会将其判为闭包局部变量，
        # 赋值前读取即抛 UnboundLocalError（cannot access local variable 'texts'）。
        # texts, meta_data = _guard_embed_texts(texts, meta_data)

        def _do_ingest():
            """同步入库操作（在线程池中执行，不阻塞事件循环）。"""
            emb = get_embedding()
            knowledge_db = get_knowledge_db(knowledge_name)
            doc_exists = knowledge_db.check_document_exist(file_obj.name)
            if doc_exists:
                if parse_result.get("force_reprocess"):
                    logger.warning(
                        f"force_reprocess=True, delete existing document before re-ingest: "
                        f"knowledge={knowledge_name}, document={file_obj.name}"
                    )
                    knowledge_db.delete_file(file_obj.name)
                else:
                    logger.warning(
                        f"document already exists before ingest, skip duplicate add_file: "
                        f"knowledge={knowledge_name}, document={file_obj.name}"
                    )
                    return {
                        "embedding_seconds": 0.0,
                        "skipped": True,
                        "info": "文件已在知识库中存在，已跳过处理（如需重新处理，请在上传时勾选确认）",
                    }
            embedding_seconds = 0.0
            # 组合方案：get_embedding 已放大 response_limit_size 至 10MB 上限；
            # 入库路径再显式控制 embedding 批次为 8（embed_documents 默认 32 文本/批）。
            # 高维模型单批响应 ≈ 批数×维度×20.6B：32 批在 8192 维时约 5.2MB 仍安全，
            # 但 16K 维起会超 10MB；8 文本/批可容纳至 ~6.3 万维，覆盖未来高维模型。
            # add_file 保持单次调用（embed 函数内部自行分批），避免重复 add_doc_info
            # 触发 document_table UNIQUE constraint failed。
            def embed_fn(texts, bs=8):
                nonlocal embedding_seconds
                start = time.time()
                try:
                    return emb.embed_documents(texts, batch_size=bs)
                finally:
                    embedding_seconds += time.time() - start

            _progress_step(
                progress_id,
                stage="构建向量索引",
                current_file=filename,
                message=f"正在写入向量索引：{filename}",
            )
            knowledge_db.add_file(file_obj, texts, {"dense": embed_fn}, meta_data)
            pipeline = get_pipeline(knowledge_name)
            pipeline.docs = docs

            for index, corp in enumerate(corps):
                doc = Document(page_content=corps['text'], meta_data={"file_name": "xxx.json", "corp_id": index})

                docs.append(doc)

            pipeline.docs = docs

            # 注入自定义图谱抽取 Prompt（若用户配置了）
            prompts_cfg = _config_manager.load_prompts()
            extraction_prompts = prompts_cfg.get("extraction", {})
            if extraction_prompts.get("entity_relation") or extraction_prompts.get("event_entity") or extraction_prompts.get("event_relation"):
                import mx_rag.graphrag.prompts.extract_graph as extract_graph_module
                original_instructions = extract_graph_module.TRIPLE_INSTRUCTIONS_CN
                applied_prompts = {
                    "entity_relation": extraction_prompts.get("entity_relation", original_instructions["entity_relation"]),
                    "event_entity": extraction_prompts.get("event_entity", original_instructions["event_entity"]),
                    "event_relation": extraction_prompts.get("event_relation", original_instructions["event_relation"]),
                }
                logger.info("Applied custom extraction prompts for build_graph")
                # 打印最终生效的 Prompt 内容，便于在测试时确认配置已真正生效
                for _p_key, _p_text in applied_prompts.items():
                    logger.info(f"[PROMPT 生效] {_p_key} 内容如下:\n{_p_text}")
            else:
                # 未配置自定义抽取 Prompt：显式使用 SDK 默认模板，
                # 避免 applied_prompts 未定义导致 build_graph 参数引用报错（NameError）
                import mx_rag.graphrag.prompts.extract_graph as extract_graph_module
                applied_prompts = {
                    "entity_relation": extract_graph_module.TRIPLE_INSTRUCTIONS_CN["entity_relation"],
                    "event_entity": extract_graph_module.TRIPLE_INSTRUCTIONS_CN["event_entity"],
                    "event_relation": extract_graph_module.TRIPLE_INSTRUCTIONS_CN["event_relation"],
                }
                logger.info("[PROMPT 生效] 未配置自定义抽取 Prompt，使用默认模板")

            _progress_step(
                progress_id,
                stage="构建知识图谱",
                current_file=filename,
                message=f"正在构建知识图谱：{filename}",
            )
            pipeline.build_graph(lang=Lang.CH, batch_size=8, max_workers=5, triple_instructions=applied_prompts)
            return {"embedding_seconds": embedding_seconds}

        try:
            metrics = await asyncio.to_thread(_do_ingest)
            if metrics and metrics.get("skipped"):
                info = metrics.get("info") or f"文件已跳过：{filename}"
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=True,
                    message=info,
                )
                return {
                    "file": filename,
                    "info": info,
                    "error_info": None,
                    "skipped": True,
                    "metrics": metrics,
                }
            logger.info(f"ingest file {filename} to knowledge successfully")
            _progress_file_done(
                progress_id,
                filename=filename,
                success=True,
                message=f"入库完成：{filename}",
            )
            return {
                "file": filename,
                "info": f"upload file:{filename} successfully",
                "error_info": None,
                "metrics": metrics or {},
            }
        except Exception as e:
            logger.exception(f"ingest stage failed for {filename}: {e}")
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=f"入库失败: {e}",
            )
            return {"file": filename, "info": None, "error_info": f"入库失败: {e}"}


async def _upload_file_from_path(src_path: str, knowledge_name: str, original_name: str = None):
    """处理已在磁盘上的文件（兼容接口），返回 (filename, result_info, error_info)。

    内部调用分阶段函数：解析阶段 → 入库阶段。
    """
    filename = original_name or os.path.basename(src_path)
    logger.info(f"processing extracted file: {filename}, knowledge_name: {knowledge_name}")
    try:
        # 1. 校验扩展名
        _validate_upload_extension(filename)

        # 2. 拷贝到上传目录
        dest_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, filename)))
        upload_dir_abs = os.path.abspath(upload_file_dir)
        if not dest_path.startswith(upload_dir_abs):
            raise UploadError(HTTPStatus.BAD_REQUEST, "Invalid file path")
        dest_dir = os.path.dirname(dest_path)
        if dest_dir and not os.path.exists(dest_dir):
            os.makedirs(dest_dir, exist_ok=True)
        if os.path.abspath(src_path) != os.path.abspath(dest_path):
            shutil.copy2(src_path, dest_path)
        file_size = os.path.getsize(dest_path)

        # 解析阶段 + 入库阶段
        parse_result = await _parse_file_from_disk(dest_path, file_size, knowledge_name, filename)
        ingest_result = await _ingest_file(parse_result, knowledge_name)
        return ingest_result.get("file", filename), ingest_result.get("info"), ingest_result.get("error_info")
    except UploadError as e:
        return filename, None, e.error_info
    except Exception as e:
        logger.exception(f"unexpected error when processing file {filename}: {e}")
        return filename, None, f"unexpected error: {e}"


async def _save_upload_file_to_disk(file: UploadFile, file_ext: str):
    """将上传文件保存到磁盘，返回 (file_path, file_size)。
    视频走流式写入，非视频走内存校验后写盘。
    支持文件夹上传：file.filename 可能含相对路径（如 subdir/file.txt），自动创建子目录。
    """
    # 规范化路径，防止路径穿越（.. 逃逸 upload_file_dir）
    file_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, file.filename)))
    upload_dir_abs = os.path.abspath(upload_file_dir)
    if not file_path.startswith(upload_dir_abs):
        raise UploadError(HTTPStatus.BAD_REQUEST, "Invalid file path")
    file_dir = os.path.dirname(file_path)
    if file_dir and not os.path.exists(file_dir):
        os.makedirs(file_dir, exist_ok=True)
    elif not os.path.exists(upload_file_dir):
        os.makedirs(upload_file_dir)
    if file_ext in VIDEO_EXTENSIONS:
        # 视频文件：流式分块写入，上限 2GB
        try:
            file_size = await _save_upload_file_stream(file, file_path)
        except ValueError as e:
            raise UploadError(HTTPStatus.BAD_REQUEST, str(e))
    else:
        # 非视频文件：先读入内存→校验大小→写盘，避免超限文件写盘残留
        contents = file.file.read()
        file_size = len(contents)
        if file_size > _UPLOAD_MAX_FILE_SIZE:
            raise UploadError(HTTPStatus.BAD_REQUEST, "File size exceeds limit (max 50MB)")
        with open(file_path, "wb") as f:
            f.write(contents)
    return file_path, file_size


async def _process_multimodal_upload(file_path: str, file_size: int):
    """多模态预处理：视频直接返回 Document 列表；图片/文档返回更新后的 file_path。

    返回 (file_path, docs)，docs 非 None 表示已直接生成（视频分支），跳过后续 Loader。
    """
    if not _check_multimodal_needed(file_path):
        return file_path, None

    if _is_video_file(file_path):
        # 并发控制：信号量已占满时直接拒绝
        if _video_upload_semaphore.locked():
            raise UploadError(
                HTTPStatus.TOO_MANY_REQUESTS,
                f"Video upload concurrency limit reached (max {VIDEO_UPLOAD_CONCURRENCY}), please retry later",
            )
        try:
            async with _video_upload_semaphore:
                docs = await _process_video_to_documents(file_path, file_size)
        except VideoServiceTimeoutError:
            raise UploadError(HTTPStatus.GATEWAY_TIMEOUT, "Video processing service timeout, please retry later")
        if docs is None:
            raise UploadError(HTTPStatus.BAD_GATEWAY, "Video processing service failed, please retry later")
        if not docs:
            raise UploadError(HTTPStatus.BAD_REQUEST, "Video processing produced no valid content")
        logger.info(f"video-to-documents completed, {len(docs)} segments from: {file_path}")
        return file_path, docs

    if _is_audio_file(file_path):
        # 音频分支：ASR 语音转写 → 返回 .md 转写稿路径（docs=None），
        # 后续由 _parse_file_from_disk 走常规 Loader/Splitter 切分 → 预览 → 入库 → 图谱
        transcript_path = await _process_audio_to_documents(file_path, file_size)
        return transcript_path, None

    if _is_image_file(file_path):
        # 图片分支：根据 image_parser 配置分流（默认 mineru，可回滚为 vlm）
        # 注：image_parser 为内部配置，前端不暴露，仅后端控制独立图片文件的解析引擎选择
        mm_cfg = _config_manager.get_multimodal_config()
        image_parser = mm_cfg.get("image_parser", "vlm")
        md_path = None
        if image_parser == "mineru":
            # 新链路：MinerU 解析（复用 8382 服务）
            md_path = await _process_image_via_mineru(file_path)
            if md_path:
                logger.info(f"image-to-markdown (MinerU) completed, using: {md_path}")
                return md_path, None
            # MinerU 失败 → 降级到 VLM 兜底
            logger.warning("MinerU image parsing failed, fallback to VLM")
            md_path = await _process_image_to_md(file_path)
            if md_path:
                logger.info(f"image-to-markdown (VLM fallback) completed, using: {md_path}")
                return md_path, None
        else:
            # 原链路：VLM 多轮推理（保持现有行为）
            md_path = await _process_image_to_md(file_path)
            if md_path:
                logger.info(f"image-to-markdown completed, using: {md_path}")
                return md_path, None
        # 终极兜底：ImageLoader base64 入库
        logger.warning("image-to-markdown failed, fallback to ImageLoader (base64)")
        return file_path, None

    # 文档分支：Mineru 解析 + VLM caption
    #    multimodal_prepare.extract 是同步阻塞操作，用 to_thread 避免阻塞事件循环
    try:
        multimodal_config = _get_multimodal_config()
        # 使用 per-file 子目录避免 output_folder 累积文件触发 SecDirCheck 限制（max 512 files）
        # 同时避免并发解析互相污染结果
        import uuid as _uuid
        from copy import deepcopy as _deepcopy
        per_file_output = os.path.join(
            multimodal_config.output_folder, f"parse_{_uuid.uuid4().hex[:8]}"
        )
        os.makedirs(per_file_output, exist_ok=True)
        try:
            file_config = _deepcopy(multimodal_config)
            file_config.output_folder = per_file_output

            multimodal_prepare = MultimodalPrepare(file_config)
            await asyncio.to_thread(multimodal_prepare.extract, [file_path])
            output_folder = per_file_output
            md_files = [str(p) for p in Path(output_folder).rglob("*.md")]
            if md_files:
                # 按 basename 精确匹配本次上传文件对应的 .md，避免取到 output_folder 中
                # 上一次解析遗留的历史 .md 文件（output_folder 为共享目录，不会自动清理）
                expected_md_name = Path(file_path).stem + ".md"
                matched = [m for m in md_files if Path(m).name == expected_md_name]
                if matched:
                    selected_md = matched[0]
                    logger.info(f"multimodal parsing completed, using markdown: {selected_md} "
                                f"(matched by filename, total candidates: {len(md_files)})")
                else:
                    # 兜底：MinerU 偶发将 md 命名为 full_dump/model_output 等通用名时，
                    # 取 output_folder 下最新修改的 .md（按 mtime 排序）
                    md_files_by_mtime = sorted(md_files, key=lambda p: os.path.getmtime(p), reverse=True)
                    selected_md = md_files_by_mtime[0]
                    logger.warning(
                        f"multimodal parsing completed but no md matched '{expected_md_name}', "
                        f"using latest by mtime: {selected_md}, all candidates: {md_files}"
                    )
                # 复制解析结果到持久化目录，避免临时目录清理后丢失
                target_md = os.path.splitext(file_path)[0] + ".md"
                shutil.copy2(selected_md, target_md)
                logger.info(f"multimodal markdown copied to: {target_md}")
                return target_md, None
            logger.warning("multimodal parsing produced no markdown, fallback to normal parsing")
        finally:
            # 清理 per-file 临时目录，防止长期累积触发 SecDirCheck 限制
            shutil.rmtree(per_file_output, ignore_errors=True)
    except Exception as e:
        logger.error(f"multimodal parsing failed, fallback to normal parsing: {e}")
    return file_path, None


def _is_mineru_batch_candidate(file_path: str) -> bool:
    """判断文件是否适合合并进入 MinerU batch。"""
    return (
        _check_multimodal_needed(file_path)
        and Path(file_path).suffix.lower() in MINERU_BATCH_EXTENSIONS
    )


def _caption_and_merge_mineru_task_output(config, task_output: str, source_md: str) -> str:
    """对单个 MinerU task 输出目录执行图片 caption 合并，返回可用于切分的 md。"""
    if not task_output or not os.path.isdir(task_output):
        return source_md

    from mx_rag.graphrag.multimodal.captioner import ImageCaptioner
    from mx_rag.graphrag.multimodal.verifier import CaptionVerifier

    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.PNG"]:
        images.extend([str(item) for item in Path(task_output).rglob(ext)])
    if not images:
        return source_md

    logger.info(f"pipeline captioning {len(images)} image(s) for MinerU output: {task_output}")
    captioner = ImageCaptioner(config)
    vlm_result_dir = os.path.join(task_output, "vlm_result")
    captioner.set_vlm_result_dir(vlm_result_dir)
    try:
        captions = asyncio.run(captioner.caption(images))
        if config.emb_model_path or config.emb_server_url:
            captions = CaptionVerifier(config).verify(captions)
        _merge_caption_for_task_output(task_output, captions, config.merge_type)
        if source_md and os.path.exists(source_md):
            logger.info(f"pipeline caption merge completed: {source_md}")
            return source_md
    except Exception as e:
        logger.error(f"pipeline caption merge failed for {task_output}, using raw md: {e}")
    return source_md


def _merge_caption_for_task_output(path: str, captions: List[dict], merge_type: str = "replace"):
    """复用原 MultimodalPrepare 的图片替换规则，但只作用于单个 task 目录。"""
    max_replace_caption_chars = 800
    md_files = list(Path(path).rglob("*.md"))
    for md_path in md_files:
        try:
            with open(md_path, "r", encoding="utf-8") as r_file:
                content = r_file.read()
        except Exception as e:
            logger.warning(f"Failed to read markdown file {md_path}: {e}")
            continue
        if merge_type == "replace":
            for c in captions:
                image_path = Path(c["id"])
                if len(image_path.parts) >= 4 and image_path.parts[-4] == md_path.parts[-3]:
                    ori_text = "images/" + image_path.parts[-1]
                    caption_text = str(c.get("text", ""))
                    if len(caption_text) > max_replace_caption_chars:
                        logger.info(
                            f"Caption truncated for {image_path}: "
                            f"{len(caption_text)} -> {max_replace_caption_chars} chars"
                        )
                        caption_text = caption_text[:max_replace_caption_chars] + "\n[图片描述过长，已截断]"
                    content = content.replace(ori_text, caption_text)
        elif merge_type == "append":
            for c in captions:
                image_path = Path(c["id"])
                if len(image_path.parts) >= 4 and image_path.parts[-4] == md_path.parts[-3]:
                    content += "\n# " + c["text"].replace("\n\n", "\n") + "\n\n"
        try:
            with open(md_path, "w", encoding="utf-8") as w_file:
                w_file.write(content)
        except Exception as e:
            logger.error(f"Failed to write merged markdown file {md_path}: {e}")


async def _process_mineru_batch_to_markdown(candidates: List[dict]) -> Dict[str, str]:
    """批量调用 MinerU，并返回 {原文件路径: 生成的 markdown 路径}。"""
    result = {}
    async for item in _process_mineru_batch_to_markdown_stream(candidates):
        if item.get("md_path"):
            result[item["file_path"]] = item["md_path"]
    return result


async def _process_mineru_batch_to_markdown_stream(candidates: List[dict]):
    """批量调用 MinerU，单文件完成后立即产出 markdown 路径。"""
    if not candidates:
        return

    import uuid as _uuid

    try:
        multimodal_config = _get_multimodal_config()
    except Exception as e:
        logger.error(f"batch MinerU config unavailable, fallback to normal parsing: {e}")
        for candidate in candidates:
            yield {
                "candidate": candidate,
                "file_path": candidate["file_path"],
                "md_path": "",
                "server": "",
                "error": str(e),
            }
        return

    batch_output = os.path.join(
        multimodal_config.output_folder, f"batch_parse_{_uuid.uuid4().hex[:8]}"
    )
    os.makedirs(batch_output, exist_ok=True)
    file_paths = [item["file_path"] for item in candidates]
    logger.info(f"batch MinerU parsing {len(file_paths)} file(s), output={batch_output}")

    candidates_by_path = {item["file_path"]: item for item in candidates}
    loop = asyncio.get_running_loop()
    result_queue = asyncio.Queue()

    def _producer():
        file_config = deepcopy(multimodal_config)
        file_config.output_folder = batch_output
        try:
            from mx_rag.graphrag.multimodal.parser import DocumentParser

            parser = DocumentParser(file_config)
            for parse_result in parser.parse_stream(file_paths):
                source_path = parse_result.get("input_file", "")
                candidate = candidates_by_path.get(source_path)
                if not candidate:
                    logger.warning(f"batch MinerU result has unknown input: {parse_result}")
                    continue

                item = {
                    "candidate": candidate,
                    "file_path": source_path,
                    "md_path": "",
                    "server": parse_result.get("server", ""),
                    "error": parse_result.get("error", ""),
                }
                source_md = parse_result.get("md_file")
                if source_md:
                    merged_md = _caption_and_merge_mineru_task_output(
                        file_config,
                        parse_result.get("output_dir", ""),
                        source_md,
                    )
                    target_md = os.path.splitext(source_path)[0] + ".md"
                    try:
                        shutil.copy2(merged_md, target_md)
                        item["md_path"] = target_md
                        logger.info(
                            f"batch MinerU markdown copied: original={source_path}, "
                            f"md={target_md}, server={item['server']}"
                        )
                    except Exception as e:
                        item["error"] = f"copy markdown failed: {e}"
                        logger.error(f"copy batch MinerU markdown failed for {source_path}: {e}")
                else:
                    logger.warning(
                        f"batch MinerU produced no markdown for "
                        f"{candidate.get('filename')}: {item['error']}"
                    )
                loop.call_soon_threadsafe(result_queue.put_nowait, item)
        except Exception as e:
            logger.error(f"batch MinerU parsing failed, fallback to normal parsing: {e}")
            for candidate in candidates:
                loop.call_soon_threadsafe(result_queue.put_nowait, {
                    "candidate": candidate,
                    "file_path": candidate["file_path"],
                    "md_path": "",
                    "server": "",
                    "error": str(e),
                })
        finally:
            loop.call_soon_threadsafe(result_queue.put_nowait, None)

    producer_task = asyncio.create_task(asyncio.to_thread(_producer))
    produced = 0
    matched = 0
    while True:
        item = await result_queue.get()
        if item is None:
            break
        produced += 1
        if item.get("md_path"):
            matched += 1
        yield item
    await producer_task
    logger.info(f"batch MinerU matched markdown: {matched}/{produced}")


def _load_and_split_documents(file_obj: Path, converted_md: bool = False):
    """根据文件类型加载并切分文档，返回 Document 列表。

    Args:
        converted_md: True 表示该 .md 由多模态解析转换生成（pdf/pptx/docx/图片/音频
            经 MinerU/ASR 转写而来）。这类文件使用「通用文档」组的切分参数（与界面
            默认分组一致），避免用户配置「通用文档」chunk_size 后对 PDF 等不生效；
            直接上传的 .md 仍使用「Markdown」组参数。
    """
    loader_mng = get_loader_mng()
    loader_info = loader_mng.get_loader(file_obj.suffix)
    # 图片文件无注册 splitter（降级路径），其余文件正常获取
    try:
        splitter_info = loader_mng.get_splitter(file_obj.suffix)
    except KeyError:
        splitter_info = None
    # 打印实际生效的加载器与切分参数，便于测试时确认「文档切分」面板配置已生效
    logger.info(f"[切分参数生效] file={os.path.basename(str(file_obj))}, "
                f"loader={loader_info.loader_class.__name__}, "
                f"loader_params={loader_info.loader_params}, "
                f"converted_md={converted_md}")
    loader = loader_info.loader_class(file_path=file_obj.as_posix(), **loader_info.loader_params)
    if converted_md:
        # 多模态转换生成的 md（pdf/pptx/docx/图片/音频）：切分参数取自「通用文档」组，
        # 与界面默认分组对齐（MarkdownTextSplitter 保留标题结构，参数受通用文档组控制）
        general_cfg = _config_manager.load_chunk_config().get("通用文档", {})
        _conv_chunk_size = int(general_cfg.get("chunk_size", 200))
        _conv_chunk_overlap = int(general_cfg.get("chunk_overlap", 50))
        splitter = MarkdownTextSplitter(
            chunk_size=_conv_chunk_size,
            chunk_overlap=_conv_chunk_overlap,
        )
        # 注：MarkdownTextSplitter 无公开 chunk_size 属性（私有 _chunk_size），
        # 日志直接打印配置值，避免 AttributeError
        logger.info(f"[切分参数生效] converted_md 使用通用文档组: "
                    f"splitter=MarkdownTextSplitter, "
                    f"splitter_params={{'chunk_size': {_conv_chunk_size}, "
                    f"'chunk_overlap': {_conv_chunk_overlap}}}")
        return loader.load_and_split(splitter)
    if splitter_info:
        logger.info(f"[切分参数生效] splitter={splitter_info.splitter_class.__name__}, "
                    f"splitter_params={splitter_info.splitter_params}")
        splitter = splitter_info.splitter_class(**splitter_info.splitter_params)
        return loader.load_and_split(splitter)
    # 图片降级路径：无 splitter，直接加载（ImageLoader 返回单个 base64 Document）
    return loader.load()


def _log_split_chunks(docs: list):
    """打印切分文档片段信息（验证埋点）。"""
    logger.info(f"文档切分完成，共 {len(docs)} 个片段")
    for idx, doc in enumerate(docs[:5]):
        content_preview = doc.page_content[:200].replace("\n", " ")
        logger.info(f"片段 {idx + 1}: {content_preview}")
        logger.info(f"片段 {idx + 1} 元数据: {doc.metadata}")
    image_caption_count = sum(
        1 for doc in docs
        if "![](" in doc.page_content or "图片描述：" in doc.page_content
    )
    logger.info(f"包含图片描述的片段数量: {image_caption_count}")


def _prepare_texts_and_metadata(docs: list):
    """提取切分文本与元数据，返回 (texts, meta_data)。"""
    texts = [doc.page_content for doc in docs if doc.page_content]
    # 视频片段保留 type="video"；其余（文档/图片）维持 type="text"
    meta_data = [
        {**doc.metadata, "type": "video" if doc.metadata.get("type") == "video" else "text"}
        for doc in docs if doc.page_content
    ]
    return texts, meta_data


async def _upload_single_file(file: UploadFile, knowledge_name: str):
    """处理单个文件的上传入库（兼容接口），返回 (filename, result_info, error_info)。

    内部调用分阶段函数：解析阶段 → 入库阶段。
    批量上传请直接使用 upload_file 入口（支持并行解析）。
    """
    logger.info(f"start to upload file: {file.filename}, knowledge_name: {knowledge_name}")
    try:
        # 1. 校验扩展名
        file_ext = _validate_upload_extension(file.filename)

        # 2. 保存文件到磁盘
        try:
            file_path, file_size = await _save_upload_file_to_disk(file, file_ext)
        except UploadError:
            raise
        except Exception as e:
            logger.error(f"write file {file.filename} failed: {e}")
            raise UploadError(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong when upload file")
        finally:
            file.file.close()

        # 解析阶段 + 入库阶段
        parse_result = await _parse_file_from_disk(file_path, file_size, knowledge_name, file.filename)
        ingest_result = await _ingest_file(parse_result, knowledge_name)
        return ingest_result.get("file", file.filename), ingest_result.get("info"), ingest_result.get("error_info")
    except UploadError as e:
        return file.filename, None, e.error_info
    except Exception as e:
        logger.exception(f"unexpected error when upload file {file.filename}: {e}")
        return file.filename, None, f"unexpected error: {e}"


@app.post("/upload_file")
async def upload_file(files: List[UploadFile]= File(...),
                      knowledge_name: str = "test",
                      force_reprocess: Optional[str] = None,
                      ingest_mode: str = "auto",
                      progress_id: Optional[str] = None,
                      strict_mineru: bool = False):
    """批量上传文件解析并入库构建图谱。

    采用分阶段并行策略提升解析效率：
      阶段1（并行）：所有文件并行解析（VLM/MinerU/切分），受 _parse_semaphore 限流
      阶段2（串行）：解析成功的文件顺序入库（build_graph 共享 pipeline，需 _ingest_lock 保护）

    单个文件失败不影响其余文件；压缩包自动解压后对包内文件同样并行解析。
    返回每个文件的处理结果。

    Args:
        force_reprocess: 可选，逗号分隔的文件名列表。对这些文件跳过
            check_document_exist 检查，强制重新执行 add_file + build_graph。
            用于前端检测到重复文件后用户确认重新处理的场景。
        ingest_mode: "auto"=解析后直接入库（原行为，保持兼容）；
            "manual"=两阶段上传：仅解析+切分，结果暂存并返回 task_id 与切分片段，
            由前端展示后调用 /confirm_ingest 确认入库或 /cancel_ingest 取消。
        strict_mineru: True 时，适合 MinerU 批处理的文件如果 MinerU 失败则直接返回失败，
            不再 fallback 到普通解析。主要用于性能压测，避免服务异常被误判为提速。
    """
    logger.info(f"[/upload_file] 收到请求: file_count={len(files)}, "
                f"knowledge_name={knowledge_name}, "
                f"force_reprocess_raw={force_reprocess!r}, "
                f"ingest_mode={ingest_mode}, "
                f"strict_mineru={strict_mineru}")
    logger.info(f"[/upload_file] 上传文件清单: {[(f.filename, f.size) for f in files]}")

    if not files:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": "No files provided"},
        )
    _progress_init(
        progress_id,
        total_files=len(files),
        message=f"准备处理 {len(files)} 个文件",
    )

    # 解析 force_reprocess（逗号分隔的文件名 → set，规范化为 basename）
    force_reprocess_set = set()
    if force_reprocess:
        force_reprocess_set = {
            os.path.basename(name.strip())
            for name in force_reprocess.split(",")
            if name.strip()
        }
    logger.info(f"[/upload_file] force_reprocess_set={force_reprocess_set}")

    total = len(files)
    results = []

    # ===== 分类：压缩包 vs 普通文件 =====
    archive_files = []
    normal_files = []
    for file in files:
        # 修复 multipart 上传时中文文件名编码错误
        # requests 库将中文文件名编码为 GBK 字节，python-multipart 按 latin-1/CP437 解码导致乱码
        file.filename = _repair_filename_encoding(file.filename)
        logger.info(f"[DIAG] processing file: filename='{file.filename}', "
                    f"content_type='{file.content_type}'")
        if _is_archive_file(file.filename):
            archive_files.append(file)
        else:
            normal_files.append(file)

    # ===== 阶段1A：普通文件并行保存 + MinerU 文档批量解析 =====
    async def _save_upload_candidate(file: UploadFile) -> dict:
        """保存文件到磁盘，返回后续解析需要的候选信息。

        磁盘复用：若 /home/data/files/{filename} 已存在且大小一致，跳过写盘直接复用。
        """
        try:
            file_ext = _validate_upload_extension(file.filename)
            filename = file.filename
            _progress_step(
                progress_id,
                stage="保存文件",
                current_file=filename,
                message=f"正在保存文件：{filename}",
            )

            # ===== 磁盘复用判断：避免重复文件重复写盘 =====
            disk_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, filename)))
            upload_dir_abs = os.path.abspath(upload_file_dir)
            disk_exists = (disk_path.startswith(upload_dir_abs) and os.path.exists(disk_path))
            disk_size_match = (disk_exists and os.path.getsize(disk_path) == file.size)
            reuse_disk = disk_exists and disk_size_match

            logger.info(f"[_save_and_parse] file={filename}, upload_size={file.size}, "
                        f"disk_exists={disk_exists}, "
                        f"disk_size_actual={os.path.getsize(disk_path) if disk_exists else -1}, "
                        f"disk_size_match={disk_size_match}, reuse_disk={reuse_disk}")

            if reuse_disk:
                # 磁盘已存在相同文件（同名同大小），跳过写盘直接复用
                logger.info(f"[_save_and_parse] reuse existing disk file, skip write: {disk_path}")
                file_path, file_size = disk_path, os.path.getsize(disk_path)
                file.file.close()
            else:
                try:
                    file_path, file_size = await _save_upload_file_to_disk(file, file_ext)
                except UploadError:
                    raise
                except Exception as e:
                    logger.error(f"write file {filename} failed: {e}")
                    raise UploadError(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong when upload file")
                finally:
                    file.file.close()

            return {
                "filename": filename,
                "file_path": file_path,
                "file_size": file_size,
                "error_info": None,
            }
        except UploadError as e:
            if ingest_mode == "manual":
                _progress_file_done(
                    progress_id,
                    filename=file.filename,
                    success=False,
                    message=f"解析失败: {e.error_info}",
                )
            return {"filename": file.filename, "error_info": f"解析失败: {e.error_info}"}
        except Exception as e:
            logger.exception(f"save upload candidate failed for {file.filename}: {e}")
            if ingest_mode == "manual":
                _progress_file_done(
                    progress_id,
                    filename=file.filename,
                    success=False,
                    message=f"解析失败: {e}",
                )
            return {"filename": file.filename, "error_info": f"解析失败: {e}"}

    async def _parse_saved_candidate(candidate: dict, preprocessed_md_map: Dict[str, str]) -> dict:
        """解析已保存文件；MinerU batch 成功的文件直接使用预处理 md。"""
        if candidate.get("error_info"):
            candidate["_upload_index"] = candidate.get("index", 10 ** 9)
            return candidate

        filename = candidate["filename"]
        file_path = candidate["file_path"]
        file_size = candidate["file_size"]
        try:
            async with _parse_semaphore:
                force = os.path.basename(filename) in force_reprocess_set
                preprocessed_md = preprocessed_md_map.get(file_path)
                logger.info(f"[_save_and_parse] enter parse stage: file={filename}, "
                            f"force_reprocess={force}, "
                            f"in_force_set={os.path.basename(filename) in force_reprocess_set}, "
                            f"preprocessed_md={preprocessed_md}")
                result = await _parse_file_from_disk(
                    file_path, file_size, knowledge_name, filename,
                    force_reprocess=force,
                    progress_id=progress_id,
                    preprocessed_md=preprocessed_md,
                )
                result["_upload_index"] = candidate.get("index", 10 ** 9)
                return result
        except UploadError as e:
            return {
                "filename": filename,
                "_upload_index": candidate.get("index", 10 ** 9),
                "error_info": f"解析失败: {e.error_info}",
            }
        except Exception as e:
            logger.exception(f"parse stage failed for {filename}: {e}")
            return {
                "filename": filename,
                "_upload_index": candidate.get("index", 10 ** 9),
                "error_info": f"解析失败: {e}",
            }

    normal_parse_results = []
    if normal_files:
        logger.info(f"parallel saving {len(normal_files)} normal file(s)...")
        saved_candidates = await asyncio.gather(*[_save_upload_candidate(f) for f in normal_files])
        for idx, item in enumerate(saved_candidates):
            item["index"] = idx

        mm_cfg = _config_manager.get_multimodal_config()
        mineru_enabled = bool(mm_cfg.get("enabled", False))
        mineru_candidates = [
            item for item in saved_candidates
            if mineru_enabled and not item.get("error_info") and _is_mineru_batch_candidate(item["file_path"])
        ]
        mineru_candidate_paths = {item["file_path"] for item in mineru_candidates}

        parse_tasks = []
        immediate_parse_results = []
        for item in saved_candidates:
            if item.get("error_info") or item["file_path"] not in mineru_candidate_paths:
                parse_tasks.append(asyncio.create_task(_parse_saved_candidate(item, {})))

        async for mineru_item in _process_mineru_batch_to_markdown_stream(mineru_candidates):
            candidate = mineru_item["candidate"]
            md_path = mineru_item.get("md_path")
            preprocessed_md_map = {candidate["file_path"]: md_path} if md_path else {}
            logger.info(
                f"pipeline scheduling parse after MinerU: file={candidate['filename']}, "
                f"md={md_path}, server={mineru_item.get('server')}, error={mineru_item.get('error')}"
            )
            if strict_mineru and not md_path:
                error = mineru_item.get("error") or "MinerU produced no markdown"
                logger.error(
                    f"strict MinerU enabled, mark file failed instead of fallback: "
                    f"file={candidate['filename']}, server={mineru_item.get('server')}, error={error}"
                )
                immediate_parse_results.append({
                    "filename": candidate["filename"],
                    "_upload_index": candidate.get("index", 10 ** 9),
                    "error_info": f"MinerU解析失败: {error}",
                })
                continue
            parse_tasks.append(asyncio.create_task(_parse_saved_candidate(candidate, preprocessed_md_map)))

        normal_parse_results = list(immediate_parse_results)
        if parse_tasks:
            normal_parse_results.extend(await asyncio.gather(*parse_tasks))
        normal_parse_results.sort(key=lambda item: item.get("_upload_index", 10 ** 9))

    # ===== 阶段1B：压缩包解压 + 包内文件并行解析 =====
    archive_results = []
    archive_pending_results = []
    for file in archive_files:
        logger.info(f"extracting archive: {file.filename}")
        _progress_step(
            progress_id,
            stage="解压压缩包",
            current_file=file.filename,
            message=f"正在解压压缩包：{file.filename}",
        )
        sub_results, sub_pending = await _extract_archive(file, knowledge_name, ingest_mode, progress_id)
        archive_results.extend(sub_results)
        archive_pending_results.extend(sub_pending)

    # ===== 两阶段上传（manual）：仅解析，暂存供前端确认入库 =====
    if ingest_mode == "manual":
        _cleanup_stale_pending_ingest()
        import uuid as _uuid
        task_id = _uuid.uuid4().hex
        all_parse_results = list(normal_parse_results) + list(archive_pending_results)
        # 组装前端预览：每文件的切分片段（docs 已切分）
        files_info = []
        for pr in all_parse_results:
            files_info.append(_preview_parse_result(pr))
        with _PENDING_INGEST_LOCK:
            _PENDING_INGEST[task_id] = {
                "knowledge_name": knowledge_name,
                "status": "complete",
                "total_files": len(all_parse_results),
                "parsed_files": len(all_parse_results),
                "failed_files": sum(1 for pr in all_parse_results if pr.get("error_info")),
                "results": all_parse_results,
                "files": deepcopy(files_info),
                "message": f"解析完成：{len(all_parse_results)} 个文件待确认",
                "created_at": time.time(),
                "updated_at": time.time(),
            }
        # 压缩包展示信息：头部/汇总条目键名为 "file"（非 "filename"），直接追加进
        # files_info 会导致前端取 filename 为空、渲染出"（0 个片段）"假条目，
        # 因此仅把压缩包摘要并入 info 文本，不追加进逐文件预览列表
        archive_summary = next((r.get("info") for r in archive_results if r.get("archive_details")), "")
        info_suffix = f"｜{archive_summary}" if archive_summary else ""
        success_count = sum(1 for f in files_info if not f.get("error_info"))
        logger.info(f"manual upload parsed: {success_count}/{len(files_info)} file(s) ready, "
                    f"task_id={task_id}")
        _progress_finish(
            progress_id,
            success=success_count == len(files_info),
            message=f"解析完成：{success_count}/{len(files_info)} 个文件可入库（待确认）{info_suffix}",
        )
        return JSONResponse(content={
            "task_id": task_id,
            "info": f"解析完成：{success_count}/{len(files_info)} 个文件可入库（待确认）{info_suffix}",
            "files": files_info,
        })

    # ===== 阶段2：串行入库（_ingest_lock 保护） =====
    logger.info(f"sequential ingesting {len(normal_parse_results)} parsed file(s)...")
    for parse_result in normal_parse_results:
        ingest_result = await _ingest_file(parse_result, knowledge_name, progress_id=progress_id)
        results.append(ingest_result)

    # 压缩包结果（已在 _extract_archive 内完成入库）
    results.extend(archive_results)

    success_count = sum(1 for r in results if r.get("error_info") is None)
    logger.info(f"batch upload finished: {success_count}/{total} succeeded")
    _progress_finish(
        progress_id,
        success=success_count == len(results),
        message=f"批量入库完成：{success_count}/{len(results)} 个文件成功",
    )
    return JSONResponse(content={
        "info": f"batch upload finished: {success_count}/{total} succeeded",
        "details": results,
    })


async def _run_upload_file_session(task_id: str, candidates: List[dict],
                                   knowledge_name: str, force_reprocess_set: set,
                                   progress_id: Optional[str] = None) -> None:
    """后台解析会话：每完成一个文件就放入 pending，供前端确认入库。"""
    result_queue = asyncio.Queue()
    parse_tasks = []

    async def _parse_candidate(candidate: dict, preprocessed_md: Optional[str] = None) -> dict:
        filename = candidate["filename"]
        try:
            async with _parse_semaphore:
                force = os.path.basename(filename) in force_reprocess_set
                logger.info(
                    f"[/upload_file_session] enter parse stage: file={filename}, "
                    f"force_reprocess={force}, preprocessed_md={preprocessed_md}"
                )
                result = await _parse_file_from_disk(
                    candidate["file_path"], candidate["file_size"], knowledge_name, filename,
                    force_reprocess=force, progress_id=progress_id,
                    preprocessed_md=preprocessed_md,
                )
                result["_upload_index"] = candidate.get("index", 10 ** 9)
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=result.get("error_info") is None,
                    message=result.get("error_info") or f"解析完成：{filename}",
                )
                return result
        except Exception as e:
            logger.exception(f"pipeline parse stage failed for {filename}: {e}")
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=f"解析失败: {e}",
            )
            return {
                "filename": filename,
                "_upload_index": candidate.get("index", 10 ** 9),
                "error_info": f"解析失败: {e}",
            }

    async def _run_and_queue(candidate: dict, preprocessed_md: Optional[str] = None) -> None:
        await result_queue.put(await _parse_candidate(candidate, preprocessed_md))

    async def _scheduler() -> None:
        scheduled_paths = set()
        try:
            mm_cfg = _config_manager.get_multimodal_config()
            mineru_enabled = bool(mm_cfg.get("enabled", False))
            mineru_candidates = [
                item for item in candidates
                if mineru_enabled and _is_mineru_batch_candidate(item["file_path"])
            ]
            mineru_candidate_paths = {item["file_path"] for item in mineru_candidates}

            for item in candidates:
                if item["file_path"] not in mineru_candidate_paths:
                    task = asyncio.create_task(_run_and_queue(item))
                    parse_tasks.append(task)
                    scheduled_paths.add(item["file_path"])

            async for mineru_item in _process_mineru_batch_to_markdown_stream(mineru_candidates):
                candidate = mineru_item["candidate"]
                md_path = mineru_item.get("md_path")
                logger.info(
                    f"pipeline scheduling parse after MinerU: file={candidate['filename']}, "
                    f"md={md_path}, server={mineru_item.get('server')}, error={mineru_item.get('error')}"
                )
                task = asyncio.create_task(_run_and_queue(candidate, md_path if md_path else None))
                parse_tasks.append(task)
                scheduled_paths.add(candidate["file_path"])

        except Exception as e:
            logger.exception(f"[/upload_file_session] scheduler failed: {e}")
            for candidate in candidates:
                if candidate["file_path"] in scheduled_paths:
                    continue
                await result_queue.put({
                    "filename": candidate["filename"],
                    "_upload_index": candidate.get("index", 10 ** 9),
                    "error_info": f"解析失败: {e}",
                })
        finally:
            if parse_tasks:
                await asyncio.gather(*parse_tasks, return_exceptions=True)
            await result_queue.put(None)

    scheduler_task = asyncio.create_task(_scheduler())
    try:
        while True:
            parse_result = await result_queue.get()
            if parse_result is None:
                break
            _pending_add_parse_result(task_id, parse_result)
        await scheduler_task
        snapshot = _pending_snapshot(task_id) or {}
        parsed = snapshot.get("parsed_files", 0)
        failed = snapshot.get("failed_files", 0)
        status = "error" if failed and failed == parsed else "complete"
        message = f"解析完成：{parsed - failed}/{parsed} 个文件可入库"
        _pending_finish(task_id, status, message)
        _progress_finish(progress_id, success=status == "complete", message=message)
        logger.info(f"[/upload_file_session] finished task={task_id}, {message}")
    except Exception as e:
        logger.exception(f"[/upload_file_session] task failed: task={task_id}, error={e}")
        _pending_finish(task_id, "error", f"解析任务失败: {e}")
        _progress_finish(progress_id, success=False, message=f"解析任务失败: {e}")


@app.post("/upload_file_session")
async def upload_file_session(files: List[UploadFile] = File(...),
                              knowledge_name: str = "test",
                              force_reprocess: Optional[str] = None,
                              progress_id: Optional[str] = None):
    """启动批量解析会话，立即返回 task_id；文件解析完成后可逐个确认入库。"""
    if not files:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": "No files provided"},
        )

    _cleanup_stale_pending_ingest()
    import uuid as _uuid
    task_id = _uuid.uuid4().hex
    force_reprocess_set = {
        os.path.basename(name.strip())
        for name in (force_reprocess or "").split(",")
        if name.strip()
    }
    _progress_init(
        progress_id,
        total_files=len(files),
        message=f"准备流水线解析 {len(files)} 个文件",
    )

    now = time.time()
    with _PENDING_INGEST_LOCK:
        _PENDING_INGEST[task_id] = {
            "knowledge_name": knowledge_name,
            "status": "running",
            "total_files": len(files),
            "parsed_files": 0,
            "failed_files": 0,
            "results": [],
            "files": [],
            "message": f"已创建解析任务：{len(files)} 个文件",
            "created_at": now,
            "updated_at": now,
        }

    candidates = []
    for idx, file in enumerate(files):
        file.filename = _repair_filename_encoding(file.filename)
        filename = file.filename
        try:
            if _is_archive_file(filename):
                raise UploadError(HTTPStatus.BAD_REQUEST, "流水线解析暂不支持压缩包，请使用普通上传流程")
            file_ext = _validate_upload_extension(filename)
            _progress_step(
                progress_id,
                stage="保存文件",
                current_file=filename,
                message=f"正在保存文件：{filename}",
            )
            disk_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, filename)))
            upload_dir_abs = os.path.abspath(upload_file_dir)
            disk_exists = (disk_path.startswith(upload_dir_abs) and os.path.exists(disk_path))
            disk_size_match = (disk_exists and os.path.getsize(disk_path) == file.size)
            if disk_exists and disk_size_match:
                logger.info(f"[/upload_file_session] reuse existing disk file: {disk_path}")
                file_path, file_size = disk_path, os.path.getsize(disk_path)
                file.file.close()
            else:
                try:
                    file_path, file_size = await _save_upload_file_to_disk(file, file_ext)
                finally:
                    file.file.close()
            candidates.append({
                "index": idx,
                "filename": filename,
                "file_path": file_path,
                "file_size": file_size,
            })
        except UploadError as e:
            parse_result = {
                "filename": filename,
                "_upload_index": idx,
                "error_info": f"解析失败: {e.error_info}",
            }
            _pending_add_parse_result(task_id, parse_result)
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=parse_result["error_info"],
            )
        except Exception as e:
            logger.exception(f"[/upload_file_session] save failed for {filename}: {e}")
            parse_result = {
                "filename": filename,
                "_upload_index": idx,
                "error_info": f"解析失败: {e}",
            }
            _pending_add_parse_result(task_id, parse_result)
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=parse_result["error_info"],
            )

    if candidates:
        asyncio.create_task(_run_upload_file_session(
            task_id, candidates, knowledge_name, force_reprocess_set, progress_id
        ))
    else:
        snapshot = _pending_snapshot(task_id) or {}
        failed = snapshot.get("failed_files", 0)
        _pending_finish(task_id, "error", f"解析任务失败：{failed} 个文件保存失败")
        _progress_finish(progress_id, success=False, message=f"解析任务失败：{failed} 个文件保存失败")

    return JSONResponse(content={
        "task_id": task_id,
        "message": "解析任务已启动",
    })


@app.get("/pending_ingest/{task_id}")
async def get_pending_ingest(task_id: str):
    """查询解析会话中已完成、可确认入库的文件。"""
    _cleanup_stale_pending_ingest()
    snapshot = _pending_snapshot(task_id)
    if not snapshot:
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"任务不存在或已过期，请重新上传: {task_id}"},
        )
    return JSONResponse(content=snapshot)


# ==================== 两阶段上传：确认/取消入库接口 ====================

class ConfirmIngestParam(BaseModel):
    task_id: str
    file_names: Optional[List[str]] = None


@app.post("/confirm_ingest")
async def confirm_ingest(param: ConfirmIngestParam, progress_id: Optional[str] = None):
    """确认入库：对 /upload_file?ingest_mode=manual 暂存的解析结果执行抽取+入库。

    file_names 可选：传了只入库指定的文件（逐文件确认场景），未入库的剩余文件
    继续保留在暂存中；不传则入库全部文件。与 auto 模式阶段2 一致：逐文件串行
    _ingest_file（_ingest_lock 保护）。返回 details 与 remaining_files（剩余待处理文件）。
    """
    task_id = param.task_id.strip()
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return JSONResponse(
                status_code=HTTPStatus.NOT_FOUND,
                content={"error": f"任务不存在或已过期，请重新上传: {task_id}"},
            )
        knowledge_name = record["knowledge_name"]
        all_results = list(record.get("results", []))
        all_files = list(record.get("files", []))
        is_running = record.get("status") == "running"

        if param.file_names:
            target_set = {os.path.basename(n.strip()) for n in param.file_names if n.strip()}
            selected = [pr for pr in all_results
                        if os.path.basename(pr.get("filename", "")) in target_set]
            remaining = [pr for pr in all_results
                         if os.path.basename(pr.get("filename", "")) not in target_set]
            remaining_files_preview = [
                item for item in all_files
                if os.path.basename(item.get("filename", "")) not in target_set
            ]
            logger.info(f"[/confirm_ingest] task={task_id}, 指定文件 {len(selected)} 个入库, "
                        f"剩余 {len(remaining)} 个保留待处理, running={is_running}")
        else:
            selected = all_results
            remaining = []
            remaining_files_preview = []

        record["results"] = remaining
        record["files"] = remaining_files_preview
        record["updated_at"] = time.time()
        if remaining or is_running:
            _PENDING_INGEST[task_id] = record
        else:
            _PENDING_INGEST.pop(task_id, None)

    _progress_init(
        progress_id,
        total_files=len(selected),
        message=f"准备入库 {len(selected)} 个文件",
    )
    logger.info(f"[/confirm_ingest] task={task_id}, knowledge={knowledge_name}, "
                f"files={len(selected)}")
    results = []
    for parse_result in selected:
        ingest_result = await _ingest_file(parse_result, knowledge_name, progress_id=progress_id)
        results.append(ingest_result)

    success_count = sum(1 for r in results if r.get("error_info") is None)
    logger.info(f"confirm ingest finished: {success_count}/{len(results)} succeeded (task={task_id})")
    _progress_finish(
        progress_id,
        success=success_count == len(results),
        message=f"入库完成：{success_count}/{len(results)} 个文件成功",
    )
    return JSONResponse(content={
        "info": f"batch ingest finished: {success_count}/{len(results)} succeeded",
        "details": results,
        "remaining_files": [os.path.basename(r.get("filename", "")) for r in remaining],
        "task_status": "running" if is_running else "complete",
    })


class CancelIngestParam(BaseModel):
    task_id: str
    file_names: Optional[List[str]] = None


@app.post("/cancel_ingest")
async def cancel_ingest(param: CancelIngestParam):
    """取消入库：丢弃 /upload_file?ingest_mode=manual 暂存的解析结果，不入库不抽取。

    file_names 可选：传了只丢弃指定的文件（逐文件取消场景），其余文件保留；
    不传则丢弃全部。原始上传文件保留在磁盘，可在控制台重新配置切分参数后重新上传。
    """
    task_id = param.task_id.strip()
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            logger.info(f"[/cancel_ingest] task={task_id} not found (already processed)")
            return JSONResponse(content={"message": "ok", "cancelled": False,
                                         "remaining_files": []})

        all_results = list(record.get("results", []))
        all_files = list(record.get("files", []))
        is_running = record.get("status") == "running"
        if param.file_names:
            target_set = {os.path.basename(n.strip()) for n in param.file_names if n.strip()}
            dropped = [pr for pr in all_results
                       if os.path.basename(pr.get("filename", "")) in target_set]
            remaining = [pr for pr in all_results
                         if os.path.basename(pr.get("filename", "")) not in target_set]
            remaining_files_preview = [
                item for item in all_files
                if os.path.basename(item.get("filename", "")) not in target_set
            ]
            logger.info(f"[/cancel_ingest] task={task_id}, 丢弃 {len(dropped)} 个文件, "
                        f"剩余 {len(remaining)} 个保留, running={is_running}")
        else:
            dropped = all_results
            remaining = []
            remaining_files_preview = []
            is_running = False
            logger.info(f"[/cancel_ingest] task={task_id} cancelled, dropped "
                        f"{len(dropped)} parsed file(s)")

        if param.file_names and (remaining or is_running):
            record["results"] = remaining
            record["files"] = remaining_files_preview
            record["updated_at"] = time.time()
            _PENDING_INGEST[task_id] = record
        else:
            _PENDING_INGEST.pop(task_id, None)

    return JSONResponse(content={"message": "ok", "cancelled": True,
                                 "remaining_files": [os.path.basename(r.get("filename", "")) for r in remaining],
                                 "task_status": "running" if is_running else "complete"})


class RetrievalParam(BaseModel):
    query: str
    knowledge_name: str = "test"
    retrieval_setting: Optional[dict] = {"top_k": 5, "score_threshold": 0.6, "subgraph_depth": 3}


class TestQueryLLMParam(BaseModel):
    """检索问答模型连通性测试参数（前端传当前输入框值，未保存也可测试）。"""
    service_url: str
    model_name: str
    token: Optional[str] = ""


class FetchModelsParam(BaseModel):
    """模型列表拉取参数。通过后端代理请求，确保与后端真实网络路径一致。"""
    service_url: str
    token: Optional[str] = ""


def _resolve_models_url(service_url: str) -> str:
    """从 OpenAI 兼容推理地址推导 /v1/models 地址。"""
    url = normalize_service_url(service_url, "")
    if not url:
        return ""
    url = url.rstrip("/")
    if url.endswith("/v1/models"):
        return url
    for seg in ("/chat/completions", "/embeddings", "/rerank", "/completions"):
        idx = url.find(seg)
        if idx != -1 and url[:idx].endswith("/v1"):
            return url[:idx] + "/models"
    if url.endswith("/v1"):
        return url + "/models"
    if "/v1/" in url:
        return url.split("/v1/", 1)[0] + "/v1/models"
    return url + "/v1/models"


@app.post("/fetch_models")
async def fetch_models(param: FetchModelsParam):
    """从后端侧拉取 OpenAI 兼容服务模型列表，避免前端机器网络不可达造成误判。"""
    models_url = _resolve_models_url(param.service_url)
    if not models_url:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST,
                            content={"success": False, "message": "请先填写服务URL", "models": []})
    headers = {}
    if param.token:
        headers["Authorization"] = f"Bearer {param.token}"
    try:
        logger.info(f"[fetch_models] request models_url={models_url}")
        resp = await asyncio.to_thread(httpx.get, models_url, headers=headers, timeout=8)
        if resp.status_code >= 300:
            return JSONResponse(content={
                "success": False,
                "message": f"模型列表拉取失败（HTTP {resp.status_code}）：{resp.text[:200]}",
                "models": [],
                "models_url": models_url,
            })
        data = resp.json()
        items = data.get("data", []) if isinstance(data, dict) else data
        names = []
        for item in items:
            if isinstance(item, dict):
                name = item.get("id") or item.get("model") or item.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(item, str):
                names.append(item)
        return JSONResponse(content={
            "success": bool(names),
            "message": f"拉取成功，共 {len(names)} 个模型" if names else "服务可达但未返回模型名称",
            "models": names,
            "models_url": models_url,
        })
    except httpx.TimeoutException:
        return JSONResponse(content={"success": False, "message": f"连接超时：{models_url}",
                                     "models": [], "models_url": models_url})
    except Exception as e:
        logger.error(f"fetch models failed: {e}")
        return JSONResponse(content={"success": False, "message": f"模型列表拉取失败: {str(e)[:200]}",
                                     "models": [], "models_url": models_url})


@app.post("/test_query_llm")
async def test_query_llm(param: TestQueryLLMParam):
    """测试检索问答模型服务连通性：用提供的 URL/模型名/token 发一个最小 chat 请求。

    与「测试后端连接」按钮定位一致：仅供前端在配置面板即时验证服务可达性，
    不影响任何入库/检索流程。成功返回 {"success": true}，失败返回 {"success": false, message}。
    注意：前端传当前输入框值（可能只填 ip:port），必须先规范化再发起请求，
    否则 RequestUtils 的 URL 校验（is_url_valid 要求 http(s):// 前缀）会直接失败。
    """
    try:
        if not param.service_url or not param.model_name:
            return JSONResponse(content={
                "success": False,
                "message": "请先填写服务URL与模型名称",
            })
        service_url = normalize_service_url(param.service_url, "/v1/chat/completions")
        logger.info(f"[test_query_llm] request service_url={service_url}, model={param.model_name}")
        llm = Text2TextLLM(
            base_url=service_url,
            model_name=param.model_name,
            token=param.token or _get_global_token(),
            client_param=ClientParam(timeout=15, use_http=True),
            llm_config=LLMParameterConfig(max_tokens=16, temperature=0.1),
        )
        resp = llm.chat("ping", llm_config=llm.llm_config)
        if resp:
            return JSONResponse(content={
                "success": True,
                "message": f"连接成功，模型已响应（{len(resp)} 字符）",
            })
        return JSONResponse(content={
            "success": False,
            "message": "服务可达但模型无响应，请检查模型名称、token 与接口路径",
        })
    except Exception as e:
        logger.error(f"test query llm failed: {e}")
        return JSONResponse(content={"success": False, "message": f"连接失败: {str(e)[:200]}"})


def _test_response(success: bool, message: str) -> JSONResponse:
    """测试连接接口的统一响应包装：{"success": bool, "message": str}。"""
    return JSONResponse(content={"success": success, "message": message})


class TestLlmParam(BaseModel):
    """LLM 服务连通性测试参数（前端传当前输入框值，未保存也可测试）。"""
    base_url: str
    model_name: str
    token: Optional[str] = ""


@app.post("/test_llm")
async def test_llm(param: TestLlmParam):
    """测试 LLM 服务连通性：用提供的 URL/模型名/token 发一个最小 chat 请求（同 /test_query_llm 模式）。"""
    try:
        if not param.base_url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        base_url = normalize_service_url(param.base_url, "/v1/chat/completions")
        logger.info(f"[test_llm] request base_url={base_url}, model={param.model_name}")
        llm = Text2TextLLM(
            base_url=base_url,
            model_name=param.model_name,
            token=param.token or _get_global_token(),
            client_param=ClientParam(timeout=15, use_http=True),
            llm_config=LLMParameterConfig(max_tokens=16, temperature=0.1),
        )
        resp = llm.chat("ping", llm_config=llm.llm_config)
        if resp:
            return _test_response(True, f"连接成功，模型已响应（{len(resp)} 字符）")
        return _test_response(False, "服务可达但模型无响应，请检查模型名称、token 与接口路径")
    except Exception as e:
        logger.error(f"test llm failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestRerankerParam(BaseModel):
    """Reranker 服务连通性测试参数。"""
    url: str
    model_name: str
    token: Optional[str] = ""


@app.post("/test_reranker")
async def test_reranker(param: TestRerankerParam):
    """测试 Reranker 服务连通性：最小 rerank 调用验证。"""
    try:
        if not param.url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        url = normalize_service_url(param.url, "/v1/rerank")
        logger.info(f"[test_reranker] request url={url}, model={param.model_name}")
        reranker = TEIReranker(url=url, client_param=ClientParam(timeout=3, retries=0, use_http=True),
                               token=param.token or _get_global_token(), model_name=param.model_name,
                               allow_legacy_fallback=False)
        scores = reranker.rerank("ping", ["ping"], batch_size=1)
        if len(scores) > 0:
            return _test_response(True, "连接成功，Reranker 服务正常（已重排 1 个文本）")
        return _test_response(False, f"服务可达但返回为空，请检查模型名称、token 与接口路径（实际请求: {url}）")
    except Exception as e:
        logger.error(f"test reranker failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestEmbeddingParam(BaseModel):
    """Embedding 服务连通性测试参数。"""
    url: str
    model_name: str
    token: Optional[str] = ""


@app.post("/test_embedding")
async def test_embedding(param: TestEmbeddingParam):
    """测试 Embedding 服务连通性：最小 embed_query 调用验证。"""
    try:
        if not param.url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        url = normalize_service_url(param.url, "/v1/embeddings")
        logger.info(f"[test_embedding] request url={url}, model={param.model_name}")
        emb = TEIEmbedding(url=url, client_param=ClientParam(timeout=15, use_http=True,
                                                             response_limit_size=10 * MB),
                           token=param.token or _get_global_token(), model_name=param.model_name)
        vec = emb.embed_query("ping")
        if vec:
            return _test_response(True, f"连接成功，Embedding 服务正常（向量维度 {len(vec)}）")
        return _test_response(False, f"服务可达但返回为空，请检查模型名称、token 与接口路径（实际请求: {url}）")
    except Exception as e:
        logger.error(f"test embedding failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


async def _probe_openai_compatible(base_url: str, token: str, service_name: str) -> JSONResponse:
    """探测 OpenAI 兼容服务（GET /v1/models）：VLM / 音频 ASR 共用。

    vLLM 等 OpenAI 兼容服务均支持 /v1/models；无法携带音频/图片内容做最小真实调用，
    因此以模型列表探测验证「服务可达 + 模型列表可返回」，失败时给出具体原因。
    """
    url = normalize_service_url(base_url, "/v1/chat/completions")
    base = url.rsplit("/v1", 1)[0] if "/v1" in url else url
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = await asyncio.to_thread(httpx.get, f"{base}/v1/models", headers=headers, timeout=15)
        if resp.status_code < 300:
            data = resp.json()
            items = data.get("data", []) if isinstance(data, dict) else []
            names = []
            for it in items:
                if isinstance(it, dict):
                    n = it.get("id") or it.get("model") or it.get("name")
                    if n:
                        names.append(str(n))
            names_str = ", ".join(names[:5]) if names else "未返回模型列表"
            return _test_response(True, f"连接成功，{service_name} 服务可用"
                                        f"（HTTP {resp.status_code}，模型：{names_str}）")
        return _test_response(False, f"服务可达但返回错误（HTTP {resp.status_code}）：{resp.text[:200]}")
    except httpx.ConnectError:
        return _test_response(False, "无法连接到服务，请检查服务URL（ip:port）与网络连通性")
    except httpx.TimeoutException:
        return _test_response(False, "连接超时，请检查服务URL（ip:port）与网络连通性")
    except Exception as e:
        logger.error(f"probe openai compatible service failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestVlmParam(BaseModel):
    """VLM 服务连通性测试参数。"""
    service_url: str
    model_name: str
    token: Optional[str] = ""


@app.post("/test_vlm")
async def test_vlm(param: TestVlmParam):
    """测试 VLM 服务连通性：GET /v1/models 探测（vLLM OpenAI 兼容服务）。"""
    if not param.service_url or not param.model_name:
        return _test_response(False, "请先填写服务URL与模型名称")
    return await _probe_openai_compatible(param.service_url, param.token, "VLM")


class TestAudioParam(BaseModel):
    """音频解析（ASR）服务连通性测试参数。"""
    service_url: str
    model_name: str
    token: Optional[str] = ""


@app.post("/test_audio")
async def test_audio(param: TestAudioParam):
    """测试音频解析（ASR）服务连通性：GET /v1/models 探测。"""
    if not param.service_url or not param.model_name:
        return _test_response(False, "请先填写服务URL与模型名称")
    return await _probe_openai_compatible(param.service_url, param.token, "音频解析")


class TestMineruParam(BaseModel):
    """MinerU 解析服务连通性测试参数。"""
    service_url: str


@app.post("/test_mineru")
async def test_mineru(param: TestMineruParam):
    """测试 MinerU 服务连通性：优先探测 GET /openapi.json，失败降级 GET /tasks。

    MinerU 为 FastAPI 服务：/openapi.json 是 FastAPI 标准端点（默认挂载，返回 200），
    是最干净的存活判定；仅当服务显式关闭了 openapi（404）时降级探测 /tasks
    （任务接口仅支持 POST，GET 返回 405 也说明服务进程存活），响应码 <500 即判定可达。
    """
    try:
        if not param.service_url:
            return _test_response(False, "请先填写服务URL")
        url = normalize_service_url(param.service_url, "")
        base = url.rstrip("/")
        resp = await asyncio.to_thread(httpx.get, f"{base}/openapi.json", timeout=15)
        if resp.status_code == 200:
            return _test_response(True, "连接成功，MinerU 服务可用（HTTP 200）")
        # 降级：openapi 未暴露，探测任务接口（405 也说明 FastAPI 服务存活）
        resp2 = await asyncio.to_thread(httpx.get, f"{base}/tasks", timeout=15)
        if resp2.status_code < 500:
            return _test_response(True, f"连接成功，MinerU 服务可达（HTTP {resp2.status_code}）")
        return _test_response(False, f"服务返回错误（HTTP {resp2.status_code}）：{resp2.text[:200]}")
    except httpx.ConnectError:
        return _test_response(False, "无法连接到服务，请检查服务URL（ip:port）与网络连通性")
    except httpx.TimeoutException:
        return _test_response(False, "连接超时，请检查服务URL（ip:port）与网络连通性")
    except Exception as e:
        logger.error(f"test mineru failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


def _fallback_contexts(final_contexts: list, raw_chunks: list, scores, mode: str) -> list:
    """Reranker 服务不可达（返回空分数数组）时回退使用全部召回片段（降级容错）。

    仅当 `scores` 为空数组（服务失败特征：连接被拒/超时等）时回退，避免回答上下文为空。
    注意与「分数全部低于 score_threshold」区分：后者 scores 非空（服务正常），
    过滤后为空是用户的阈值语义，必须保持为空（不塞回低相关片段）。
    回退的片段无真实分数，统一标记 score=0.0（前端展示为"未评分"）。
    """
    if len(scores) > 0 or not raw_chunks:
        return final_contexts
    # 诊断增强：打印 Reranker 配置与排查指引，便于定位服务不可达原因
    try:
        _rcfg = _config_manager.get_reranker_config()
        _rerank_hint = f"url={_rcfg.get('url')}, model_name={_rcfg.get('model_name')}"
    except Exception:
        _rerank_hint = "url 读取失败"
    logger.warning(f"[{mode}] Reranker 未返回有效分数（服务不可达），"
                   f"回退使用全部 {len(raw_chunks)} 个召回片段（score=0.0，未评分）。"
                   f"Reranker 配置: {_rerank_hint}；"
                   f"请确认 Reranker 服务已启动且地址正确（可用面板「测试后端连接」验证）")
    return [(c, 0.0) for c in raw_chunks]


@app.post("/graph_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))
    score_threshold = arg.retrieval_setting.get("score_threshold", 0.6)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 3)
    batch_size = int(arg.retrieval_setting.get("batch_size", 16))

    pipeline = get_pipeline(arg.knowledge_name)

    prompts_cfg = _config_manager.load_prompts()

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=top_k,
                                                 reranker_top_k=top_k,
                                                 subgraph_depth=subgraph_depth,
                                                 batch_size=batch_size,
                                                 use_text=False,
                                                 entity_extract_prompt=QUERY_ENTITY_EXACT_PROMPT_DEFAULT)

    graph_chunks = [info['content'] for info in sub_graph['chunks']]
    reranker = get_reranker()
    scores = reranker.rerank(arg.query, graph_chunks)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((graph_chunks[idx], score))

    final_contexts = sorted(final_contexts, key=lambda x: x[1], reverse=True)[:top_k]
    # Reranker 不可达时回退使用全部召回片段，避免回答上下文为空
    final_contexts = _fallback_contexts(final_contexts, graph_chunks, scores, "graph_query")
    logger.info(f"---------------raw_chunks:{len(graph_chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([context[0] for context in final_contexts])

    # 使用可能自定义的 RAG Template
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = rag_template.format(context=knowledge_context, question=arg.query)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content={"answer": response, "chunks":final_contexts})


@app.post("/normal_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold, arg.knowledge_name)
    chunks = [doc.page_content for doc in q_docs]
    chunks = list(set(chunks))

    reranker = get_reranker()
    scores = reranker.rerank(arg.query, chunks)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((chunks[idx], score))
    final_contexts = sorted(final_contexts, key=lambda x: x[1], reverse=True)[:top_k]
    # Reranker 不可达时回退使用全部召回片段，避免回答上下文为空
    final_contexts = _fallback_contexts(final_contexts, chunks, scores, "normal_query")
    logger.info(f"---------------raw_chunks:{len(chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([context[0] for context in final_contexts])

    pipeline = get_pipeline(arg.knowledge_name)
    # 使用可能自定义的 RAG Template
    prompts_cfg = _config_manager.load_prompts()
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = rag_template.format(context=knowledge_context, question=arg.query)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content={"answer": response, "chunks":final_contexts})


@app.post("/fusion_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold, arg.knowledge_name)

    pipeline = get_pipeline(arg.knowledge_name)
    prompts_cfg = _config_manager.load_prompts()
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 3)
    batch_size = int(arg.retrieval_setting.get("batch_size", 64))
    use_semantic_triples = bool(arg.retrieval_setting.get("use_semantic_triples", True))

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=top_k,
                                                 reranker_top_k=top_k,
                                                 subgraph_depth=subgraph_depth,
                                                 batch_size=batch_size,
                                                 use_semantic_triples=use_semantic_triples,
                                                 use_text=False,
                                                 entity_extract_prompt=QUERY_ENTITY_EXACT_PROMPT_DEFAULT)

    graph_chunks = [info['content'] for info in sub_graph['chunks']]

    chunks = graph_chunks + [doc.page_content for doc in q_docs]
    chunks = list(set(chunks))

    reranker = get_reranker()
    scores = reranker.rerank(arg.query, chunks)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((chunks[idx], score))

    final_contexts = sorted(final_contexts, key=lambda x: x[1], reverse=True)[:top_k]
    # Reranker 不可达时回退使用全部召回片段，避免回答上下文为空
    final_contexts = _fallback_contexts(final_contexts, chunks, scores, "fusion_query")
    logger.info(f"---------------raw_chunks:{len(chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([ context[0] for context in final_contexts])

    # 使用可能自定义的 RAG Template
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = rag_template.format(context=knowledge_context, question=arg.query)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content={"answer": response, "chunks": final_contexts})

class QueryFileContentParam(BaseModel):
    file_name: str
    knowledge_name: str = "test"

@app.post("/query_file_content")
async def query_file_content(param: QueryFileContentParam):
    logger.info(f"start to query file:{param.file_name}")

    doc_id = 0
    knowledge_db = get_knowledge_db(param.knowledge_name)
    documents = knowledge_db.get_all_documents()
    for doc in documents:
        if doc.document_name == param.file_name:
            doc_id = doc.document_id
            break
    if not doc_id:
        logger.error(f"there is no {param.file_name} in db")
        return JSONResponse(content="query file content failed")

    chunk_store = get_chunk_store(param.knowledge_name)
    chunks = chunk_store.search_by_document_id(doc_id)
    return JSONResponse(content=[{"page_content": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks])

class ListFileParam(BaseModel):
    knowledge_name: str = "test"

@app.post("/list_files")
async def list_files(param: ListFileParam):
    logger.info("start to list all file")
    knowledge_db = get_knowledge_db(param.knowledge_name)
    docs = knowledge_db.get_all_documents()
    files = [doc.document_name for doc in docs]
    return JSONResponse(content=files)


class CheckFilesExistItem(BaseModel):
    filename: str
    size: int  # 字节数


class CheckFilesExistParam(BaseModel):
    knowledge_name: str = "test"
    files: List[CheckFilesExistItem]


@app.post("/check_files_exist")
async def check_files_exist(param: CheckFilesExistParam):
    """检查待上传文件在服务器侧的重复状态（以知识库入库记录为准）。

    供前端在上传前调用，用于展示重复文件提示并让用户确认是否重新处理。
    判定标准：
      - 知识库维度: 按入库文档名（可能为 {stem}.md 或原文件名）查 check_document_exist
      - is_duplicate = db_exists
      - 磁盘同名同大小仅作为信息字段返回（disk_exists/disk_size_match），不参与判定：
        两阶段上传流程中文件在解析阶段已写盘但尚未入库，若按磁盘判定会把
        「刚上传待确认」的文件误报为重复。
    """
    logger.info(f"[/check_files_exist] 收到请求: knowledge_name={param.knowledge_name}, "
                f"file_count={len(param.files)}, "
                f"files={[(f.filename, f.size) for f in param.files]}")
    knowledge_db = get_knowledge_db(param.knowledge_name)
    upload_dir_abs = os.path.abspath(upload_file_dir)
    logger.info(f"[/check_files_exist] upload_file_dir={upload_file_dir}, "
                f"upload_dir_abs={upload_dir_abs}, "
                f"dir_exists={os.path.exists(upload_dir_abs)}")
    results = []
    for item in param.files:
        # 修复中文文件名编码错误（与 upload_file 一致）
        filename = _repair_filename_encoding(os.path.basename(item.filename))
        disk_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, filename)))

        disk_exists = False
        disk_size_match = False
        disk_size_actual = -1
        if disk_path.startswith(upload_dir_abs) and os.path.exists(disk_path):
            disk_exists = True
            disk_size_actual = os.path.getsize(disk_path)
            disk_size_match = (disk_size_actual == item.size)

        # 入库文档名可能与原始文件名不同：多模态解析后为 {stem}.md（pdf/pptx/docx/音频），
        # 图片可能走 md 路径或 ImageLoader 降级（原文件名），txt/md/csv/xlsx/视频为原文件名。
        # 按类型推断候选名逐一查询知识库，避免 db 维度判定失效。
        ext = Path(filename).suffix.lower()
        if ext in MD_INGEST_EXTENSIONS:
            md_candidate = Path(filename).stem + ".md"
            if ext in IMAGE_EXTENSIONS:
                ingest_candidates = [filename, md_candidate]
            else:
                ingest_candidates = [md_candidate]
        else:
            ingest_candidates = [filename]
        db_exists = any(knowledge_db.check_document_exist(c) for c in ingest_candidates)

        # 「相同文件」最终判定：以知识库入库记录为准（磁盘同名文件不视为重复）
        is_duplicate = db_exists

        logger.info(f"[/check_files_exist] file={filename}, "
                    f"upload_size={item.size}, "
                    f"disk_exists={disk_exists}, "
                    f"disk_size_actual={disk_size_actual}, "
                    f"disk_size_match={disk_size_match}, "
                    f"ingest_candidates={ingest_candidates}, "
                    f"db_exists={db_exists}, "
                    f"is_duplicate={is_duplicate}")

        results.append({
            "filename": filename,
            "size": item.size,
            "disk_exists": disk_exists,
            "disk_size_match": disk_size_match,
            "db_exists": db_exists,
            "is_duplicate": is_duplicate,
        })
    return JSONResponse(content={"files": results})



@app.delete("/delete_graph")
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


# ===================== 多知识图谱数据库管理接口（需求2） =====================

class CreateKBParam(BaseModel):
    knowledge_name: str


@app.post("/create_knowledge_base")
async def create_knowledge_base(param: CreateKBParam):
    """创建知识图谱数据库，初始化独立存储与 pipeline。"""
    logger.info(f"create knowledge base: {param.knowledge_name}")
    ks = get_knowledge_store()
    user_id = "knowledge_demo"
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


@app.post("/list_knowledge_bases")
async def list_knowledge_bases():
    """列出当前用户的所有知识图谱数据库。"""
    ks = get_knowledge_store()
    user_id = "knowledge_demo"
    kb_list = ks.get_all_knowledge_info(user_id)
    result = []
    for kb in kb_list:
        try:
            docs = ks.get_all_documents(kb.knowledge_name, user_id)
            doc_count = len(docs)
        except Exception:
            doc_count = 0
        result.append({
            "knowledge_id": kb.knowledge_id,
            "knowledge_name": kb.knowledge_name,
            "create_time": str(kb.create_time) if kb.create_time else "",
            "document_count": doc_count,
        })
    logger.info(f"listed {len(result)} knowledge bases for user {user_id}")
    return JSONResponse(content={"knowledge_bases": result})


@app.delete("/delete_knowledge_base")
async def delete_knowledge_base(knowledge_name: str):
    """删除知识图谱数据库：清理图谱、向量、元数据。"""
    logger.info(f"delete knowledge base: {knowledge_name}")
    ks = get_knowledge_store()
    user_id = "knowledge_demo"
    if not ks.check_knowledge_exist(knowledge_name, user_id):
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"知识库 '{knowledge_name}' 不存在"},
        )
    try:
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
        _pipeline_cache.pop(knowledge_name, None)
        logger.info(f"knowledge base deleted: {knowledge_name}")
    except Exception as e:
        logger.error(f"delete knowledge base failed: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"删除失败: {e}"},
        )
    return JSONResponse(content={"message": "ok", "deleted": knowledge_name})


# ===================== 单文件子知识图谱接口（需求3） =====================

def _safe_filename(file_id: str) -> str:
    """将文件路径/名称转换为安全的文件名（去除路径分隔符与特殊字符）。"""
    base = os.path.basename(file_id)
    name, ext = os.path.splitext(base)
    safe = re.sub(r'[^\w\-]', '_', f"{name}{ext}")
    return safe


def _match_file_in_relations(file_name: str, file_id: str) -> bool:
    """判断子图谱文件名是否匹配 relations 中的 file_id。

    由于 _safe_filename 会将 '.md' 转为 '_md' 等变换，子图谱列表返回的文件名（如
    '人形机器人_md'）与 relations 中原始的 file_id（如 '人形机器人.md'）存在差异。
    此函数同时尝试多种匹配策略：
      1. 精确 basename 匹配
      2. 对 file_id 的 basename 做 _safe_filename 变换后匹配
      3. 对 file_name 做反向猜测（_ → .）后匹配
      4. file_name 作为子串包含在 file_id 中
      5. 同时做 safe 变换后比较（双向标准化兜底）
    """
    file_basename = os.path.basename(file_id)
    fn_safe = _safe_filename(file_name)
    fid_safe = _safe_filename(file_id)
    # 策略1：精确匹配
    if file_name == file_basename:
        return True
    # 策略2：file_id basename 的 safe 版本与 file_name 匹配
    if fid_safe == file_name:
        return True
    # 策略3：file_name 尝试反向还原（最后一个 _ 替换为 .）
    if "_" in file_name:
        parts = file_name.rsplit("_", 1)
        restored = parts[0] + "." + parts[1]
        if restored == file_basename:
            return True
    # 策略4：file_name 作为子串包含在 file_id 中（宽松兜底）
    if file_name in file_id or file_basename.replace(".", "_") == file_name:
        return True
    # 策略5：双方都做 safe 变换后比较（处理中文编码/特殊字符差异）
    if fn_safe == fid_safe:
        return True
    return False


def _match_file_in_graph(file_name: str, file_id_val: str) -> bool:
    """判断文件名是否匹配图谱节点中的 file_id 属性值。

    file_id_val 可能是逗号分隔的多个来源路径，逐个拆分后调用 _match_file_in_relations。
    """
    for fid in file_id_val.split(","):
        fid = fid.strip()
        if not fid:
            continue
        if _match_file_in_relations(file_name, fid):
            return True
    return False


class FileSubgraphParam(BaseModel):
    file_name: str
    knowledge_name: str = "test"


@app.post("/get_file_subgraph")
async def get_file_subgraph(param: FileSubgraphParam):
    """获取指定文件的子知识图谱可视化数据（nodes/links）。

    优先从子图谱文件加载；若文件不存在，回退到主图中按 file_id 属性过滤提取子图。
    """
    logger.info(f"get subgraph for file: {param.file_name}, knowledge: {param.knowledge_name}")
    pipeline = get_pipeline(param.knowledge_name)
    safe_name = _safe_filename(param.file_name)
    subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)
    subgraph_path = os.path.join(subgraph_dir, f"{safe_name}_subgraph.json")

    # 回退1：尝试用原始文件名在 subgraphs 目录中匹配
    if not os.path.exists(subgraph_path):
        if os.path.isdir(subgraph_dir):
            for fname in os.listdir(subgraph_dir):
                if fname.endswith("_subgraph.json"):
                    orig = fname.replace("_subgraph.json", "")
                    if orig == safe_name or param.file_name in orig:
                        subgraph_path = os.path.join(subgraph_dir, fname)
                        break

    # 方案A：从子图谱文件加载
    if os.path.exists(subgraph_path):
        try:
            data = read_graph_file(subgraph_path)
            nodes = [
                {"name": n.get("id", ""), "attributes": {k: v for k, v in n.items() if k != "id"}}
                for n in data.get("nodes", [])
            ]
            links = [
                {"source": l.get("source", ""), "target": l.get("target", ""), "relation": l.get("relation", "")}
                for l in data.get("links", [])
            ]
            logger.info(f"subgraph loaded from file: {subgraph_path}, nodes={len(nodes)}, links={len(links)}")
            return JSONResponse(content={
                "nodes": nodes,
                "links": links,
                "meta": {"file_name": param.file_name, "node_count": len(nodes), "edge_count": len(links)},
            })
        except Exception as e:
            logger.warning(f"子图谱文件读取失败，尝试从主图提取: {e}")

    # 方案B（回退）：从主图中按 file_id 属性过滤提取子图
    logger.info(f"subgraph file not found, extracting from main graph by file_id: {param.file_name}")
    try:
        # 重新加载主图以确保数据最新
        try:
            pipeline._setup_graph()
        except Exception:
            pass

        all_nodes = pipeline.graph.get_nodes()
        all_edges = pipeline.graph.get_edges()

        # 按节点的 file_id 属性过滤（file_id 可能是逗号拼接的多个来源）
        sub_node_names = set()
        sub_nodes = []
        for node_name, node_data in all_nodes:
            if not str(node_name).strip():
                continue
            file_id_val = str(node_data.get("file_id", ""))
            if param.file_name in file_id_val:
                sub_node_names.add(str(node_name))
                sub_nodes.append({"name": str(node_name), "attributes": dict(node_data)})

        # 过滤边：两端节点都在子图中的边
        sub_links = []
        for u, v, edge_data in all_edges:
            if str(u) in sub_node_names and str(v) in sub_node_names:
                sub_links.append({
                    "source": str(u), "target": str(v),
                    "relation": edge_data.get("relation", ""),
                })

        if sub_nodes:
            logger.info(f"subgraph extracted from main graph: nodes={len(sub_nodes)}, links={len(sub_links)}")
            return JSONResponse(content={
                "nodes": sub_nodes,
                "links": sub_links,
                "meta": {"file_name": param.file_name, "node_count": len(sub_nodes), "edge_count": len(sub_links)},
            })
        else:
            return JSONResponse(
                status_code=HTTPStatus.NOT_FOUND,
                content={"error": f"文件 '{param.file_name}' 的子图谱不存在（子图谱文件缺失且主图中未找到对应节点）"},
            )
    except Exception as e:
        logger.error(f"从主图提取子图失败: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"子图谱提取失败: {e}"},
        )


@app.post("/list_subgraphs")
async def list_subgraphs(param: ListFileParam):
    """列出知识库下所有已生成的子知识图谱。

    优先从 subgraphs 目录读取；若目录不存在或为空，回退到主图中按 file_id 统计。
    """
    logger.info(f"list subgraphs for knowledge: {param.knowledge_name}")
    pipeline = get_pipeline(param.knowledge_name)
    subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)

    subgraphs = []
    # 方案A：从子图谱目录读取
    if os.path.isdir(subgraph_dir):
        for fname in sorted(os.listdir(subgraph_dir)):
            if not fname.endswith("_subgraph.json"):
                continue
            orig_name = fname.replace("_subgraph.json", "")
            fpath = os.path.join(subgraph_dir, fname)
            try:
                data = read_graph_file(fpath)
                node_count = len(data.get("nodes", []))
                edge_count = len(data.get("links", []))
            except Exception:
                node_count = 0
                edge_count = 0
            subgraphs.append({
                "file_name": orig_name,
                "node_count": node_count,
                "edge_count": edge_count,
            })

    # 方案B（回退）：从主图中按 file_id 属性统计各文件的节点/边数
    if not subgraphs:
        logger.info("subgraph dir empty, extracting file list from main graph")
        try:
            try:
                pipeline._setup_graph()
            except Exception:
                pass

            all_nodes = pipeline.graph.get_nodes()
            all_edges = pipeline.graph.get_edges()

            # 按文件名分组统计节点
            file_node_count = defaultdict(int)
            file_edge_count = defaultdict(int)
            file_to_nodes = defaultdict(set)

            for node_name, node_data in all_nodes:
                file_id_val = str(node_data.get("file_id", ""))
                if not file_id_val:
                    continue
                # file_id 可能是逗号拼接的多个来源
                for fid in file_id_val.split(","):
                    fid = fid.strip()
                    if fid:
                        basename = os.path.basename(fid)
                        file_node_count[basename] += 1
                        file_to_nodes[basename].add(str(node_name))

            # 统计各文件的边数（两端节点 file_id 包含该文件的边）
            for u, v, edge_data in all_edges:
                u_data = pipeline.graph.get_node_attributes(str(u))
                v_data = pipeline.graph.get_node_attributes(str(v))
                u_files = str(u_data.get("file_id", "")).split(",")
                v_files = str(v_data.get("file_id", "")).split(",")
                all_files = set(f.strip() for f in u_files + v_files if f.strip())
                for fid in all_files:
                    basename = os.path.basename(fid)
                    file_edge_count[basename] += 1

            for fname in sorted(file_node_count.keys()):
                subgraphs.append({
                    "file_name": fname,
                    "node_count": file_node_count[fname],
                    "edge_count": file_edge_count.get(fname, 0),
                })
        except Exception as e:
            logger.error(f"从主图提取子图谱列表失败: {e}")

    logger.info(f"found {len(subgraphs)} subgraphs for {param.knowledge_name}")
    return JSONResponse(content={"subgraphs": subgraphs})


# ===================== 多子知识图谱合并接口（需求4） =====================

class MergeSubgraphsParam(BaseModel):
    source_knowledge_name: str
    file_names: List[str]
    target_knowledge_name: str
    alignment_strategy: str = "exact"
    merged_graph_name: str = "merged_graph"


def _merge_nodelink_into_graph(target_graph: NetworkxGraph, subgraph_data: dict,
                                source_file: str, strategy: str = "exact") -> int:
    """将子图谱的 node-link JSON 数据合并到目标图谱，返回去重实体数。"""
    dedup_count = 0
    node_mapping = {}

    # 合并节点
    for node in subgraph_data.get("nodes", []):
        node_name = node.get("id", "")
        if not node_name or not str(node_name).strip():
            continue
        attrs = {k: v for k, v in node.items() if k != "id"}

        if target_graph.has_node(node_name):
            # 精确匹配命中：节点已存在，融合属性
            dedup_count += 1
            node_mapping[node_name] = node_name
        else:
            # 新节点：添加并设置属性
            target_graph.add_node(node_name, **attrs)
            node_mapping[node_name] = node_name

        # 追加溯源属性（file_id + merged_from）
        target_graph.update_node_attribute(node_name, "file_id", source_file, append=True)
        target_graph.update_node_attribute(node_name, "merged_from", source_file, append=True)

    # 合并边（关系去重）
    for link in subgraph_data.get("links", []):
        src = node_mapping.get(link.get("source", ""), link.get("source", ""))
        tgt = node_mapping.get(link.get("target", ""), link.get("target", ""))
        rel = link.get("relation", "")
        if not src or not tgt or src == tgt:
            continue

        if not target_graph.has_edge(src, tgt):
            target_graph.add_edge(src, tgt, relation=rel)

        # 边级 file_id 溯源
        try:
            target_graph.update_edge_attribute(src, tgt, "file_id", source_file, append=True)
        except Exception as e:
            logger.debug(f"edge file_id update skipped for {src}->{tgt}: {e}")

    return dedup_count


@app.post("/merge_subgraphs")
async def merge_subgraphs(param: MergeSubgraphsParam):
    """合并多个子知识图谱，使用 GraphMerger 原生逻辑进行实体对齐与融合。

    优先加载源知识库的 {graph_name}_relations.json（build_graph 时已保存），
    按 file_id 过滤选中文件的 relations，使用 GraphMerger.merge() 合并到目标图谱。
    若 relations 文件不存在（旧数据），降级到 node-link JSON 合并逻辑。
    """
    logger.info(f"merge subgraphs: {param.file_names} from {param.source_knowledge_name} "
                f"to {param.target_knowledge_name}")
    if len(param.file_names) < 2:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error": "至少选择2个子图谱进行合并"},
        )

    source_pipeline = get_pipeline(param.source_knowledge_name)
    relations_path = os.path.join(source_pipeline.work_dir, f"{source_pipeline.graph_name}_relations.json")

    # 方案A：从 relations JSON 加载 + GraphMerger 合并
    if os.path.exists(relations_path):
        try:
            with open(relations_path, "r", encoding="utf-8") as f:
                all_relations = json.load(f)

            # 按 file_id 过滤出选中文件的 relations
            selected_relations = []
            # 调试：收集所有唯一的 file_id 帮助定位匹配失败原因
            unique_file_ids = set()
            for rel in all_relations:
                fid = str(rel.get("file_id", ""))
                if fid:
                    unique_file_ids.add(os.path.basename(fid))
            logger.info(f"Relations file contains {len(all_relations)} entries, "
                        f"unique file basenames ({len(unique_file_ids)}): {sorted(unique_file_ids)[:10]}")
            logger.info(f"Target file names to match: {param.file_names}")

            for rel in all_relations:
                file_id = str(rel.get("file_id", ""))
                if any(_match_file_in_relations(fn, file_id) for fn in param.file_names):
                    selected_relations.append(rel)

            if not selected_relations:
                logger.warning(f"No matching relations found in relations file for {param.file_names}, "
                               f"falling back to node-link subgraph merge")
            else:
                logger.info(f"Loaded {len(selected_relations)} relations from {relations_path} "
                            f"for {len(param.file_names)} files")

                # 使用 GraphMerger 合并
                target_pipeline = get_pipeline(param.target_knowledge_name)
                from mx_rag.graphrag.graph_merger import GraphMerger
                merger = GraphMerger(target_pipeline.graph)
                merger.merge(selected_relations, language=Lang.CH)
                merger.save_graph(target_pipeline.graph_save_path)

                # 保存合并后的子图谱文件（node-link JSON 供可视化）
                target_subgraph_dir = os.path.join(target_pipeline.work_dir, "subgraphs", target_pipeline.graph_name)
                os.makedirs(target_subgraph_dir, exist_ok=True)
                merged_subgraph_path = os.path.join(target_subgraph_dir, f"{param.merged_graph_name}_subgraph.json")
                target_pipeline.graph.save(merged_subgraph_path)
                logger.info(f"merged graph saved as subgraph: {merged_subgraph_path}")

                # 注册文档记录
                try:
                    ks = get_knowledge_store()
                    if not ks.check_document_exist(param.target_knowledge_name, param.merged_graph_name, "knowledge_demo"):
                        ks.add_doc_info(param.target_knowledge_name, param.merged_graph_name,
                                        merged_subgraph_path, "knowledge_demo")
                        logger.info(f"registered {param.merged_graph_name} document in target knowledge base")
                except Exception as e:
                    logger.warning(f"failed to register merged_graph document: {e}")

                # 重新加载图谱并重建向量索引
                target_pipeline._setup_graph()
                try:
                    target_pipeline.triples_chunks_store.delete(0)
                except Exception as e:
                    logger.debug(f"clear triples chunks store skipped: {e}")
                target_pipeline._init_vector_db(batch_size=8)

                stats = {
                    "merged_node_count": target_pipeline.graph.number_of_nodes(),
                    "merged_edge_count": target_pipeline.graph.number_of_edges(),
                    "source_subgraphs": len(param.file_names),
                    "dedup_entities": 0,
                    "source_files": param.file_names,
                    "target_knowledge_name": param.target_knowledge_name,
                }
                logger.info(f"merge completed via GraphMerger: {stats}")
                return JSONResponse(content={"message": "merge completed", "stats": stats})

        except Exception as e:
            logger.error(f"GraphMerger merge failed, fallback to node-link merge: {e}")

    # 方案B（降级）：从子图谱 node-link JSON 文件合并（兼容旧数据）
    logger.info("relations file not found or merge failed, falling back to node-link merge")
    subgraph_dir = os.path.join(source_pipeline.work_dir, "subgraphs", source_pipeline.graph_name)

    # 加载选中的子图谱
    loaded = []
    for fname in param.file_names:
        safe_name = _safe_filename(fname)
        sub_path = os.path.join(subgraph_dir, f"{safe_name}_subgraph.json")
        if not os.path.exists(sub_path):
            found = False
            if os.path.isdir(subgraph_dir):
                for sf in os.listdir(subgraph_dir):
                    if sf.endswith("_subgraph.json"):
                        orig = sf.replace("_subgraph.json", "")
                        if orig == safe_name or fname in orig or safe_name in orig:
                            sub_path = os.path.join(subgraph_dir, sf)
                            found = True
                            break
            if not found:
                return JSONResponse(
                    status_code=HTTPStatus.NOT_FOUND,
                    content={"error": f"子图谱不存在: {fname}"},
                )
        try:
            data = read_graph_file(sub_path)
            loaded.append((fname, data))
        except Exception as e:
            return JSONResponse(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                content={"error": f"子图谱读取失败: {fname} - {e}"},
            )

    # 使用 node-link 合并（降级逻辑，与原实现一致）
    merged_graph = NetworkxGraph(is_digraph=True)
    total_dedup = 0
    for fname, graph_data in loaded:
        dedup = _merge_nodelink_into_graph(merged_graph, graph_data, fname, param.alignment_strategy)
        total_dedup += dedup
        logger.info(f"merged subgraph {fname}: dedup={dedup}, "
                    f"total nodes={merged_graph.number_of_nodes()}, "
                    f"edges={merged_graph.number_of_edges()}")

    target_pipeline = get_pipeline(param.target_knowledge_name)
    try:
        merged_graph.save(target_pipeline.graph_save_path)
        target_subgraph_dir = os.path.join(target_pipeline.work_dir, "subgraphs", target_pipeline.graph_name)
        os.makedirs(target_subgraph_dir, exist_ok=True)
        merged_subgraph_path = os.path.join(target_subgraph_dir, f"{param.merged_graph_name}_subgraph.json")
        merged_graph.save(merged_subgraph_path)
        logger.info(f"merged graph saved as subgraph: {merged_subgraph_path}")
        try:
            ks = get_knowledge_store()
            if not ks.check_document_exist(param.target_knowledge_name, param.merged_graph_name, "knowledge_demo"):
                ks.add_doc_info(param.target_knowledge_name, param.merged_graph_name,
                                merged_subgraph_path, "knowledge_demo")
        except Exception as e:
            logger.warning(f"failed to register merged_graph document: {e}")
        target_pipeline._setup_graph()
        try:
            target_pipeline.triples_chunks_store.delete(0)
        except Exception as e:
            logger.debug(f"clear triples chunks store skipped: {e}")
        target_pipeline._init_vector_db(batch_size=8)
    except Exception as e:
        logger.error(f"save merged graph failed: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"合并图谱保存失败: {e}"},
        )

    stats = {
        "merged_node_count": merged_graph.number_of_nodes(),
        "merged_edge_count": merged_graph.number_of_edges(),
        "source_subgraphs": len(loaded),
        "dedup_entities": total_dedup,
        "source_files": param.file_names,
        "target_knowledge_name": param.target_knowledge_name,
    }
    logger.info(f"merge completed (fallback): {stats}")
    return JSONResponse(content={"message": "merge completed", "stats": stats})


# ==================== 运行时配置管理接口 ====================

class UpdateConfigParam(BaseModel):
    section: str
    data: Any


class ImportConfigParam(BaseModel):
    config: Dict[str, Any]


@app.post("/get_config")
async def get_config():
    """获取当前运行时服务配置（LLM/Reranker/Embedding/Multimodal/Video）。"""
    cfg = _config_manager.load_runtime_config()
    return JSONResponse(content=cfg)


@app.post("/update_config")
async def update_config(param: UpdateConfigParam):
    """更新指定 section 的运行时配置，校验后持久化并热生效。"""
    valid_sections = {"app", "llm", "reranker", "embedding", "multimodal", "video", "audio", "query_llm"}
    if param.section not in valid_sections:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error": f"无效的 section: {param.section}，可选: {sorted(valid_sections)}"},
        )
    try:
        # 与当前配置合并后再保存（前端可能只发送部分字段）
        current = _config_manager.load_runtime_config()
        old_value = deepcopy(current.get(param.section))
        if isinstance(param.data, dict) and isinstance(current.get(param.section), dict):
            merged = deepcopy(current[param.section])
            _config_manager._deep_merge(merged, param.data)
        elif isinstance(param.data, list) and isinstance(current.get(param.section), list):
            merged = param.data  # 列表类型直接替换（LLM实例列表、视频服务列表）
        else:
            merged = param.data
        updated = _config_manager.save_runtime_config(param.section, merged)
        # 热更新：清缓存使下次请求使用新配置
        _pipeline_cache.clear()
        logger.info(f"[配置变更] update_config section={param.section}")
        logger.info(f"[配置变更] 请求内容: {json.dumps(param.data, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改前: {json.dumps(old_value, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改后: {json.dumps(merged, ensure_ascii=False)}")
        logger.info(f"Runtime config updated: section={param.section}, pipeline cache cleared")
        return JSONResponse(content={"message": "ok", "updated_fields": [param.section]})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@app.post("/reset_config")
async def reset_config(section: Optional[str] = None):
    """恢复运行时配置默认值。section=None 表示全部恢复。"""
    try:
        updated = _config_manager.reset_runtime_config(section)
        _pipeline_cache.clear()
        return JSONResponse(content={"message": "ok", "reset": section or "all"})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@app.post("/export_config")
async def export_config():
    """导出完整配置：运行时服务配置 + 文档切分配置 + 自定义 Prompt。"""
    cfg = _config_manager.load_runtime_config()
    cfg["splitters"] = _config_manager.load_chunk_config()
    cfg["prompts"] = _config_manager.load_prompts()
    return JSONResponse(content=cfg)


@app.post("/import_config")
async def import_config(param: ImportConfigParam):
    """导入完整配置文件。

    兼容旧版仅包含运行时服务配置的 ragsdk_config.json；新版额外支持
    splitters/chunk_config 与 prompts/prompt_config。
    """
    valid_runtime_sections = {"app", "llm", "reranker", "embedding", "multimodal", "video", "audio", "query_llm"}
    imported = []
    warnings = []
    try:
        cfg = param.config
        for section in valid_runtime_sections:
            if section in cfg:
                _config_manager.save_runtime_config(section, cfg[section])
                imported.append(section)

        chunk_cfg = cfg.get("splitters", cfg.get("chunk_config"))
        if chunk_cfg is not None:
            _config_manager.save_chunk_config(chunk_cfg)
            imported.append("splitters")

        prompts_cfg = cfg.get("prompts", cfg.get("prompt_config"))
        if prompts_cfg is not None:
            _, prompt_warnings = _config_manager.save_prompts(prompts_cfg)
            warnings.extend(prompt_warnings)
            imported.append("prompts")

        if not imported:
            return JSONResponse(
                status_code=HTTPStatus.BAD_REQUEST,
                content={"error": "未识别到可导入的配置项"},
            )

        _pipeline_cache.clear()
        logger.info(f"[配置变更] import_config imported={imported}")
        return JSONResponse(content={"message": "ok", "imported": imported, "warnings": warnings})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


# ==================== 切分配置管理接口 ====================

@app.post("/get_chunk_config")
async def get_chunk_config():
    """获取当前文档切分参数配置。"""
    cfg = _config_manager.load_chunk_config()
    return JSONResponse(content={"splitters": cfg})


class UpdateChunkConfigParam(BaseModel):
    splitters: Dict[str, Any]


@app.post("/update_chunk_config")
async def update_chunk_config(param: UpdateChunkConfigParam):
    """更新文档切分参数配置。"""
    try:
        old_cfg = _config_manager.load_chunk_config()
        _config_manager.save_chunk_config(param.splitters)
        logger.info(f"[配置变更] update_chunk_config")
        logger.info(f"[配置变更] 请求内容: {json.dumps(param.splitters, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改前: {json.dumps(old_cfg, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改后: {json.dumps(_config_manager.load_chunk_config(), ensure_ascii=False)}")
        return JSONResponse(content={"message": "ok"})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@app.post("/reset_chunk_config")
async def reset_chunk_config():
    """恢复文档切分参数默认值。"""
    _config_manager.reset_chunk_config()
    return JSONResponse(content={"message": "ok"})


# ==================== 自定义 Prompt 管理接口 ====================

@app.post("/get_prompts")
async def get_prompts():
    """获取当前自定义 Prompt 配置（含默认值）。"""
    prompts = _config_manager.load_prompts()
    return JSONResponse(content=prompts)


class UpdatePromptsParam(BaseModel):
    extraction: Optional[Dict[str, str]] = None
    retrieval: Optional[Dict[str, str]] = None


@app.post("/update_prompts")
async def update_prompts(param: UpdatePromptsParam):
    """更新自定义 Prompt 配置。返回 warnings 列表提示缺失必要变量的字段。"""
    data = {}
    if param.extraction:
        data["extraction"] = param.extraction
    if param.retrieval:
        data["retrieval"] = param.retrieval
    if not data:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST,
                           content={"error": "至少提供 extraction 或 retrieval 中的一个"})
    try:
        old_prompts = _config_manager.load_prompts()
        updated, warnings = _config_manager.save_prompts(data)
        logger.info(f"[配置变更] update_prompts")
        logger.info(f"[配置变更] 请求内容: {json.dumps(data, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改前: {json.dumps(old_prompts, ensure_ascii=False)}")
        logger.info(f"[配置变更] 修改后: {json.dumps(updated, ensure_ascii=False)}")
        if warnings:
            logger.info(f"[配置变更] 提示: {warnings}")
        return JSONResponse(content={"message": "ok", "warnings": warnings})
    except ValueError as e:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST, content={"error": str(e)})


@app.post("/reset_prompts")
async def reset_prompts():
    """恢复自定义 Prompt 默认值。"""
    _config_manager.reset_prompts()
    return JSONResponse(content={"message": "ok"})


# ==================== 文件/子图谱删除接口 ====================

def _remove_file_from_graph(pipeline, file_name: str) -> int:
    """从图谱中移除指定文件关联的所有节点。边会由 NetworkX 级联删除。

    Args:
        pipeline: GraphRAGPipeline 实例
        file_name: 要移除的文件名（basename，可能经过 _safe_filename 变换）

    Returns:
        移除的节点数
    """
    nodes_to_remove = []
    for node_name, node_data in pipeline.graph.get_nodes():
        file_id_val = str(node_data.get("file_id", ""))
        if _match_file_in_graph(file_name, file_id_val):
            nodes_to_remove.append(str(node_name))

    for node in nodes_to_remove:
        try:
            pipeline.graph.remove_node(node)
        except Exception as e:
            logger.warning(f"Failed to remove node '{node}': {e}")

    logger.info(f"Removed {len(nodes_to_remove)} nodes for file: {file_name}")
    return len(nodes_to_remove)


@app.delete("/delete_file")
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


class DeleteSubgraphParam(BaseModel):
    knowledge_name: str
    file_names: List[str]


@app.post("/delete_subgraph")
async def delete_subgraph(param: DeleteSubgraphParam):
    """从合并知识图谱中移除一个或多个子图谱的节点和边。

    操作后自动保存图谱并重建向量索引。
    """
    logger.info(f"delete subgraphs: {param.file_names} from {param.knowledge_name}")
    pipeline = get_pipeline(param.knowledge_name)
    try:
        pipeline._setup_graph()
    except Exception as e:
        logger.warning(f"_setup_graph failed (may be normal for new graph): {e}")

    total_removed = 0
    subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)
    for fname in param.file_names:
        total_removed += _remove_file_from_graph(pipeline, fname)
        # 删除子图谱文件（*_subgraph.json），防止 list_subgraphs 重新列出
        safe_name = _safe_filename(fname)
        for suffix in ["_subgraph.json"]:
            sp = os.path.join(subgraph_dir, f"{safe_name}{suffix}")
            if os.path.exists(sp):
                os.remove(sp)
                logger.info(f"Deleted subgraph file: {sp}")
        # 从 KnowledgeDB 中删除对应文档记录
        # fname 可能是 safe 名称（如 test222_md），需要尝试匹配原始文档名
        try:
            knowledge_db = get_knowledge_db(param.knowledge_name)
            # 先尝试直接删除
            knowledge_db.delete_file(fname)
        except Exception:
            pass  # 直接删除失败，尝试模糊匹配
        try:
            # 遍历所有文档，用 _safe_filename 匹配 safe 名称
            for doc in knowledge_db.get_all_documents():
                if _safe_filename(doc.document_name) == fname:
                    knowledge_db.delete_file(doc.document_name)
                    logger.info(f"Deleted knowledge doc via safe-name match: {doc.document_name} -> {fname}")
                    break
        except Exception as e:
            logger.warning(f"Failed to delete knowledge doc for {fname}: {e}")

    # 重新保存图谱
    pipeline.graph.save(pipeline.graph_save_path)

    # 重建向量索引（图谱非空时才执行，空图谱跳过避免 _init_vector_db 零文档崩溃）
    remaining_nodes = pipeline.graph.number_of_nodes()
    remaining_edges = pipeline.graph.number_of_edges()
    if remaining_nodes > 0:
        try:
            pipeline.triples_chunks_store.delete(0)
        except Exception as e:
            logger.debug(f"clear triples chunks store skipped: {e}")
        pipeline._init_vector_db(batch_size=8)
    else:
        logger.info("Graph is empty after deletion, skipping vector index rebuild")
    logger.info(f"subgraph deletion completed: removed {total_removed} nodes, "
                f"remaining: {remaining_nodes} nodes / {remaining_edges} edges")

    return JSONResponse(content={
        "message": "ok",
        "removed_count": len(param.file_names),
        "remaining_stats": {"nodes": remaining_nodes, "edges": remaining_edges},
    })


# ==================== 合并图谱中子图谱摘除接口 ====================

def _remove_file_from_merged_graph(pipeline, file_name: str):
    """从（合并）主图谱中摘除指定文件关联的节点与边，保留其它文件的共享实体。

    与 _remove_file_from_graph（按文件整体删除节点）不同：
    - 仅从节点/边的 file_id 逗号串中摘除目标 file_id，共享实体（多文件共有）保留；
    - 摘空（仅属于该文件）的节点/边才被删除；
    - 不删除子图谱文件、知识库文档记录与磁盘文件（保留原文件与其子图谱）。

    Returns:
        (removed_nodes, removed_edges)
    """
    removed_edges = 0
    # 1. 边：从 file_id 串中摘除目标；摘空则删边
    for u, v, data in pipeline.graph.get_edges():
        fid_val = str(data.get("file_id", ""))
        fid_parts = [f.strip() for f in fid_val.split(",") if f.strip()]
        if not fid_parts:
            continue
        remaining = [f for f in fid_parts if not _match_file_in_relations(file_name, f)]
        if len(remaining) == len(fid_parts):
            continue  # 与该文件无关
        if not remaining:
            pipeline.graph.remove_edge(u, v)
            removed_edges += 1
        else:
            pipeline.graph.edit_edge(u, v, "file_id", "", ",".join(remaining))

    # 2. 节点：从 file_id 串中摘除目标；摘空则删除（NetworkX 级联删边）
    removed_nodes = 0
    nodes_to_remove = []
    for node, data in pipeline.graph.get_nodes():
        fid_val = str(data.get("file_id", ""))
        fid_parts = [f.strip() for f in fid_val.split(",") if f.strip()]
        if not fid_parts:
            continue
        remaining = [f for f in fid_parts if not _match_file_in_relations(file_name, f)]
        if len(remaining) == len(fid_parts):
            continue  # 与该文件无关
        if not remaining:
            nodes_to_remove.append(str(node))
        else:
            pipeline.graph.update_node_attribute(str(node), "file_id", ",".join(remaining))

    for node in nodes_to_remove:
        try:
            # 节点删除会级联删除其关联边，一并计入 removed_edges（端点已消失的边无法在步骤3再统计）
            removed_edges += pipeline.graph.in_degree(node) + pipeline.graph.out_degree(node)
            pipeline.graph.remove_node(node)
            removed_nodes += 1
        except Exception as e:
            logger.warning(f"Failed to remove node '{node}': {e}")

    # 3. 清理悬挂边（端点已被删除的残留边，避免图结构损坏）
    for u, v, _data in list(pipeline.graph.get_edges()):
        if not pipeline.graph.has_node(u) or not pipeline.graph.has_node(v):
            try:
                pipeline.graph.remove_edge(u, v)
                removed_edges += 1
            except Exception:
                pass

    # 4. 清理删除边后产生的孤立节点（无入度出度）
    for node, _data in list(pipeline.graph.get_nodes()):
        try:
            if pipeline.graph.in_degree(node) == 0 and pipeline.graph.out_degree(node) == 0:
                pipeline.graph.remove_node(node)
                removed_nodes += 1
        except Exception as e:
            logger.warning(f"Failed to remove orphan node '{node}': {e}")

    logger.info(f"Removed {removed_nodes} nodes / {removed_edges} edges for file: {file_name} "
                f"(merged graph partial removal)")
    return removed_nodes, removed_edges


class DeleteMergedSubgraphParam(BaseModel):
    knowledge_name: str
    file_name: str
    merged_graph_name: Optional[str] = None


@app.post("/delete_merged_subgraph")
async def delete_merged_subgraph(param: DeleteMergedSubgraphParam):
    """从合并图谱中摘除某个子图谱（按 file_id/文件名），保留原文件与其子图谱。

    仅修改合并主图：从节点/边的 file_id 属性中摘除目标文件，共享实体保留，
    仅属于该文件的节点/边被删除。不删除知识库文档记录、子图谱文件与磁盘文件。
    若指定 merged_graph_name，删除后同步刷新该合并图谱的副本快照文件
    （subgraphs/{merged_graph_name}_subgraph.json），避免可视化展示残留已删数据。
    操作后自动保存图谱并重建向量索引。
    """
    logger.info(f"delete merged subgraph: {param.file_name} from {param.knowledge_name}, "
                f"merged_graph={param.merged_graph_name}")
    pipeline = get_pipeline(param.knowledge_name)
    try:
        pipeline._setup_graph()
    except Exception as e:
        logger.warning(f"_setup_graph failed (may be normal for new graph): {e}")

    removed_nodes, removed_edges = _remove_file_from_merged_graph(pipeline, param.file_name)

    pipeline.graph.save(pipeline.graph_save_path)

    # 同步刷新合并图谱副本快照（若指定且存在），保证可视化展示与主图一致
    if param.merged_graph_name:
        snapshot_path = os.path.join(
            pipeline.work_dir, "subgraphs", pipeline.graph_name,
            f"{param.merged_graph_name}_subgraph.json",
        )
        if os.path.exists(snapshot_path):
            try:
                pipeline.graph.save(snapshot_path)
                logger.info(f"merged graph snapshot refreshed: {snapshot_path}")
            except Exception as e:
                logger.warning(f"failed to refresh merged graph snapshot: {e}")

    # 重建向量索引（图谱非空时才执行）
    remaining_nodes = pipeline.graph.number_of_nodes()
    remaining_edges = pipeline.graph.number_of_edges()
    if remaining_nodes > 0:
        try:
            pipeline.triples_chunks_store.delete(0)
        except Exception as e:
            logger.debug(f"clear triples chunks store skipped: {e}")
        pipeline._init_vector_db(batch_size=8)
    else:
        logger.info("Graph is empty after merged-subgraph removal, skipping vector index rebuild")

    logger.info(f"merged subgraph removal completed: removed {removed_nodes} nodes / "
                f"{removed_edges} edges, remaining: {remaining_nodes} nodes / {remaining_edges} edges")
    return JSONResponse(content={
        "message": "ok",
        "removed_nodes": removed_nodes,
        "removed_edges": removed_edges,
        "remaining_stats": {"nodes": remaining_nodes, "edges": remaining_edges},
    })


class ListMergedGraphsParam(BaseModel):
    knowledge_name: str = "test"


@app.post("/list_merged_graphs")
async def list_merged_graphs(param: ListMergedGraphsParam):
    """列出知识库中的合并图谱，供「从合并图谱中删除子图谱」选择目标图谱。

    双重判定（兼容历史数据与文档注册失败的场景）：
    1. 文档记录：document_file_path 指向 subgraphs 目录下的 *_subgraph.json
       （普通文件的文档路径指向上传磁盘目录）→ 判定为合并图谱；
    2. 目录回退兜底：扫描 subgraphs 目录下所有 *_subgraph.json，文件名与
       已入库文档（含 safe 变换）均不匹配的，视为合并图谱（如文档注册失败的历史数据）。
    """
    merged_graphs = []
    seen = set()

    # 判定1：文档记录
    try:
        knowledge_db = get_knowledge_db(param.knowledge_name)
        docs = knowledge_db.get_all_documents()
        logger.info(f"[list_merged_graphs] {param.knowledge_name} 共 {len(docs)} 条文档记录")
        for doc in docs:
            fp = str(getattr(doc, "document_file_path", "") or "").replace("\\", "/")
            if fp.endswith("_subgraph.json") and "/subgraphs/" in fp:
                merged_graphs.append({"name": doc.document_name})
                seen.add(doc.document_name)
    except Exception as e:
        logger.warning(f"list merged graphs (doc records) failed for {param.knowledge_name}: {e}")

    # 判定2：subgraphs 目录扫描兜底（兼容文档注册失败/历史数据）
    try:
        pipeline = get_pipeline(param.knowledge_name)
        subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)
        if os.path.isdir(subgraph_dir):
            # 收集已入库文档名（用于排除普通子图谱）
            known_doc_names = set()
            try:
                knowledge_db = get_knowledge_db(param.knowledge_name)
                known_doc_names = {getattr(d, "document_name", "")
                                   for d in knowledge_db.get_all_documents() if getattr(d, "document_name", "")}
            except Exception as e:
                logger.warning(f"list merged graphs: load doc names failed: {e}")
            for fname in sorted(os.listdir(subgraph_dir)):
                if not fname.endswith("_subgraph.json"):
                    continue
                name = fname[: -len("_subgraph.json")]
                if name in seen:
                    continue
                # 与普通入库文档匹配（含 _safe_filename 变换）→ 普通子图谱，跳过
                if any(_match_file_in_relations(name, docn) for docn in known_doc_names):
                    continue
                merged_graphs.append({"name": name})
                seen.add(name)
            logger.info(f"[list_merged_graphs] subgraphs 目录扫描: 共 {len(seen)} 个识别为合并图谱")
    except Exception as e:
        logger.warning(f"list merged graphs (dir scan) failed for {param.knowledge_name}: {e}")

    logger.info(f"list merged graphs for {param.knowledge_name}: "
                f"{len(merged_graphs)} found: {[m['name'] for m in merged_graphs]}")
    return JSONResponse(content={"merged_graphs": merged_graphs})


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8039)
