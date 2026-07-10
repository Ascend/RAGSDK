import json
import os
import shutil
import asyncio
from dataclasses import dataclass, field

from paddle.base import libpaddle
import uvicorn
import httpx
from http import HTTPStatus
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from starlette.responses import JSONResponse
from pymilvus import MilvusClient

from mx_rag.document.splitter import MarkdownTextSplitter
from mx_rag.knowledge import KnowledgeStore, KnowledgeDB
from mx_rag.retrievers import FullTextRetriever, Retriever
from mx_rag.storage.vectorstore import OpenGaussDB, SearchMode
from sqlalchemy import URL, create_engine

from mx_rag.embedding.service import TEIEmbedding
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from mx_rag.document import LoaderMng
from mx_rag.reranker.service import TEIReranker
from mx_rag.utils import ClientParam
from mx_rag.llm import LLMParameterConfig, Text2TextLLM
from mx_rag.graphrag import GraphRAGPipeline
from mx_rag.graphrag.multimodal import MultimodalPrepare, MultimodalConfig
from mx_rag.utils import Lang
from mx_rag.document.loader import DocxLoader, PdfLoader, ExcelLoader, PowerPointLoader, MarkdownLoader, ImageLoader
from mx_rag.storage.document_store import MilvusDocstore
from mx_rag.storage.vectorstore import MilvusDB

import sys

sys.tracebacklimit = 1000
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
CONFIG = {
    "token": "12345678",
    "llm": {
        "base_url": "http://192.168.9.146:2025/v1/chat/completions",
        "model_name": "Llama3-8B-Chinese-Chat",
        "max_tokens": 8192,
        "temperature": 0.01,
        "top_p": 0.9,
        "timeout": 180
    },
    "reranker": {"url": "http://192.168.9.146:9124/v1/rerank", "model_name": "bge-reranker-large"},
    "embedding": {"url": "http://192.168.9.146:9123/v1/embeddings", "model_name": "bge-large-zh-v1.5"},
    "opengauss": {
        "username": "gaussdb",
        "password": "Huawei@123",
        "host": "192.168.9.146",
        "port": "8888",
        "database": "postgres"
    },
    "milvus": {
        "url": "./data/milvus.db"
    },
    "work_dir": "./data",
    "graph_name": "dify_graph",
    "multimodal": {
        "enabled": True,
        "parser_server": "http://192.168.9.146:8382",
        "vlm_servers": [["http://192.168.9.146:9999/v1/chat/completions"]],
        "vlm_model_name": "qwen2.5-vl-7b-instruct",
        "output_folder": "./multimodal_output",
        "merge_type": "replace",
    },
    # ── 新增：视频处理服务配置（与 multimodal 平级，配置驱动）──
    "video": {
        "enabled": True,
        "service_url": "http://192.168.9.144:8001",
        "base_timeout": 300,
        "per_mb_timeout": 0.5,
        "max_timeout": 3600,
        "max_retries": 2,
        "retry_delay": 5.0,
        "segment_interval": 2.0,
        "sample_fps": 1.0,
        "concurrency": 3,
        # 路径映射：本地上传路径 → 视频服务可访问路径
        # 部署现状：ragsdk 在 146，上传目录 /home/data/files；视频服务在 144，
        # 同一共享存储在 144 侧挂载为 /home/yym（与 curl 实测一致）。
        # 前提：146 的 /home/data/files 与 144 的 /home/yym 必须是同一共享存储，
        # 否则文件不会出现在 144 侧，path_mapping 仅改写路径字符串无法搬运文件。
        # 若两端路径一致，local_prefix 与 remote_prefix 设为相同值即可。
        "path_mapping": {
            "local_prefix": "/home/data/files",
            "remote_prefix": "/home/yym",
        },
    },
}


query_entity_exact_prompt = """
## 目标
请从以下文本中提取所有重要实体信息，并严格遵守以下规则：

## 要求
1. 实体必须为名词，不能使用代词，尽量简洁，通常为中文词语，包含两个及以上中文字符；  
2. 如果存在多个实体，实体与实体之间用逗号隔开；
## 待分析文本

"""

TEXT_RAG_TEMPLATE = """You are an assistant for question-answering tasks. 
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
        Use three sentences maximum and keep the answer as concise and accurate as possible.
        Do NOT repeat the question or output any other words.
        Context: {context} 
        Question: {question} 
        Answer:
"""

# --------------------------- API ---------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 获取向量模型对象
def get_embedding():
    # 初始化embedding客户端对象
    return TEIEmbedding(url=CONFIG["embedding"]["url"], client_param=ClientParam(use_http=True),
                        token=CONFIG["token"], model_name=CONFIG["embedding"]["model_name"])

# 获取向量模型对象
def get_embedding_dim():
    # 初始化embedding客户端对象
    emb = get_embedding()
    return len(emb.embed_query("The capital of China is Beijing."))

# 获取排序模型对象
def get_reranker():
    # 初始化embedding客户端对象
    return TEIReranker(url=CONFIG["reranker"]["url"], client_param=ClientParam(use_http=True),
                        token=CONFIG["token"], model_name=CONFIG["reranker"]["model_name"])

def get_opengauss_vector(collection_name):
    dim = get_embedding_dim()
    url = URL.create(
        "opengauss+psycopg2",
        **CONFIG["opengauss"]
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
    milvus_client = MilvusClient(CONFIG["milvus"]["url"])
    dim = get_embedding_dim()
    vector_store = MilvusDB.create(
        client=milvus_client,
        x_dim=dim,
        collection_name=collection_name
    )
    return vector_store


def get_chunk_store(knowledge_name: str):
    milvus_client = MilvusClient(CONFIG["milvus"]["url"])
    return MilvusDocstore(milvus_client, collection_name=f"{knowledge_name}_chunk")

def get_chunk_vector_store(knowledge_name: str):
    return get_milvus_vector(f"{knowledge_name}_chunk_vector")

def get_graph_triples_chunks_store(knowledge_name: str):
    milvus_client = MilvusClient(CONFIG["milvus"]["url"])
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
    # 注册文档加载器，可以使用mxrag提供的，也可以使用langchain提供的，同时也可实现langchain_community.document_loaders.base.BaseLoader
    # 接口类自定义实现文档解析功能
    loader_mng.register_loader(loader_class=TextLoader, file_types=[".txt"])
    loader_mng.register_loader(loader_class=MarkdownLoader, file_types=[".md"])
    loader_mng.register_loader(loader_class=DocxLoader, file_types=[".docx"])
    loader_mng.register_loader(loader_class=ExcelLoader, file_types=[".xlsx", ".xls"])
    loader_mng.register_loader(loader_class=PdfLoader, file_types=[".pdf"])
    loader_mng.register_loader(loader_class=PowerPointLoader, file_types=[".pptx"])
    # 图片 Loader（VLM 解析失败时的降级路径，以 base64 形式存储原图）
    loader_mng.register_loader(loader_class=ImageLoader, file_types=[".jpg", ".jpeg", ".png"])

    # 注册文档切分器，可自定义实现langchain_text_splitters.base.TextSplitter基类对文档进行切分
    loader_mng.register_splitter(splitter_class=CharacterTextSplitter,
                                 file_types=[".docx", ".txt", ".pdf", ".xlsx", ".xls", ".pptx"],
                                 splitter_params={"separator": r"(?<=[.?!。！？])\s*",  # 正向零宽断言，匹配标点符号后的位置
                                                    "chunk_size": 50,  # 每个块的最大大小
                                                    "chunk_overlap": 0,  # 块之间的重叠部分
                                                    "length_function": len,  # 使用len函数计算长度
                                                    "is_separator_regex": True  # 分隔符是正则表达式
                                                  }
                                 )
    loader_mng.register_splitter(splitter_class=MarkdownTextSplitter,
                                 file_types=[".md"],
                                 splitter_params={
                                                    "chunk_size": 200,  # 每个块的最大大小
                                                    "chunk_overlap": 50,  # 块之间的重叠部分
                                                  }
                                 )

    return loader_mng


# 获取知识库对象
def get_knowledge_db(knowledge_name: str):
    chunk_store = get_chunk_store(knowledge_name)
    vector_store = get_chunk_vector_store(knowledge_name)
    knowledge_store = KnowledgeStore(db_path=os.path.join(CONFIG['work_dir'],"knowledge_store_sql.db"))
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


# --------------------------- Pipeline 工厂（按知识库缓存） ---------------------------
# 缓存：knowledge_name -> GraphRAGPipeline 实例
_pipeline_cache: Dict[str, "GraphRAGPipeline"] = {}


def init_global_pipeline(knowledge_name: str):
    # LLM
    llm = Text2TextLLM(
        base_url=CONFIG["llm"]["base_url"],
        model_name=CONFIG["llm"]["model_name"],
        llm_config=LLMParameterConfig(
            max_tokens=CONFIG["llm"]["max_tokens"],
            temperature=CONFIG["llm"]["temperature"],
            top_p=CONFIG["llm"]["top_p"]
        ),
        client_param=ClientParam(timeout=CONFIG["llm"]["timeout"], use_http=True),
        token=CONFIG["token"]
    )
    # 模型
    # rerank_model = get_reranker()
    embedding_model = get_embedding()
    if not os.path.lexists(CONFIG["work_dir"]):
        os.makedirs(CONFIG["work_dir"])
    # Pipeline
    pipeline = GraphRAGPipeline(
        os.path.abspath(CONFIG["work_dir"]), llm, embedding_model, get_embedding_dim(),
        # rerank_model=rerank_model,
        graph_name=CONFIG["graph_name"],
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
def retrieve_similarity_docs(query, top_k, score_threshold, knowledge_name: str):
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
    dense_res = dense_retriever.invoke(query)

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
    """从 CONFIG 读取多模态配置，创建 MultimodalConfig 实例"""
    mm_cfg = CONFIG["multimodal"]
    output_folder = mm_cfg.get("output_folder")
    # SecDirCheck 要求 output_folder 必须为绝对路径，将相对路径转换为绝对路径
    if output_folder and not os.path.isabs(output_folder):
        output_folder = os.path.abspath(output_folder)
    # MultimodalConfig 仅在 output_folder 为空时创建默认目录，自定义路径需预先创建
    # 否则 SecDirCheck 会因目录不存在抛出 PathNotDirException
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    return MultimodalConfig(
        parser_server=mm_cfg["parser_server"],
        vlm_servers=mm_cfg["vlm_servers"],
        vlm_model_name=mm_cfg["vlm_model_name"],
        output_folder=output_folder,
        merge_type=mm_cfg.get("merge_type", "replace"),
    )


def _check_multimodal_needed(file_path):
    """判断文件是否需要多模态解析（支持 .pdf、.pptx、.docx、.xlsx、图片及视频格式）"""
    if not CONFIG.get("multimodal", {}).get("enabled", False):
        return False
    multimodal_exts = {
        ".pdf", ".pptx", ".docx", ".xlsx",
        ".jpg", ".jpeg", ".png",
        ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    }
    file_ext = Path(file_path).suffix.lower()
    return file_ext in multimodal_exts


# 图片文件扩展名集合，用于区分图片分支与文档分支
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# 视频文件扩展名集合，用于区分视频分支与文档/图片分支
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}


def _is_image_file(file_path):
    """判断文件是否为独立图片文件（非文档中嵌入的图片）"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in IMAGE_EXTENSIONS


async def _process_image_to_md(file_path):
    """对单张图片执行 VLM 多轮推理生成精确描述，并写入 .md 文件供后续切分入库流程使用。

    流程：
      1. 调用 VLMInferenceEngine 对图片执行多轮推理（init_prompt → fine_prompt）
      2. 清洗描述文本（合并换行为空格），确保 ![](描述) 格式在单行内
      3. 写入与图片同名的 .md 文件（md_splitter 已支持该格式作为 image_caption 受保护块）
    返回：生成的 .md 文件路径；失败时返回 None
    """
    try:
        multimodal_config = _get_multimodal_config()
        # 延迟导入，避免服务启动时即加载多模态依赖
        from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine
        from mx_rag.graphrag.prompts.multimodal_prompt import (
            MULTIMODAL_INIT_PROMPT_CN,
            MULTIMODAL_FINE_PROMPT_CN,
        )

        engine = VLMInferenceEngine(multimodal_config)
        loop_count = len(multimodal_config.vlm_servers)

        # 第1轮：init_prompt 生成初步描述
        batch = [[MULTIMODAL_INIT_PROMPT_CN, file_path]]
        descriptions = await engine.run(batch, idx=0)
        text = descriptions[0] if descriptions else ""

        # 第2~N轮：基于上一轮结果用 fine_prompt 精炼
        for i in range(1, loop_count):
            fine_batch = [[text + MULTIMODAL_FINE_PROMPT_CN, file_path]]
            fine_results = await engine.run(fine_batch, idx=i)
            if fine_results and fine_results[0]:
                text = fine_results[0]

        if not text:
            logger.warning(f"VLM produced empty description for image: {file_path}")
            return None

        # 清洗描述文本：将换行符替换为空格，确保 ![](描述) 在单行内
        # md_splitter 的 _try_image 已支持跨行匹配，但单行格式更可靠
        cleaned_text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()
        # 合并连续空格
        while "  " in cleaned_text:
            cleaned_text = cleaned_text.replace("  ", " ")

        if not cleaned_text:
            logger.warning(f"cleaned description is empty for image: {file_path}")
            return None

        # 将描述写入与图片同名的 .md 文件，使用 ![](描述) 格式以复用 image_caption 切分保护
        md_path = os.path.splitext(file_path)[0] + ".md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"![]({cleaned_text})\n")
        logger.info(f"image description generated, markdown file: {md_path}")
        return md_path
    except Exception as e:
        logger.error(f"image to markdown conversion failed: {e}")
        return None


# ── 视频处理：常量、数据结构、工具函数（与 _process_image_to_md 同级）──

# 大文件流式写入块大小
VIDEO_CHUNK_SIZE = 1024 * 1024  # 1MB per chunk
# 视频文件大小上限：2GB
VIDEO_MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024
# 视频上传并发控制（可通过环境变量 VIDEO_UPLOAD_CONCURRENCY 调整）
VIDEO_UPLOAD_CONCURRENCY = int(os.environ.get("VIDEO_UPLOAD_CONCURRENCY", "3"))
_video_upload_semaphore = asyncio.Semaphore(VIDEO_UPLOAD_CONCURRENCY)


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


def _get_video_service_config() -> VideoServiceConfig:
    """从 CONFIG 读取视频处理服务配置，构造 VideoServiceConfig 实例"""
    vc = CONFIG["video"]
    return VideoServiceConfig(
        service_url=vc["service_url"],
        base_timeout=vc.get("base_timeout", 300),
        per_mb_timeout=vc.get("per_mb_timeout", 0.5),
        max_timeout=vc.get("max_timeout", 3600),
        max_retries=vc.get("max_retries", 2),
        retry_delay=vc.get("retry_delay", 5.0),
        segment_interval=vc.get("segment_interval", 60.0),
        sample_fps=vc.get("sample_fps", 1.0),
        path_mapping=vc.get("path_mapping", {}),
    )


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
        config = _get_video_service_config()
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


class UploadError(Exception):
    """上传过程中可预期的错误，携带 HTTP 状态码与错误信息。"""
    def __init__(self, status_code: int, error_info: str):
        self.status_code = status_code
        self.error_info = error_info
        super().__init__(error_info)


# 上传文件白名单与大小限制
_UPLOAD_ALLOWED_EXTENSIONS = {
    ".txt", ".md", ".docx", ".pdf", ".pptx", ".xlsx",
    ".jpg", ".jpeg", ".png",
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
}
_UPLOAD_MAX_FILE_SIZE = 50 * 1024 * 1024  # 非视频文件 50MB


def _validate_upload_extension(filename: str) -> str:
    """校验文件扩展名，返回小写扩展名。"""
    file_ext = Path(filename).suffix.lower()
    if file_ext not in _UPLOAD_ALLOWED_EXTENSIONS:
        raise UploadError(
            HTTPStatus.BAD_REQUEST,
            f"File type not allowed. Allowed types: {', '.join(_UPLOAD_ALLOWED_EXTENSIONS)}",
        )
    return file_ext


async def _save_upload_file_to_disk(file: UploadFile, file_ext: str):
    """将上传文件保存到磁盘，返回 (file_path, file_size)。
    视频走流式写入，非视频走内存校验后写盘。
    支持文件夹上传：file.filename 可能含相对路径（如 subdir/file.txt），自动创建子目录。
    """
    # 规范化路径，防止路径穿越（.. 逃逸 upload_file_dir）
    file_path = os.path.normpath(os.path.join(upload_file_dir, file.filename))
    if not file_path.startswith(os.path.abspath(upload_file_dir)):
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

    if _is_image_file(file_path):
        # 图片分支：VLM 推理生成 Markdown
        md_path = await _process_image_to_md(file_path)
        if md_path:
            logger.info(f"image-to-markdown completed, using: {md_path}")
            return md_path, None
        logger.warning("image-to-markdown failed, fallback to ImageLoader (base64)")
        return file_path, None

    # 文档分支：Mineru 解析 + VLM caption
    try:
        multimodal_config = _get_multimodal_config()
        multimodal_prepare = MultimodalPrepare(multimodal_config)
        multimodal_prepare.extract([file_path])
        output_folder = multimodal_config.output_folder
        md_files = [str(p) for p in Path(output_folder).rglob("*.md")]
        if md_files:
            logger.info(f"multimodal parsing completed, using markdown: {md_files[0]}")
            return md_files[0], None
        logger.warning("multimodal parsing produced no markdown, fallback to normal parsing")
    except Exception as e:
        logger.error(f"multimodal parsing failed, fallback to normal parsing: {e}")
    return file_path, None


def _load_and_split_documents(file_obj: Path):
    """根据文件类型加载并切分文档，返回 Document 列表。"""
    loader_mng = get_loader_mng()
    loader_info = loader_mng.get_loader(file_obj.suffix)
    # 图片文件无注册 splitter（降级路径），其余文件正常获取
    try:
        splitter_info = loader_mng.get_splitter(file_obj.suffix)
    except KeyError:
        splitter_info = None
    loader = loader_info.loader_class(file_path=file_obj.as_posix(), **loader_info.loader_params)
    if splitter_info:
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
    image_caption_count = sum(1 for doc in docs if "![](" in doc.page_content)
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
    """处理单个文件的上传入库，返回 (filename, result_info, error_info)。
    error_info 为 None 表示成功；result_info 为成功时的描述。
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

        # 3. 多模态预处理（视频直接生成 docs；图片/文档更新 file_path）
        file_path, docs = await _process_multimodal_upload(file_path, file_size)
        file_obj = Path(file_path)

        # 4. 加载并切分文档（视频分支跳过，docs 已就绪）
        if docs is None:
            docs = _load_and_split_documents(file_obj)

        # 5. 验证埋点：打印切分片段信息
        _log_split_chunks(docs)

        # 6. 准备文本与元数据
        texts, meta_data = _prepare_texts_and_metadata(docs)
        if not texts:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                "No valid text chunks produced from the file, please check file content",
            )

        # 7. 检查文件是否已入库
        knowledge_db = get_knowledge_db(knowledge_name)
        if knowledge_db.check_document_exist(os.path.basename(file_path)):
            logger.warning(f"file {os.path.basename(file_path)} exists in knowledge db")
            return file.filename, f"file already exists in knowledge db", None

        # 8. 存储并构建图谱
        emb = get_embedding()
        knowledge_db.add_file(file_obj, texts, {"dense": emb.embed_documents}, meta_data)
        pipeline = get_pipeline(knowledge_name)
        pipeline.docs = docs
        pipeline.build_graph(lang=Lang.CH, batch_size=8, max_workers=5)

        logger.info(f"upload file {file.filename} to knowledge successfully")
        return file.filename, f"upload file:{file.filename} successfully", None
    except UploadError as e:
        return file.filename, None, e.error_info
    except Exception as e:
        logger.exception(f"unexpected error when upload file {file.filename}: {e}")
        return file.filename, None, f"unexpected error: {e}"


@app.post("/upload_file")
async def upload_file(files: List[UploadFile]= File(...), knowledge_name: str = "test"):
    """批量上传文件入库并构建图谱。

    每个文件独立处理，互不中断；单个文件失败不影响其余文件。
    返回每个文件的处理结果。
    """
    logger.info(f"start to upload {len(files)} file(s), knowledge_name: {knowledge_name}")

    if not files:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": "No files provided"},
        )

    results = []
    for file in files:
        filename, result_info, error_info = await _upload_single_file(file, knowledge_name)
        results.append({"file": filename, "info": result_info, "error_info": error_info})

    success_count = sum(1 for r in results if r["error_info"] is None)
    logger.info(f"batch upload finished: {success_count}/{len(files)} succeeded")
    return JSONResponse(content={
        "info": f"batch upload finished: {success_count}/{len(files)} succeeded",
        "details": results,
    })


class RetrievalParam(BaseModel):
    query: str
    knowledge_name: str = "test"
    retrieval_setting: Optional[dict] = {"top_k": 5, "score_threshold": 0.6, "subgraph_depth": 3}


@app.post("/graph_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 3))
    score_threshold = arg.retrieval_setting.get("score_threshold", 0.6)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 5)

    pipeline = get_pipeline(arg.knowledge_name)
    raw_text_nodes = pipeline.retrieve_graph(question=arg.query,
                                            similarity_tail_threshold=score_threshold,
                                            retrieval_top_k=top_k,
                                            reranker_top_k=top_k,
                                            subgraph_depth=subgraph_depth,
                                            use_text=False,
                                            entity_extract_prompt=query_entity_exact_prompt)
    reranker = get_reranker()
    scores = reranker.rerank(arg.query, raw_text_nodes)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((raw_text_nodes[idx], score))

    logger.info(f"---------------raw_chunks:{len(raw_text_nodes)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([context[0] for context in final_contexts])

    prompt = TEXT_RAG_TEMPLATE.format(context=knowledge_context, question=arg.query)
    max_retries = 3
    response = ""
    for attempt in range(1, max_retries + 1):
        response = pipeline.llm.chat(prompt)
        if response.strip():
            break
        logger.warning(f"Failed to get response, retry {attempt}")

    if response == "":
        logger.warning(f'No response from LLM after {max_retries} attempts.')

    return JSONResponse(content={"answer": response, "chunks":final_contexts})


@app.post("/normal_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 3))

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

    logger.info(f"---------------raw_chunks:{len(chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([context[0] for context in final_contexts])

    pipeline = get_pipeline(arg.knowledge_name)
    prompt = TEXT_RAG_TEMPLATE.format(context=knowledge_context, question=arg.query)
    max_retries = 3
    response = ""
    for attempt in range(1, max_retries + 1):
        response = pipeline.llm.chat(prompt)
        if response.strip():
            break
        logger.warning(f"Failed to get response, retry {attempt}")

    if response == "":
        logger.warning(f'No response from LLM after {max_retries} attempts.')

    return JSONResponse(content={"answer": response, "chunks":final_contexts})


@app.post("/fusion_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 3))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold, arg.knowledge_name)

    pipeline = get_pipeline(arg.knowledge_name)
    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=top_k,
                                                 reranker_top_k=top_k,
                                                 subgraph_depth=2,
                                                 use_text=False,
                                                 entity_extract_prompt=query_entity_exact_prompt)

    graph_chunks = [info['content'] for info in sub_graph['chunks']]

    chunks = graph_chunks + [doc.page_content for doc in q_docs]
    chunks = list(set(chunks))

    reranker = get_reranker()
    scores = reranker.rerank(arg.query, chunks)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((chunks[idx], score))
    logger.info(f"---------------raw_chunks:{len(chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([ context[0] for context in final_contexts])

    prompt = TEXT_RAG_TEMPLATE.format(context=knowledge_context, question=arg.query)
    max_retries = 3
    response = ""
    for attempt in range(1, max_retries + 1):
        response = pipeline.llm.chat(prompt)
        if response.strip():
            break
        logger.warning(f"Failed to get response, retry {attempt}")

    if response == "":
        logger.warning(f'No response from LLM after {max_retries} attempts.')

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

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8039)
