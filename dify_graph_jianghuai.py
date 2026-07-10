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
from fastapi import FastAPI, UploadFile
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
os.environ['knowledge_name'] ='test_md'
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

TRIPLE_PROMPTS = {
    "entity_relation": """
## 目标
请从以下文本中提取所有重要实体及其关系，并严格遵守以下规则：

## 要求
1. 实体必须为名词，不能使用代词，尽量简洁，通常为中文词语，包含两个及以上中文字符；  
2. 关系必须为一个动词，准确描述“头实体”与“尾实体”之间的具体联系，且不得重复头、尾实体的字面信息；
3. 实体和关系不能为空字符串，不能为仅包含标点符号的字符串；
4. 输出必须严格遵循下列 JSON 格式，禁止添加、删除或修改任何字段：

[
    {
        "头实体": "{名词}",
        "关系": "{动词}",
        "尾实体": "{名词}"
    }
]

## 示例
[
    {
        "头实体": "中国",
        "关系": "首都",
        "尾实体": "北京"
    },
    {
        "头实体": "小狗",
        "关系": "喜欢",
        "尾实体": "骨头"
    },
    {
        "头实体": "毛泽东",
        "关系": "父亲",
        "尾实体": "毛岸英"
    },
    {
        "头实体": "中国船舶工业物资云贵有限公司",
        "关系": "成立",
        "尾实体": "1990月05月31日"
    },
    {
        "头实体": "公司",
        "关系": "地址",
        "尾实体": "云南省昆明市"
    },
    {
        "头实体": "公司",
        "关系": "经营",
        "尾实体": "电子器件"
    },
    {
        "头实体": "1999年",
        "关系": "早于",
        "尾实体": "2000年"
    },
    {
        "头实体": "2001年",
        "关系": "晚于",
        "尾实体": "2000年"
    }
]
## 待分析文本

""",

    "event_entity": """
## 目标
请对以下段落逐句进行事件抽取，并识别每个事件所涉及的全部实体。

## 要求
1. 一句视为一个独立事件，保留原句，不做任何省略；
2. 列出每个事件直接参与的所有实体，不重复、不遗漏；
3. 输出严格遵循下列JSON 格式，不允许添加或删减字段。

## JSON 格式
[
    {
        "事件": "{原句}",
        "实体": ["实体1", "实体2", "..."]
    }
]

## 待分析文本

""",

    "event_relation": """
## 目标
请对以下段落逐句抽取事件，并识别它们之间的时间或因果关系。  

## 要求  
1. 一句视为一个独立事件，保留原句，不做任何省略。  
2. 仅使用指定关系类型：在之前、在之后、同时、因为、结果。  
3. 每个三元组中的“头事件”与“尾事件”均须为段落中完整原句，且语义对应具体、可独立理解。
4. “头事件”和“尾事件”不能为空字符串，且不能重叠；
4. 关系不能为空字符串；
5. 输出严格遵循下列 JSON 格式，不允许添加、删减或省略任何字段。  

## JSON 格式  
[
    {
        "头事件": "{事件1完整原句}",
        "关系": "{在之前|在之后|同时|因为|结果}",
        "尾事件": "{事件2完整原句}"
    }
]

## 待分析文本

""",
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
        # index_type="IVFFLAT",
        # metric_type="L2",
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


def get_chunk_store():
    knowledge_name = os.environ.get("knowledge_name")
    milvus_client = MilvusClient(CONFIG["milvus"]["url"])
    return MilvusDocstore(milvus_client, collection_name=f"{knowledge_name}_chunk")

def get_chunk_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_chunk_vector")

def get_graph_triples_chunks_store():
    knowledge_name = os.environ.get("knowledge_name")
    milvus_client = MilvusClient(CONFIG["milvus"]["url"])
    return MilvusDocstore(milvus_client, collection_name=f"{knowledge_name}_graph_triples_chunk")

# 获取向量数据库对象
def get_graph_triple_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_graph_triple_vector")
    # return get_opengauss_vector(f"{knowledge_name}_triple_vector")

# 获取向量数据库对象
def get_graph_chunk_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_graph_chunk_vector")
    # return get_opengauss_vector(f"{knowledge_name}_chunk_vector")

# 获取向量数据库对象
def get_graph_node_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_graph_node_vector")
    # return get_opengauss_vector(f"{knowledge_name}_node_vector")

# 获取向量数据库对象
def get_graph_concept_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_graph_concept_vector")
    # return get_opengauss_vector(f"{knowledge_name}_concept_vector")

def get_all_vector_store():
    get_chunk_store()
    get_chunk_vector_store()

    get_graph_triples_chunks_store()
    get_graph_triple_vector_store()
    get_graph_chunk_vector_store()
    get_graph_node_vector_store()
    get_graph_concept_vector_store()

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
def get_knowledge_db():
    chunk_store = get_chunk_store()
    vector_store = get_chunk_vector_store()
    knowledge_store = KnowledgeStore(db_path=os.path.join(CONFIG['work_dir'],"knowledge_store_sql.db"))
    knowledge_name = os.environ.get("knowledge_name")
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


# --------------------------- 全局单例 ---------------------------
def init_global_pipeline():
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
        node_vector_store=get_graph_node_vector_store(),
        triples_vector_store=get_graph_triple_vector_store(),
        triples_chunks_store=get_graph_triples_chunks_store(),
        concept_vector_store=get_graph_concept_vector_store(),
    )
    return pipeline

pipeline = init_global_pipeline()



# 根据问题从数据库中检索相似片段
def retrieve_similarity_docs(query, top_k, score_threshold):
    # 获取embedding对象
    emb = get_embedding()
    # 获取文本和向量数据库对象
    chunk_store = get_chunk_store()
    vector_store = get_chunk_vector_store()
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


@app.post("/upload_file")
async def upload_file(file: UploadFile):
    logger.info(f"start to upload file: {file.filename}")

    # 文件白名单（含图片及视频格式）
    ALLOWED_EXTENSIONS = {
        ".txt", ".md", ".docx", ".pdf", ".pptx", ".xlsx",
        ".jpg", ".jpeg", ".png",
        ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    }
    # 非视频文件大小限制：50MB（视频文件使用 VIDEO_MAX_FILE_SIZE，见下方分支）
    MAX_FILE_SIZE_DEFAULT = 50 * 1024 * 1024

    # 文件扩展名校验
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        logger.warning(f"File type {file_ext} not allowed")
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"},
        )

    if not os.path.exists(upload_file_dir):
        os.makedirs(upload_file_dir)

    file_path = os.path.join(upload_file_dir, file.filename)
    try:
        if file_ext in VIDEO_EXTENSIONS:
            # 视频文件：流式分块写入，上限 2GB，避免大文件一次性读入内存
            try:
                file_size = await _save_upload_file_stream(file, file_path)
            except ValueError as e:
                logger.warning(f"video file {file.filename} rejected: {e}")
                return JSONResponse(
                    status_code=HTTPStatus.BAD_REQUEST,
                    content={"error_info": str(e)},
                )
        else:
            # 非视频文件：保持原有逻辑（先读入内存→校验大小→写盘）
            # 保留"先校验后写盘"以避免超限文件写盘残留（遵循 §1.3 最小侵入原则）
            contents = file.file.read()
            file_size = len(contents)
            if file_size > MAX_FILE_SIZE_DEFAULT:
                logger.warning(f"File size {file_size} exceeds limit {MAX_FILE_SIZE_DEFAULT}")
                return JSONResponse(
                    status_code=HTTPStatus.BAD_REQUEST,
                    content={"error_info": "File size exceeds limit (max 50MB)"},
                )
            with open(file_path, "wb") as f:
                f.write(contents)
    except Exception as e:
        logger.error(f"write file {file.filename} failed: {e}")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error_info": "Something went wrong when upload file"},
        )
    finally:
        file.file.close()

    file_obj = Path(file_path)

    # 多模态解析：若文件需要多模态解析，先执行多模态预处理生成富文本 Markdown
    if _check_multimodal_needed(file_path):
        if _is_video_file(file_path):
            # ── 视频分支：调用外部视频处理服务，直接构造 Document 列表 ──
            # 并发控制：信号量已占满时直接拒绝，避免外部服务过载
            if _video_upload_semaphore.locked():
                logger.warning("video upload concurrency limit reached, rejecting request")
                return JSONResponse(
                    status_code=HTTPStatus.TOO_MANY_REQUESTS,
                    content={
                        "error_info": f"Video upload concurrency limit reached "
                                      f"(max {VIDEO_UPLOAD_CONCURRENCY}), please retry later"
                    },
                )
            try:
                async with _video_upload_semaphore:
                    docs = await _process_video_to_documents(file_path, file_size)
            except VideoServiceTimeoutError:
                return JSONResponse(
                    status_code=HTTPStatus.GATEWAY_TIMEOUT,
                    content={"error_info": "Video processing service timeout, please retry later"},
                )
            if docs is None:
                return JSONResponse(
                    status_code=HTTPStatus.BAD_GATEWAY,
                    content={"error_info": "Video processing service failed, please retry later"},
                )
            if not docs:
                return JSONResponse(
                    status_code=HTTPStatus.BAD_REQUEST,
                    content={"error_info": "Video processing produced no valid content"},
                )
            # 视频分支直接使用 Document 列表，跳过 Loader/Splitter
            logger.info(f"video-to-documents completed, {len(docs)} segments from: {file_path}")
        elif _is_image_file(file_path):
            # ── 图片分支：直接 VLM 推理生成 Markdown ──
            md_path = await _process_image_to_md(file_path)
            if md_path:
                file_path = md_path
                file_obj = Path(file_path)
                logger.info(f"image-to-markdown completed, using: {file_path}")
            else:
                logger.warning("image-to-markdown failed, fallback to ImageLoader (base64)")
        else:
            # ── 文档分支：Mineru 解析 + VLM caption（已有逻辑不变）──
            try:
                multimodal_config = _get_multimodal_config()
                multimodal_prepare = MultimodalPrepare(multimodal_config)
                multimodal_prepare.extract([file_path])
                # 多模态解析后，使用输出的 Markdown 文件作为后续解析输入
                output_folder = multimodal_config.output_folder
                md_files = [str(p) for p in Path(output_folder).rglob("*.md")]
                if md_files:
                    file_path = md_files[0]
                    file_obj = Path(file_path)
                    logger.info(f"multimodal parsing completed, using markdown: {file_path}")
                else:
                    logger.warning("multimodal parsing produced no markdown, fallback to normal parsing")
            except Exception as e:
                logger.error(f"multimodal parsing failed, fallback to normal parsing: {e}")

    # 视频分支已在多模态路由中直接构造 docs，跳过 Loader/Splitter
    if not _is_video_file(file_path):
        # 根据文类型，获取loader类和splitter类信息
        loader_mng = get_loader_mng()
        loader_info = loader_mng.get_loader(file_obj.suffix)
        # 图片文件无注册 splitter（降级路径），其余文件正常获取
        try:
            splitter_info = loader_mng.get_splitter(file_obj.suffix)
        except KeyError:
            splitter_info = None

    # 获取embedding对象
    emb = get_embedding()
    # 获取知识库管理对象
    knowledge_db = get_knowledge_db()

    file_base_name = os.path.basename(file_path)

    # 检查当前文件是否已经入过库
    if knowledge_db.check_document_exist(file_base_name):
        logger.warning(f"file {file_base_name} exists in knowledge db")
        return

    # 创建文件解析器和切分器（视频分支跳过，docs 已在上方就绪）
    if not _is_video_file(file_path):
        loader = loader_info.loader_class(file_path=file_obj.as_posix(), **loader_info.loader_params)
        if splitter_info:
            splitter = splitter_info.splitter_class(**splitter_info.splitter_params)
            docs = loader.load_and_split(splitter)
        else:
            # 图片降级路径：无 splitter，直接加载（ImageLoader 返回单个 base64 Document）
            docs = loader.load()

    # 验证埋点：打印切分文档片段信息
    logger.info(f"文档切分完成，共 {len(docs)} 个片段")
    for idx, doc in enumerate(docs[:5]):
        content_preview = doc.page_content[:200].replace("\n", " ")
        logger.info(f"片段 {idx + 1}: {content_preview}")
        logger.info(f"片段 {idx + 1} 元数据: {doc.metadata}")
    image_caption_count = sum(1 for doc in docs if "![](" in doc.page_content)
    logger.info(f"包含图片描述的片段数量: {image_caption_count}")

    # 获取文档片段chunk内容和元数据信息
    texts = [doc.page_content for doc in docs if doc.page_content]
    # 视频片段保留 type="video"；其余（文档/图片）维持原有 type="text"
    # （文档 §5.1 示例直接覆写为 "text" 会与 §4.3/§4.4/§5.2 视频类型=video 矛盾）
    meta_data = [
        {**doc.metadata, "type": "video" if doc.metadata.get("type") == "video" else "text"}
        for doc in docs if doc.page_content
    ]

    # 切分结果为空时提前返回，避免后续 add_file 校验失败抛出 500 异常
    if not texts:
        logger.warning(f"file {file.filename} produced no valid text chunks after splitting")
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": "No valid text chunks produced from the file, please check file content"},
        )

    # 存储到文本、向量数据库中
    knowledge_db.add_file(file_obj, texts, {"dense": emb.embed_documents}, meta_data)

    pipeline.docs = docs
    # 获取文档处理管理器
    pipeline.build_graph(lang=Lang.CH,
                         triple_instructions=TRIPLE_PROMPTS,
                         batch_size=8,
                         max_workers=5,
                         )

    logger.info(f"upload file {file.filename} to knowledge successfully")  # pylint: disable=W0101

    return JSONResponse(content={"info": f"upload file:{file.filename} successfully"})


@app.post("/uploadfile_old")
async def uploadfile(file: UploadFile):
    logger.info(f"start to upload file: {file.filename}")

    if not os.path.exists(upload_file_dir):
        os.makedirs(upload_file_dir)

    try:
        contents = file.file.read()
        file_path = os.path.join(upload_file_dir, file.filename)
        with open(file_path, 'wb') as f:
            f.write(contents)
    except Exception as e:
        logger.error(f"write file {file.filename} failed: {e}")
        return JSONResponse(status_code=HTTPStatus.MISDIRECTED_REQUEST,
                            content={"error_info": "Something went wrong"})
    finally:
        file.file.close()

    file_obj = Path(file_path)

    # 获取文档处理管理器
    loader_mng = get_loader_mng()
    pipeline.upload_files([file_obj.as_posix()], loader_mng)
    pipeline.build_graph(lang=Lang.CH,
                         triple_instructions=TRIPLE_PROMPTS,
                         batch_size=8,
                         max_workers=5,
                         )

    return JSONResponse(content={"info": f"upload file:{file.filename} successfully"})


class RetrievalParam(BaseModel):
    query: str
    retrieval_setting: Optional[dict] = {"top_k": 5, "score_threshold": 0.6, "subgraph_depth": 3}


class RetrievalParam(BaseModel):
    query: str
    retrieval_setting: Optional[dict] = {"top_k": 5, "score_threshold": 0.6, "subgraph_depth": 3}


@app.post("/graph_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval")

    top_k = int(arg.retrieval_setting.get("top_k", 3))
    score_threshold = arg.retrieval_setting.get("score_threshold", 0.6)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 5)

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
    logger.info("doing retrieval")

    top_k = int(arg.retrieval_setting.get("top_k", 3))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold)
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
    logger.info("doing retrieval")

    top_k = int(arg.retrieval_setting.get("top_k", 3))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold)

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


@app.delete("/dify/delete_graph")
async def delete_graph():
    logger.info(f"doing delete graph")
    pipeline.delete_graph()
    get_all_vector_store()

    knowledge_db = get_knowledge_db()
    try:
        knowledge_db.delete_all()

        vector_store = get_chunk_vector_store()
        chunk_store = get_chunk_store()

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
    uvicorn.run(app, host="0.0.0.0", port=8035)
