import json
import os
import shutil

from paddle.base import libpaddle
import uvicorn
from http import HTTPStatus
from pathlib import Path
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from typing import Optional, List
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

def get_graph_node_chunk_store():
    knowledge_name = os.environ.get("knowledge_name")
    milvus_client = MilvusClient(CONFIG["milvus"]["url"])
    return MilvusDocstore(milvus_client, collection_name=f"{knowledge_name}_graph_node_chunk")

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
    get_graph_node_chunk_store()
    get_graph_triple_vector_store()
    get_graph_chunk_vector_store()
    get_chunk_vector_store()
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
        chunks_vector_store = get_graph_chunk_vector_store(),
        chunks_store=get_graph_node_chunk_store(),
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
    """判断文件是否需要多模态解析（支持 .pdf、.pptx、.docx、.xlsx 及图片格式）"""
    if not CONFIG.get("multimodal", {}).get("enabled", False):
        return False
    multimodal_exts = {".pdf", ".pptx", ".docx", ".xlsx", ".jpg", ".jpeg", ".png"}
    file_ext = Path(file_path).suffix.lower()
    return file_ext in multimodal_exts


# 图片文件扩展名集合，用于区分图片分支与文档分支
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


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

@app.post("/upload_file")
async def upload_file(file: UploadFile):
    logger.info(f"start to upload file: {file.filename}")

    # 文件白名单（含图片格式）
    ALLOWED_EXTENSIONS = {".txt", ".md", ".docx", ".pdf", ".pptx", ".xlsx", ".jpg", ".jpeg", ".png"}
    # 文件大小限制：50MB
    MAX_FILE_SIZE = 50 * 1024 * 1024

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

    try:
        contents = file.file.read()

        # 文件大小校验
        if len(contents) > MAX_FILE_SIZE:
            logger.warning(f"File size {len(contents)} exceeds limit {MAX_FILE_SIZE}")
            return JSONResponse(
                status_code=HTTPStatus.BAD_REQUEST,
                content={"error_info": "File size exceeds limit (max 50MB)"},
            )

        file_path = os.path.join(upload_file_dir, file.filename)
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
        if _is_image_file(file_path):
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

    # 创建文件解析器和切分器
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
    meta_data = [{**doc.metadata, "type": "text"} for doc in docs if doc.page_content]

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


@app.post("/query")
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
            final_contexts.append(raw_text_nodes[idx])

    knowledge_context = "\n\n".join(final_contexts)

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

    return JSONResponse(content={"answer": response, "raw_text_nodes":raw_text_nodes})


@app.post("/graph_retrieval")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval with ppr")

    top_k = int(arg.retrieval_setting.get("top_k", 3))
    score_threshold = arg.retrieval_setting.get("score_threshold", 0.6)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 5)

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                            similarity_tail_threshold=score_threshold,
                                            retrieval_top_k=top_k,
                                            reranker_top_k=top_k,
                                            subgraph_depth=subgraph_depth,
                                            use_text=False,
                                            entity_extract_prompt=query_entity_exact_prompt)

    chunks = [info['content'] for info in sub_graph['chunks']]

    knowledge_context = "\n\n".join(chunks)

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

    return JSONResponse(content={"answer": response, **sub_graph})

@app.post("/vector_retrieval")
async def retrieve(arg: RetrievalParam):
    logger.info("doing retrieval")

    top_k = int(arg.retrieval_setting.get("top_k", 3))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold)

    records = []
    for doc in q_docs:
        records.append(
            {
                "content": doc.page_content,
                "score": doc.metadata.get("score", 0),
                "title": doc.metadata.get("source", ""),
                "metadata": doc.metadata,
            }
        )

    return JSONResponse(content={"records": records})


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
