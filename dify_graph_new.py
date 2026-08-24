import json
import os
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
from mx_rag.utils import Lang
from mx_rag.document.loader import DocxLoader, PdfLoader, ExcelLoader, PowerPointLoader, MarkdownLoader
from mx_rag.storage.document_store import MilvusDocstore
from mx_rag.storage.vectorstore import MilvusDB

import sys

sys.tracebacklimit = 1000
upload_file_dir = os.environ.get("UPLOAD_FILE_DIR", "/home/data")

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
        "base_url": "",
        "model_name": "",
        "max_tokens": 2048,
        "temperature": 0.01,
        "top_p": 0.9,
        "timeout": 180
    },
    "reranker": {"url": "", "model_name": ""},
    "embedding": {"url": "", "model_name": ""},
    "opengauss": {
        "username": "",
        "password": "",
        "host": "",
        "port": "",
        "database": ""
    },
    "milvus": {
        "url": "./data/milvus.db"
    },
    "work_dir": "./data",
    "graph_name": "dify_graph",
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
    if not CONFIG["embedding"].get("url") or not CONFIG["embedding"].get("model_name"):
        raise ValueError("Embedding 服务未配置，请先填写 CONFIG['embedding']['url'] 和 model_name")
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
    if not CONFIG["reranker"].get("url") or not CONFIG["reranker"].get("model_name"):
        raise ValueError("Reranker 服务未配置，请先填写 CONFIG['reranker']['url'] 和 model_name")
    return TEIReranker(url=CONFIG["reranker"]["url"], client_param=ClientParam(use_http=True),
                        token=CONFIG["token"], model_name=CONFIG["reranker"]["model_name"])

def get_opengauss_vector(collection_name):
    required = ["username", "password", "host", "port", "database"]
    if not all(CONFIG["opengauss"].get(field) for field in required):
        raise ValueError("OpenGauss 配置不完整，请先填写 CONFIG['opengauss']")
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

# 获取向量数据库对象
def get_triple_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_triple_vector")
    # return get_opengauss_vector(f"{knowledge_name}_triple_vector")

# 获取向量数据库对象
def get_chunk_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_chunk_vector")
    # return get_opengauss_vector(f"{knowledge_name}_chunk_vector")

# 获取向量数据库对象
def get_node_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_node_vector")
    # return get_opengauss_vector(f"{knowledge_name}_node_vector")

# 获取向量数据库对象
def get_concept_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_milvus_vector(f"{knowledge_name}_concept_vector")
    # return get_opengauss_vector(f"{knowledge_name}_concept_vector")

def get_all_vector_store():
    get_triple_vector_store()
    get_chunk_vector_store()
    get_node_vector_store()
    get_concept_vector_store()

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


# --------------------------- 全局单例 ---------------------------
def init_global_pipeline():
    # LLM
    if not CONFIG["llm"].get("base_url") or not CONFIG["llm"].get("model_name"):
        raise ValueError("LLM 服务未配置，请先填写 CONFIG['llm']['base_url'] 和 model_name")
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
        node_vector_store=get_node_vector_store(),
        triples_vector_store=get_triple_vector_store(),
        chunks_vector_store = get_chunk_vector_store(),
        chunks_store=get_chunk_store(),
        concept_vector_store=get_concept_vector_store(),
    )
    return pipeline

pipeline = init_global_pipeline()


@app.post("/uploadfile")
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


@app.post("/dify/query")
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


@app.post("/dify/retrieval")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval")

    top_k = int(arg.retrieval_setting.get("top_k", 3))
    score_threshold = arg.retrieval_setting.get("score_threshold", 0.6)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 5)

    sub_graph = pipeline.retrieve_graph_new(question=arg.query,
                                            similarity_tail_threshold=score_threshold,
                                            retrieval_top_k=top_k,
                                            reranker_top_k=top_k,
                                            subgraph_depth=subgraph_depth,
                                            use_text=False,
                                            entity_extract_prompt=query_entity_exact_prompt)


    unique_texts = set()
    nodes = sub_graph["nodes"]
    for node in nodes:
        types = node.get("attributes", {}).get("type", [])
        if "raw_text" in types:
            unique_texts.add(node.get("name", ""))
    reranker = get_reranker()
    contexts = list(unique_texts)
    scores = reranker.rerank(arg.query, contexts)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append(contexts[idx])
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

    return JSONResponse(content={"answer": response,**sub_graph})

@app.post("/dify/retrieval_ppr")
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

@app.delete("/dify/delete_graph")
async def delete_graph():
    logger.info(f"doing delete graph")
    pipeline.delete_graph()
    get_all_vector_store()
    return JSONResponse(content={"info": f"delete graph successfully"})

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8035)
