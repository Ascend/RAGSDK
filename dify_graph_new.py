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
from mx_rag.document.loader import DocxLoader, PdfLoader, ExcelLoader, PowerPointLoader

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

# --------------------------- 配置 ---------------------------
CONFIG = {
    "token": "12345678",
    "llm": {
        "base_url": "http://192.168.9.146:9095/v1/chat/completions",
        "model_name": "qwen3-coder",
        "max_tokens": 2048,
        "temperature": 0.01,
        "top_p": 0.9,
        "timeout": 180
    },
    "reranker": {"url": "http://192.168.9.146:9124/v1/rerank"},
    "embedding": {"url": "http://192.168.13.113:9095/v1/embeddings", "dim": 1024, "model_name": "bge-large-zh-v1.5"},
    "opengauss": {
        "username": "gaussdb",
        "password": "Huawei@123",
        "host": "192.168.9.146",
        "port": "8888",
        "database": "postgres"
    },
    "work_dir": "./",
    "graph_name": "dify_graph",
}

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


# 获取排序模型对象
def get_reranker():
    # 初始化embedding客户端对象
    return TEIReranker(url=CONFIG["reranker"]["url"], client_param=ClientParam(use_http=True))


def get_opengauss_vector(collection_name):
    url = URL.create(
        "opengauss+psycopg2",
        **CONFIG["opengauss"]
    )
    engine = create_engine(url)
    # search mode defaults to DENSE
    # similarity strategy defaults to FLAT_IP
    vector_store = OpenGaussDB.create(
        engine=engine,
        dense_dim=CONFIG["embedding"]["dim"],
        collection_name=collection_name
    )
    return vector_store


# 获取向量数据库对象
def get_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_opengauss_vector(f"{knowledge_name}_vector")


# 获取向量数据库对象
def get_node_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_opengauss_vector(f"{knowledge_name}_node_vector")


# 获取向量数据库对象
def get_concept_vector_store():
    knowledge_name = os.environ.get("knowledge_name")
    return get_opengauss_vector(f"{knowledge_name}_concept_vector")


# 获取文档加载器，和切分器
def get_loader_mng():
    # 初始化文档加载切分管理器
    loader_mng = LoaderMng()
    # 注册文档加载器，可以使用mxrag提供的，也可以使用langchain提供的，同时也可实现langchain_community.document_loaders.base.BaseLoader
    # 接口类自定义实现文档解析功能
    loader_mng.register_loader(loader_class=TextLoader, file_types=[".txt", ".md"])
    loader_mng.register_loader(loader_class=DocxLoader, file_types=[".docx"])
    loader_mng.register_loader(loader_class=ExcelLoader, file_types=[".xlsx", ".xls"])
    loader_mng.register_loader(loader_class=PdfLoader, file_types=[".pdf"])
    loader_mng.register_loader(loader_class=PowerPointLoader, file_types=[".pptx"])

    # 注册文档切分器，可自定义实现langchain_text_splitters.base.TextSplitter基类对文档进行切分
    loader_mng.register_splitter(splitter_class=CharacterTextSplitter,
                                 file_types=[".docx", ".txt", ".md", ".pdf", ".xlsx", ".xls", ".pptx"],
                                 splitter_params={"separator": r"(?<=[.?!。！？])\s*",  # 正向零宽断言，匹配标点符号后的位置
                                                    "chunk_size": 50,  # 每个块的最大大小
                                                    "chunk_overlap": 0,  # 块之间的重叠部分
                                                    "length_function": len,  # 使用len函数计算长度
                                                    "is_separator_regex": True  # 分隔符是正则表达式
                                                  }
                                 )
    return loader_mng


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

    # Pipeline
    pipeline = GraphRAGPipeline(
        CONFIG["work_dir"], llm, embedding_model, CONFIG["embedding"]["dim"],
        # rerank_model=rerank_model,
        graph_name=CONFIG["graph_name"],
        node_vector_store=get_node_vector_store(),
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
                         #  triple_instructions=
                         )

    return JSONResponse(content={"info": f"upload file:{file.filename} successfully"})


class RetrievalParam(BaseModel):
    query: str
    retrieval_setting: Optional[dict] = {"top_k": 10, "score_threshold": 0.5, "subgraph_depth": 5}


@app.post("/dify/retrieval")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval")

    top_k = int(arg.retrieval_setting.get("top_k", 3))
    score_threshold = arg.retrieval_setting.get("score_threshold", 3)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 5)

    # sub_graph = pipeline.retrieve_graph(question=arg.query,
    #                                    similarity_tail_threshold=score_threshold,
    #                                    retrieval_top_k=top_k,
    #                                    reranker_top_k=top_k,
    #                                    subgraph_depth = subgraph_depth,
    #                                    use_text=False)
    sub_graph = pipeline.retrieve_graph_new(question=arg.query,
                                            similarity_tail_threshold=score_threshold,
                                            retrieval_top_k=top_k,
                                            reranker_top_k=top_k,
                                            subgraph_depth=subgraph_depth,
                                            use_text=False)
    return JSONResponse(content=sub_graph)

@app.delete("/dify/delete_graph")
async def delete_graph():
    logger.info(f"doing delete graph")
    pipeline.delete_graph()
    return JSONResponse(content={"info": f"delete graph successfully"})

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8035)
