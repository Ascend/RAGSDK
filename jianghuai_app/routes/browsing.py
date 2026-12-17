"""文件、知识库及单文件子图谱的只读查询接口。"""

import os
from http import HTTPStatus

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from mx_rag.utils.common import read_graph_file

from ..constants import DEFAULT_USER_ID
from ..pipelines import get_pipeline
from ..resources import get_chunk_store, get_knowledge_db, get_knowledge_store
from ..subgraphs import (
    _collect_subgraphs_from_main_graph,
    _load_subgraphs_from_directory,
    _match_file_in_graph,
    _match_file_in_relations,
    _original_names_by_safe,
    _safe_filename,
)


# 三组路由分别在主程序原有位置注册，保持接口注册顺序不变。
file_router = APIRouter()
knowledge_router = APIRouter()
subgraph_router = APIRouter()


class QueryFileContentParam(BaseModel):
    file_name: str
    knowledge_name: str = "test"


@file_router.post("/query_file_content")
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


@file_router.post("/list_files")
async def list_files(param: ListFileParam):
    logger.info("start to list all file")
    knowledge_db = get_knowledge_db(param.knowledge_name)
    docs = knowledge_db.get_all_documents()
    files = [doc.document_name for doc in docs]
    return JSONResponse(content=files)


@knowledge_router.post("/list_knowledge_bases")
async def list_knowledge_bases():
    """列出当前用户的所有知识图谱数据库。"""
    ks = get_knowledge_store()
    user_id = DEFAULT_USER_ID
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


class FileSubgraphParam(BaseModel):
    file_name: str
    knowledge_name: str = "test"


@subgraph_router.post("/get_file_subgraph")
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
                    if _match_file_in_relations(param.file_name, orig):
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
            if _match_file_in_graph(param.file_name, file_id_val):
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


@subgraph_router.post("/list_subgraphs")
async def list_subgraphs(param: ListFileParam):
    """列出知识库下所有已生成的子知识图谱。

    优先从 subgraphs 目录读取；若目录不存在或为空，回退到主图中按 file_id 统计。
    """
    logger.info(f"list subgraphs for knowledge: {param.knowledge_name}")
    pipeline = get_pipeline(param.knowledge_name)
    subgraph_dir = os.path.join(pipeline.work_dir, "subgraphs", pipeline.graph_name)

    subgraphs = _load_subgraphs_from_directory(subgraph_dir, _original_names_by_safe(pipeline))
    if not subgraphs:
        logger.info("subgraph dir empty, extracting file list from main graph")
        subgraphs = _collect_subgraphs_from_main_graph(pipeline)

    logger.info(f"found {len(subgraphs)} subgraphs for {param.knowledge_name}")
    return JSONResponse(content={"subgraphs": subgraphs})
