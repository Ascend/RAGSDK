"""子知识图谱合并及合并图谱列表接口。"""

import json
import os
from http import HTTPStatus
from typing import List, Optional

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph
from mx_rag.utils import Lang
from mx_rag.utils.common import read_graph_file

from ..constants import DEFAULT_USER_ID
from ..pipelines import get_pipeline, remove_pipeline_cache
from ..resources import get_knowledge_db, get_knowledge_store
from ..subgraphs import (
    _match_file_in_relations,
    _remove_file_from_graph,
    _remove_file_from_merged_graph,
    _safe_filename,
)


# 分别在主程序原有位置注册，保持配置及删除接口的相对顺序。
merge_router = APIRouter()
merged_list_router = APIRouter()
delete_router = APIRouter()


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


@merge_router.post("/merge_subgraphs")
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
                    if not ks.check_document_exist(param.target_knowledge_name, param.merged_graph_name, DEFAULT_USER_ID):
                        ks.add_doc_info(param.target_knowledge_name, param.merged_graph_name,
                                        merged_subgraph_path, DEFAULT_USER_ID)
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
                remove_pipeline_cache(param.target_knowledge_name)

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
            if not ks.check_document_exist(param.target_knowledge_name, param.merged_graph_name, DEFAULT_USER_ID):
                ks.add_doc_info(param.target_knowledge_name, param.merged_graph_name,
                                merged_subgraph_path, DEFAULT_USER_ID)
        except Exception as e:
            logger.warning(f"failed to register merged_graph document: {e}")
        target_pipeline._setup_graph()
        try:
            target_pipeline.triples_chunks_store.delete(0)
        except Exception as e:
            logger.debug(f"clear triples chunks store skipped: {e}")
        target_pipeline._init_vector_db(batch_size=8)
        remove_pipeline_cache(param.target_knowledge_name)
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


class DeleteSubgraphParam(BaseModel):
    knowledge_name: str
    file_names: List[str]


@delete_router.post("/delete_subgraph")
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
    remove_pipeline_cache(param.knowledge_name)
    logger.info(f"subgraph deletion completed: removed {total_removed} nodes, "
                f"remaining: {remaining_nodes} nodes / {remaining_edges} edges")

    return JSONResponse(content={
        "message": "ok",
        "removed_count": len(param.file_names),
        "remaining_stats": {"nodes": remaining_nodes, "edges": remaining_edges},
    })


class DeleteMergedSubgraphParam(BaseModel):
    knowledge_name: str
    file_name: str
    merged_graph_name: Optional[str] = None


@delete_router.post("/delete_merged_subgraph")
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
    remove_pipeline_cache(param.knowledge_name)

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


@merged_list_router.post("/list_merged_graphs")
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
