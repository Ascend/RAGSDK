"""子知识图谱合并及合并图谱列表接口。"""

import json
import os
import tempfile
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


def _save_graph_atomically(output_path: str, save_fn, decrypt_fn=None) -> None:
    """先写到同目录临时文件，成功后再原子替换目标文件。

    write_to_json 默认会把 OSError/IOError 吞掉只记日志，所以直接写目标路径
    时，一次失败（包括“写进去一半”的部分写入）就会把已有图谱变成半截或空
    文件，而调用方完全感知不到。这里改为：

    1. 用 tempfile.mkstemp 在同目录生成唯一临时文件名——同目录才能保证
       os.replace 是原子重命名；唯一名避免与任何残留/并发写入冲突；
    2. save_fn 内部必须传 raise_on_error=True，让写入失败真正抛出来；
    3. 额外校验写入结果可解析且非空，堆往“异常被吞 + 部分写入”的残留；
    4. os.replace 原子替换正式文件——任何一步失败时正式文件仍是旧版本。

    Args:
        output_path: 正式文件路径。
        save_fn: 接受临时路径的保存回调（内部需传入 encrypt_fn 并开启
            raise_on_error）。
        decrypt_fn: 与写入时 encrypt_fn 对应的解密回调。配置了加密的
            pipeline 必须传入，否则校验步骤会把密文当成非法 JSON 而误判
            写入失败（导致每次合并都返回 500）。
    """
    directory = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(output_path)}.", suffix=".tmp", dir=directory
    )
    os.close(fd)
    try:
        save_fn(tmp_path)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise OSError(f"graph save produced an empty file: {tmp_path}")
        # 部分写入时文件非空但不是合法 JSON，必须在这里拦住，
        # 否则 os.replace 会把半截文件提升为正式图谱。
        # 启用加密时先用同一个 decrypt_fn 解密再解析，否则密文必然解析失败。
        read_graph_file(tmp_path, decrypt_fn)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                logger.warning(f"failed to remove temporary graph file: {tmp_path}")


def _copy_graph_for_merge(graph):
    """Copy graph structure without deep-copying every attribute value.

    NetworkX ``copy()`` creates new node/edge attribute dicts but shares the
    attribute values. The merge path only replaces string ``file_id`` /
    ``merged_from`` attributes, so the caller's original graph stays untouched
    without doubling memory for large graphs.
    """
    if not isinstance(graph, NetworkxGraph):
        raise ValueError("merge only supports NetworkX graph storage")
    copied = NetworkxGraph(is_digraph=getattr(graph, "is_digraph", True))
    copied.set_graph(graph.graph.copy())
    return copied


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
        except Exception as e:
            logger.exception("failed to parse relations file: %s", relations_path)
            return JSONResponse(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                content={"error": f"关系文件解析失败: {e}"},
            )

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

            # 使用 GraphMerger 合并。在副本上合并，写盘走临时文件 + os.replace，
            # 避免写一半失败时把目标图谱覆盖成半截/空文件（这正是本 PR 要修复的
            # 数据丢失场景）。
            target_pipeline = None
            try:
                target_pipeline = get_pipeline(param.target_knowledge_name)
                if not isinstance(target_pipeline.graph, NetworkxGraph):
                    return JSONResponse(
                        status_code=HTTPStatus.BAD_REQUEST,
                        content={"error": "合并图谱仅支持 NetworkX 图存储"},
                    )
                from mx_rag.graphrag.graph_merger import GraphMerger

                # 在副本上合并：失败时内存中的 pipeline.graph 保持原样，
                # 不需要再从（可能已被写坏的）磁盘文件重载来回滚。
                merge_base = _copy_graph_for_merge(target_pipeline.graph)
                merger = GraphMerger(merge_base)
                merger.merge(selected_relations, language=Lang.CH)
                _save_graph_atomically(
                    target_pipeline.graph_save_path,
                    lambda path: merger.save_graph(
                        path, target_pipeline.encrypt_fn, raise_on_error=True
                    ),
                    decrypt_fn=target_pipeline.decrypt_fn,
                )
            except Exception as e:
                logger.exception("GraphMerger merge/save failed")
                return JSONResponse(
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    content={"error": f"GraphMerger 合并失败: {e}"},
                )

            # 落盘成功后才把内存图切换到合并结果，保证请求内看到的图与磁盘一致
            try:
                target_pipeline._setup_graph()
            except Exception as e:
                logger.exception("failed to reload target graph after merge")
                return JSONResponse(
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    content={
                        "error": f"图谱已落盘但内存重载失败，请重启服务后重试: {e}"
                    },
                )

            # 主图已落盘；后续快照/注册/索引重建失败时返回可区分的错误信息
            try:
                # 子图快照保持明文，供只读可视化接口直接读取；主图谱按配置加密
                target_subgraph_dir = os.path.join(
                    target_pipeline.work_dir, "subgraphs", target_pipeline.graph_name
                )
                os.makedirs(target_subgraph_dir, exist_ok=True)
                merged_subgraph_path = os.path.join(
                    target_subgraph_dir, f"{param.merged_graph_name}_subgraph.json"
                )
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
            except Exception as e:
                logger.exception("post-merge steps failed after target graph was saved")
                return JSONResponse(
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    content={"error": f"图谱已合并，但快照保存/索引重建失败: {e}"},
                )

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

    # 方案B（降级）：从子图谱 node-link JSON 文件合并（兼容旧数据）。
    # 只用于 relations 缺失或无匹配项；必须合并进目标现有图谱，不能从空图覆盖。
    logger.info("relations file not found or no matching relations; "
                "falling back to node-link merge")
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
            data = read_graph_file(sub_path, source_pipeline.decrypt_fn)
            loaded.append((fname, data))
        except Exception as e:
            return JSONResponse(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                content={"error": f"子图谱读取失败: {fname} - {e}"},
            )

    target_pipeline = get_pipeline(param.target_knowledge_name)
    if not isinstance(target_pipeline.graph, NetworkxGraph):
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error": "node-link 降级合并仅支持 NetworkX 图存储"},
        )

    # 统计来源子图自身的节点/边与重复实体，避免被目标库既有内容淹没
    source_node_ids = set()
    source_edge_keys = set()
    dedup_entities = 0
    for _, graph_data in loaded:
        for node in graph_data.get("nodes", []):
            node_id = node.get("id")
            if not node_id:
                continue
            if node_id in source_node_ids:
                dedup_entities += 1
            source_node_ids.add(node_id)
        for link in graph_data.get("links", []):
            source_edge_keys.add(
                (link.get("source"), link.get("target"), link.get("relation"))
            )

    # 在副本上合并，避免保存失败时污染 _pipeline_cache 共享的 graph
    target_graph = _copy_graph_for_merge(target_pipeline.graph)
    for fname, graph_data in loaded:
        overlap = _merge_nodelink_into_graph(
            target_graph, graph_data, fname, param.alignment_strategy
        )
        logger.info(f"merged subgraph {fname}: target_overlap={overlap}, "
                    f"total nodes={target_graph.number_of_nodes()}, "
                    f"edges={target_graph.number_of_edges()}")

    try:
        _save_graph_atomically(
            target_pipeline.graph_save_path,
            lambda path: target_graph.save(
                path, target_pipeline.encrypt_fn, raise_on_error=True
            ),
            decrypt_fn=target_pipeline.decrypt_fn,
        )
        target_subgraph_dir = os.path.join(
            target_pipeline.work_dir, "subgraphs", target_pipeline.graph_name
        )
        os.makedirs(target_subgraph_dir, exist_ok=True)
        merged_subgraph_path = os.path.join(
            target_subgraph_dir, f"{param.merged_graph_name}_subgraph.json"
        )
        # 子图快照保持明文，供只读可视化接口直接读取
        target_graph.save(merged_subgraph_path)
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
        logger.exception("fallback merge/save failed")
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": f"合并图谱保存/索引重建失败: {e}"},
        )

    stats = {
        "merged_node_count": target_graph.number_of_nodes(),
        "merged_edge_count": target_graph.number_of_edges(),
        "source_node_count": len(source_node_ids),
        "source_edge_count": len(source_edge_keys),
        "dedup_entities": dedup_entities,
        "source_subgraphs": len(loaded),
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
