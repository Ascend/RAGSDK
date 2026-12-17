"""子图谱列表的目录读取与主图统计。"""

import os
import re
from collections import defaultdict
from typing import Dict, List, NamedTuple

from loguru import logger

from mx_rag.utils.common import read_graph_file


def _safe_filename(file_id: str) -> str:
    """将文件路径/名称转换为安全的文件名（去除路径分隔符与特殊字符）。

    注意这是多对一映射：'a b.md' 与 'a_b.md' 都会得到 'a_b_md'。因此任何
    依赖它的反查都必须用 _resolve_safe_name() 确认唯一性，不能假定安全名
    与原始文件名一一对应。
    """
    base = os.path.basename(file_id)
    name, ext = os.path.splitext(base)
    safe = re.sub(r'[^\w\-]', '_', f"{name}{ext}")
    return safe


def _original_names_by_safe(pipeline) -> Dict[str, List[str]]:
    """从主图 file_id 建立 safe 名 → 原始文件名列表的索引。

    子图谱目录里的文件名是 safe 名，已经丢失了原始信息（'a b.md' 与
    'a_b.md' 在磁盘上就是同一个文件）。主图的 file_id 属性保留原始文件名，
    是唯一能反推的权威来源。
    """
    index: Dict[str, List[str]] = {}
    try:
        for _node_name, node_data in pipeline.graph.get_nodes():
            for fid in str(node_data.get("file_id", "")).split(","):
                fid = fid.strip()
                if not fid:
                    continue
                basename = os.path.basename(fid)
                safe = _safe_filename(basename)
                names = index.setdefault(safe, [])
                if basename not in names:
                    names.append(basename)
    except Exception as e:
        logger.warning(f"failed to build safe-name index from graph: {e}")
    return index


class SafeNameResolution(NamedTuple):
    names: List[str]
    ambiguous: bool


def _resolve_safe_name(pipeline, name: str) -> SafeNameResolution:
    """把一个可能是 safe 名的标识解析为原始文件名。

    Returns:
        SafeNameResolution(names, ambiguous)
        names 为空表示主图里找不到对应文件；长度 >1 表示该 safe 名同时对应
        多个原始文件（如 'a b.md' 与 'a_b.md'），此时不能安全地执行删除。
    """
    basename = os.path.basename(str(name or "").strip())
    if not basename:
        return SafeNameResolution([], False)

    index = _original_names_by_safe(pipeline)
    # 输入本身是原始文件名（带扩展名且能在索引里命中自己）
    exact = [n for names in index.values() for n in names if n == basename]
    if exact:
        return SafeNameResolution([basename], False)

    names = index.get(_safe_filename(basename)) or []
    return SafeNameResolution(list(names), len(names) > 1)


def _match_file_in_relations(file_name: str, file_id: str) -> bool:
    """判断子图谱文件名是否匹配 relations 中的 file_id。

    由于 _safe_filename 会将 '.md' 转为 '_md' 等变换，子图谱列表返回的文件名（如
    '人形机器人_md'）与 relations 中原始的 file_id（如 '人形机器人.md'）存在差异。
    此函数只做精确匹配，避免 'a.md' 命中 'data.md' 这类子串误匹配：
      1. basename 精确匹配
      2. 输入是 safe 名（无扩展名）时，与 file_id 的 safe 版本或反向 _→. 结果精确匹配
      3. file_id 是 safe 名（无扩展名）时，与输入的 safe 版本精确匹配

    两个原始文件名之间只允许 basename 精确相等，避免 'a b.md' 与 'a_b.md'
    被 safe 归一到同一值而误判为同一文件。
    """
    file_basename = os.path.basename(file_id)
    name_basename = os.path.basename(file_name)
    # 策略1：basename 精确匹配
    if name_basename == file_basename:
        return True

    name_has_ext = "." in name_basename
    file_has_ext = "." in file_basename

    # 策略2：输入是 safe 名（无扩展名），file_id 是原始名
    if not name_has_ext:
        if _safe_filename(file_basename) == name_basename:
            return True
        if "_" in name_basename:
            parts = name_basename.rsplit("_", 1)
            restored = parts[0] + "." + parts[1]
            if restored == file_basename:
                return True
        return False

    # 策略3：输入是原始名，file_id 是 safe 名（无扩展名）
    if not file_has_ext:
        return _safe_filename(name_basename) == file_basename

    # 两边都是原始文件名：只允许精确 basename，禁止 safe 归一化跨文件误匹配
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
    changed = False
    # 1. 边：从 file_id 串中摘除目标；摘空则删边
    for u, v, data in pipeline.graph.get_edges():
        fid_val = str(data.get("file_id", ""))
        fid_parts = [f.strip() for f in fid_val.split(",") if f.strip()]
        if not fid_parts:
            continue
        remaining = [f for f in fid_parts if not _match_file_in_relations(file_name, f)]
        if len(remaining) == len(fid_parts):
            continue  # 与该文件无关
        changed = True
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
        changed = True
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

    if not changed:
        return removed_nodes, removed_edges, False

    # 3. 清理悬挂边（端点已被删除的残留边，避免图结构损坏）
    for u, v, _data in list(pipeline.graph.get_edges()):
        if not pipeline.graph.has_node(u) or not pipeline.graph.has_node(v):
            try:
                pipeline.graph.remove_edge(u, v)
                removed_edges += 1
                changed = True
            except Exception:
                pass

    # 4. 清理删除边后产生的孤立节点：若节点的 file_id 仍被其它节点/边引用，
    #    则保留（共享节点）；仅当节点没有任何归属，或所有 file_id 都只在
    #    该节点自身出现时删除，避免历史悬挂节点永久累积。
    file_counts = defaultdict(int)
    for _node, node_data in pipeline.graph.get_nodes():
        for fid in {f.strip() for f in str(node_data.get("file_id", "")).split(",") if f.strip()}:
            file_counts[fid] += 1
    for _u, _v, edge_data in pipeline.graph.get_edges():
        for fid in {f.strip() for f in str(edge_data.get("file_id", "")).split(",") if f.strip()}:
            file_counts[fid] += 1

    for node, data in list(pipeline.graph.get_nodes()):
        try:
            if pipeline.graph.in_degree(node) != 0 or pipeline.graph.out_degree(node) != 0:
                continue
            parts = {f.strip() for f in str(data.get("file_id", "")).split(",") if f.strip()}
            if any(file_counts[fid] > 1 for fid in parts):
                continue
            pipeline.graph.remove_node(node)
            removed_nodes += 1
            changed = True
        except Exception as e:
            logger.warning(f"Failed to remove orphan node '{node}': {e}")

    logger.info(f"Removed {removed_nodes} nodes / {removed_edges} edges for file: {file_name} "
                f"(merged graph partial removal)")
    return removed_nodes, removed_edges, changed


def _load_subgraphs_from_directory(subgraph_dir: str, safe_index: Dict[str, List[str]] | None = None) -> List[dict]:
    """从子图谱目录读取文件列表及节点、边数量。

    磁盘上的文件名是 safe 名，同一个 safe 名可能对应多个原始文件
    （'a b.md' 与 'a_b.md' 都是 'a_b_md'）。安全名本身无法区分这两者，
    因此额外返回 resolved_names / ambiguous，调用方必须检查 ambiguous 再
    执行删除类操作，否则会误伤同名的另一个文件。
    """
    subgraphs = []
    index = safe_index or {}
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
            resolved = index.get(orig_name) or []
            subgraphs.append({
                "file_name": resolved[0] if len(resolved) == 1 else orig_name,
                "safe_name": orig_name,
                "resolved_names": list(resolved),
                "ambiguous": len(resolved) > 1,
                "node_count": node_count,
                "edge_count": edge_count,
            })
    return subgraphs


def _collect_subgraphs_from_main_graph(pipeline) -> List[dict]:
    """从主图的 file_id 属性统计各文件的节点数和边数。"""
    subgraphs = []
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
    return subgraphs
