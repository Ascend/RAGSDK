"""子图谱列表的目录读取与主图统计。"""

import os
import re
from collections import defaultdict
from typing import List

from loguru import logger

from mx_rag.utils.common import read_graph_file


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


def _load_subgraphs_from_directory(subgraph_dir: str) -> List[dict]:
    """从子图谱目录读取文件列表及节点、边数量。"""
    subgraphs = []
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
