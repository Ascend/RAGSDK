"""子图谱列表的目录读取与主图统计。"""

import os
from collections import defaultdict
from typing import List

from loguru import logger

from mx_rag.utils.common import read_graph_file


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
