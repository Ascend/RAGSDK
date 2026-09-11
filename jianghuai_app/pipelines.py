"""GraphRAG Pipeline 的创建与按知识库缓存。"""

import os
import re
from typing import Dict

from mx_rag.graphrag import GraphRAGPipeline

from .model_clients import get_embedding, get_embedding_dim, get_llms
from .resources import (
    get_graph_concept_vector_store,
    get_graph_node_vector_store,
    get_graph_triple_vector_store,
    get_graph_triples_chunks_store,
)
from .runtime import WORK_DIR


# 缓存：knowledge_name -> GraphRAGPipeline 实例
_pipeline_cache: Dict[str, "GraphRAGPipeline"] = {}


def init_global_pipeline(knowledge_name: str):
    llms = get_llms()
    # 模型
    # rerank_model = get_reranker()
    embedding_model = get_embedding()
    if not os.path.lexists(WORK_DIR):
        os.makedirs(WORK_DIR)
    # Pipeline：使用知识库专属 graph_name，确保不同知识库的图谱文件相互隔离
    safe_kb = re.sub(r'\W', '_', knowledge_name)
    graph_name = f"dify_graph_{safe_kb}"
    pipeline = GraphRAGPipeline(
        os.path.abspath(WORK_DIR), llms, embedding_model, get_embedding_dim(),
        # rerank_model=rerank_model,
        graph_name=graph_name,
        node_vector_store=get_graph_node_vector_store(knowledge_name),
        triples_vector_store=get_graph_triple_vector_store(knowledge_name),
        triples_chunks_store=get_graph_triples_chunks_store(knowledge_name),
        concept_vector_store=get_graph_concept_vector_store(knowledge_name),
    )
    return pipeline


def get_pipeline(knowledge_name: str):
    """按 knowledge_name 获取（必要时创建并缓存）GraphRAGPipeline 实例。"""
    if knowledge_name not in _pipeline_cache:
        _pipeline_cache[knowledge_name] = init_global_pipeline(knowledge_name)
    return _pipeline_cache[knowledge_name]


def remove_pipeline_cache(knowledge_name: str) -> None:
    """移除指定知识库的 Pipeline 缓存；缓存不存在时保持静默。"""
    _pipeline_cache.pop(knowledge_name, None)


def clear_pipeline_cache() -> None:
    """清空全部 Pipeline 缓存，使后续请求按最新配置重新创建。"""
    _pipeline_cache.clear()
