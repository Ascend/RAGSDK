"""GraphRAG Pipeline 的创建与按知识库缓存。"""

import os
import re
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from loguru import logger

from mx_rag.graphrag import GraphRAGPipeline

from .model_clients import get_embedding, get_embedding_dim, get_llms
from .resources import (
    get_graph_concept_vector_store,
    get_graph_node_vector_store,
    get_graph_triple_vector_store,
    get_graph_triples_chunks_store,
)
from .runtime import WORK_DIR


@dataclass
class _CachedPipeline:
    """缓存项：Pipeline 及其创建时看到的图谱文件指纹。"""

    pipeline: "GraphRAGPipeline"
    signature: Optional[Tuple[int, int, int]]


# 字典锁只保护缓存读写；每知识库一把锁保护耗时重建。
_pipeline_cache: Dict[str, _CachedPipeline] = {}
_pipeline_cache_lock = threading.Lock()
_pipeline_cache_generation = 0
_pipeline_locks: Dict[str, threading.Lock] = {}
_pipeline_locks_guard = threading.Lock()


def _pipeline_lock(knowledge_name: str) -> threading.Lock:
    """按需返回知识库维度的重建锁。"""
    with _pipeline_locks_guard:
        return _pipeline_locks.setdefault(knowledge_name, threading.Lock())


def _graph_name(knowledge_name: str) -> str:
    """知识库对应的图谱名；不同知识库的图谱文件相互隔离。"""
    safe_kb = re.sub(r'\W', '_', knowledge_name)
    return f"dify_graph_{safe_kb}"


def _graph_save_path(knowledge_name: str) -> str:
    """在不构造 Pipeline 的前提下推导图谱文件路径，用于构造前后采样指纹。"""
    return os.path.join(os.path.abspath(WORK_DIR), f"{_graph_name(knowledge_name)}.json")


def init_global_pipeline(knowledge_name: str):
    llms = get_llms()
    # 模型
    # rerank_model = get_reranker()
    embedding_model = get_embedding()
    if not os.path.lexists(WORK_DIR):
        os.makedirs(WORK_DIR)
    graph_name = _graph_name(knowledge_name)
    return GraphRAGPipeline(
        os.path.abspath(WORK_DIR), llms, embedding_model, get_embedding_dim(),
        # rerank_model=rerank_model,
        graph_name=graph_name,
        node_vector_store=get_graph_node_vector_store(knowledge_name),
        triples_vector_store=get_graph_triple_vector_store(knowledge_name),
        triples_chunks_store=get_graph_triples_chunks_store(knowledge_name),
        concept_vector_store=get_graph_concept_vector_store(knowledge_name),
    )


def _signature_from_path(graph_path: str) -> Optional[Tuple[int, int, int]]:
    """按路径返回图谱文件指纹；文件不存在时返回 None。"""
    try:
        st = os.stat(graph_path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _graph_signature(pipeline: "GraphRAGPipeline") -> Optional[Tuple[int, int, int]]:
    """用 stat 元数据生成 NetworkX 图文件指纹；其他图类型返回 None。"""
    if getattr(pipeline, "graph_type", "networkx") != "networkx":
        return None
    return _signature_from_path(pipeline.graph_save_path)


def _cached_pipeline(knowledge_name: str) -> Optional["GraphRAGPipeline"]:
    """返回指纹仍与磁盘一致的缓存实例；需要重建时返回 None。"""
    entry = _pipeline_cache.get(knowledge_name)
    if entry is not None and entry.signature == _graph_signature(entry.pipeline):
        return entry.pipeline
    return None


def get_pipeline(knowledge_name: str):
    """返回与磁盘图谱一致的 Pipeline；构造期间图谱或配置变化时不写旧缓存。"""
    pipeline = _cached_pipeline(knowledge_name)
    if pipeline is not None:
        return pipeline

    with _pipeline_lock(knowledge_name):
        pipeline = _cached_pipeline(knowledge_name)  # double-check
        if pipeline is not None:
            return pipeline

        graph_path = _graph_save_path(knowledge_name)
        entry = _pipeline_cache.get(knowledge_name)
        old_signature = entry.signature if entry is not None else None

        for _ in range(2):
            with _pipeline_cache_lock:
                generation = _pipeline_cache_generation
            signature_before = _signature_from_path(graph_path)
            try:
                pipeline = init_global_pipeline(knowledge_name)
            except Exception:
                with _pipeline_cache_lock:
                    _pipeline_cache.pop(knowledge_name, None)
                raise
            signature_after = _graph_signature(pipeline)
            if (getattr(pipeline, "graph_type", "networkx") == "networkx"
                    and signature_before != signature_after):
                logger.warning(
                    "Graph file changed while loading pipeline, retrying: "
                    "knowledge={}, graph_signature={} -> {}",
                    knowledge_name, signature_before, signature_after,
                )
                continue
            with _pipeline_cache_lock:
                if generation == _pipeline_cache_generation:
                    _pipeline_cache[knowledge_name] = _CachedPipeline(pipeline, signature_after)
                    break
            logger.warning(
                "Pipeline cache cleared while loading, retrying: knowledge={}", knowledge_name,
            )
        else:
            # 持续变化时返回本次实例但不缓存，由下一次请求重新加载。
            logger.warning(
                "Pipeline state kept changing while loading, skip caching: knowledge={}", knowledge_name,
            )
            with _pipeline_cache_lock:
                _pipeline_cache.pop(knowledge_name, None)
            return pipeline

        if entry is not None:
            logger.info(
                "Pipeline cache invalidated: knowledge={}, graph_signature={} -> {}",
                knowledge_name, old_signature, signature_after,
            )
        return pipeline


def refresh_pipeline_cache(knowledge_name: str,
                           pipeline: "GraphRAGPipeline") -> None:
    """同步写者指纹；缓存已被其他实例替换时将其移除。"""
    with _pipeline_cache_lock:
        entry = _pipeline_cache.get(knowledge_name)
        if entry is None:
            return
        if entry.pipeline is pipeline:
            entry.signature = _graph_signature(pipeline)
        else:
            _pipeline_cache.pop(knowledge_name, None)


def remove_pipeline_cache(knowledge_name: str) -> None:
    """移除指定知识库的 Pipeline 缓存；缓存不存在时保持静默。"""
    with _pipeline_cache_lock:
        _pipeline_cache.pop(knowledge_name, None)


def clear_pipeline_cache() -> None:
    """清空缓存并递增代际，阻止进行中的旧配置构造重新写回。"""
    global _pipeline_cache_generation
    with _pipeline_cache_lock:
        _pipeline_cache.clear()
        _pipeline_cache_generation += 1
