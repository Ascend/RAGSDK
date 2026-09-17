"""检索召回、向量维度检查、重排筛选与故障回退逻辑。"""

from http import HTTPStatus
from typing import List, Optional

from fastapi import HTTPException
from loguru import logger
from pymilvus import DataType, MilvusClient

from mx_rag.retrievers import FullTextRetriever, Retriever

from .model_clients import get_embedding, get_embedding_dim
from .resources import get_chunk_store, get_chunk_vector_store
from .runtime import _config_manager, _get_milvus_url


def _get_collection_dim(milvus_client, collection_name: str) -> Optional[int]:
    """读取 Milvus 集合的向量维度（首个 FLOAT/BINARY_VECTOR 字段的 dim）；读取失败返回 None。

    兼容 pymilvus 各版本 describe_collection 返回形态：
    CollectionSchema 对象（FieldSchema.dtype/.params）或 dict（fields[].dtype|type/.params）。
    """
    try:
        schema = milvus_client.describe_collection(collection_name)
    except Exception as e:
        logger.warning(f"describe_collection failed for {collection_name}: {e}")
        return None
    fields = getattr(schema, "fields", None)
    if not fields and isinstance(schema, dict):
        fields = schema.get("fields")
    if not fields:
        return None
    for f in fields:
        dtype = getattr(f, "dtype", None)
        if dtype is None and isinstance(f, dict):
            dtype = f.get("dtype") or f.get("type")  # 不同版本键名可能为 dtype/type
        try:
            dtype_val = int(dtype) if dtype is not None else None
        except (TypeError, ValueError):
            dtype_val = None
        if dtype_val in (int(DataType.FLOAT_VECTOR), int(DataType.BINARY_VECTOR)):
            params = getattr(f, "params", None)
            if params is None and isinstance(f, dict):
                params = f.get("params")
            dim = (params or {}).get("dim")
            if dim:
                return int(dim)
    return None


def _milvus_dim_error_message(e: Exception) -> Optional[str]:
    """将 Milvus 向量维度不匹配异常转换为中文提示；非维度问题返回 None（继续原异常）。"""
    msg = str(e)
    if "dimension mismatch" in msg or "dimension is not equal" in msg:
        return ("知识库向量集合维度与当前 Embedding 模型维度不一致，检索无法执行。"
                "请恢复原来的 Embedding 模型配置，或删除知识库后重新上传文档构建。"
                f"（Milvus: {msg[:120]}）")
    return None


def _check_vector_dim_mismatch(knowledge_name: str) -> Optional[str]:
    """检查知识库主向量集合维度与当前 Embedding 模型维度是否一致。

    背景：Milvus 集合维度在首次创建时固定（create_collection 对已存在集合直接跳过），
    若用户修改了 Embedding 模型配置（模型输出维度变化），检索时查询向量维度
    与集合维度不一致会抛 "vector dimension mismatch"（500 内部错误）。

    本检查在检索前执行：维度一致返回 None（正常流程零影响）；
    不一致返回中文提示（含两个集合的实际维度与处理建议）。
    """
    try:
        collection_name = f"{knowledge_name}_chunk_vector"
        milvus_client = MilvusClient(_get_milvus_url())
        if not milvus_client.has_collection(collection_name):
            return None  # 集合不存在（未入库），首次检索会按当前维度创建
        col_dim = _get_collection_dim(milvus_client, collection_name)
        if col_dim is None:
            logger.warning(f"[向量维度检查] 无法读取集合 {collection_name} 的维度，跳过预检查")
            return None  # 读取失败不阻塞检索（由 invoke 层的 MilvusException 兜底转换）
        cur_dim = get_embedding_dim()
        if col_dim != cur_dim:
            logger.warning(f"[向量维度不匹配] knowledge={knowledge_name}, collection={collection_name}, "
                           f"collection_dim={col_dim}, embedding_dim={cur_dim}")
            return (f"知识库向量集合维度（{col_dim}）与当前 Embedding 模型维度（{cur_dim}）不一致，"
                    f"检索无法执行。请恢复原来的 Embedding 模型配置，"
                    f"或删除知识库「{knowledge_name}」后重新上传文档构建。")
    except Exception as e:
        logger.warning(f"check vector dim failed: {e}")
    return None


def retrieve_similarity_docs(query, top_k, score_threshold, knowledge_name: str):
    # 检索前检查向量集合维度与当前 Embedding 模型维度是否一致：
    # 维度不匹配时 Milvus 直接抛 "vector dimension mismatch"（500），此处提前给出明确提示
    dim_msg = _check_vector_dim_mismatch(knowledge_name)
    if dim_msg:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=dim_msg)
    # 获取embedding对象
    emb = get_embedding()
    # 获取文本和向量数据库对象
    chunk_store = get_chunk_store(knowledge_name)
    vector_store = get_chunk_vector_store(knowledge_name)
    # 配置向量检索器，
    dense_retriever = Retriever(
        vector_store=vector_store,
        document_store=chunk_store,
        embed_func=emb.embed_documents,
        k=top_k,
        score_threshold=score_threshold,
    )

    # 调用检索器从向量数据库中查找出和query最相近的tok个文档chunk
    # 兜底：即使预检查未拦截（如集合维度读取失败），Milvus 抛出的维度不匹配异常
    # 也转换为 400 中文提示，避免 500 内部错误
    try:
        dense_res = dense_retriever.invoke(query)
    except Exception as e:
        dim_msg = _milvus_dim_error_message(e)
        if dim_msg:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=dim_msg)
        raise

    # 配置全文检索器，其实现原理为BM25检索
    full_text_retriever = FullTextRetriever(document_store=chunk_store, k=top_k)

    full_text_res = full_text_retriever.invoke(query)

    # 合并检索结果
    docs = dense_res + full_text_res

    # 两路检索，可能检索到重复的片段，去重处理
    contents = set()
    new_docs = []
    for doc in docs:
        if doc.page_content not in contents:
            new_docs.append(doc)
            contents.add(doc.page_content)

    logger.info("retrieve similarity chunks from knowledge successfully")
    return new_docs


def _fallback_contexts(final_contexts: list, raw_chunks: list, scores, mode: str) -> list:
    """Reranker 服务不可达（返回空分数数组）时回退使用全部召回片段（降级容错）。

    仅当 `scores` 为空数组（服务失败特征：连接被拒/超时等）时回退，避免回答上下文为空。
    注意与「分数全部低于 score_threshold」区分：后者 scores 非空（服务正常），
    过滤后为空是用户的阈值语义，必须保持为空（不塞回低相关片段）。
    回退的片段无真实分数，统一标记 score=0.0（前端展示为"未评分"）。
    """
    if len(scores) > 0 or not raw_chunks:
        return final_contexts
    # 诊断增强：打印 Reranker 配置与排查指引，便于定位服务不可达原因
    try:
        _rcfg = _config_manager.get_reranker_config()
        _rerank_hint = f"url={_rcfg.get('url')}, model_name={_rcfg.get('model_name')}"
    except Exception:
        _rerank_hint = "url 读取失败"
    logger.warning(f"[{mode}] Reranker 未返回有效分数（服务不可达），"
                   f"回退使用全部 {len(raw_chunks)} 个召回片段（score=0.0，未评分）。"
                   f"Reranker 配置: {_rerank_hint}；"
                   f"请确认 Reranker 服务已启动且地址正确（可用面板「测试后端连接」验证）")
    return [(c, 0.0) for c in raw_chunks]


def _rerank_contexts(query: str, chunks: List[str], top_k: int,
                     score_threshold: float, mode: str, *, reranker) -> list:
    """重排召回片段并按阈值筛选；空分数时沿用全部片段回退规则。"""
    if not chunks:
        # 空召回（知识库无数据/集合未加载/召回分均低于阈值）：rerank 参数校验不允许
        # 空列表（length >= 1），直接跳过重排返回空上下文，避免检索接口 500
        logger.warning(f"[{mode}] 召回结果为空（0 个片段），跳过重排，返回空上下文")
        return []
    scores = reranker.rerank(query, chunks)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((chunks[idx], score))

    final_contexts = sorted(final_contexts, key=lambda x: x[1], reverse=True)[:top_k]
    # 回退在截取之后执行：空分数保留全部召回片段，不受 top_k 限制。
    return _fallback_contexts(final_contexts, chunks, scores, mode)
