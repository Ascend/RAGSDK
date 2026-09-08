"""检索片段的公共重排、筛选与空分数回退逻辑。"""

from typing import List

from loguru import logger

from .runtime import _config_manager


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
    scores = reranker.rerank(query, chunks)
    final_contexts = []
    for idx, score in enumerate(scores):
        if score >= score_threshold:
            final_contexts.append((chunks[idx], score))

    final_contexts = sorted(final_contexts, key=lambda x: x[1], reverse=True)[:top_k]
    # 回退在截取之后执行：空分数保留全部召回片段，不受 top_k 限制。
    return _fallback_contexts(final_contexts, chunks, scores, mode)
