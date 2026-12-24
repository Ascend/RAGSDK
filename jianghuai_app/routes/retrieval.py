"""图谱、普通及融合检索接口。"""

from typing import Optional

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from mx_rag.graphrag.config_manager import (
    QUERY_ENTITY_EXACT_PROMPT_DEFAULT,
    TEXT_RAG_TEMPLATE_DEFAULT,
)

from ..model_clients import _query_llm_answer
from ..pipelines import get_pipeline
from ..retrieval import retrieve_similarity_docs
from ..multimodal_rag import (
    _citation_prompt,
    _coalesce_media_sources,
    _normalize_source,
    _query_response,
    _rerank_sources,
)
from ..runtime import _config_manager


router = APIRouter()


def _candidate_top_k(top_k: int) -> int:
    """Over-fetch before media grouping, then trim back to the requested top_k."""
    return min(max(top_k * 2, top_k + 8), 100)


class RetrievalParam(BaseModel):
    query: str
    knowledge_name: str = "test"
    retrieval_setting: Optional[dict] = {"top_k": 5, "score_threshold": 0.6, "subgraph_depth": 3}


@router.post("/graph_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))
    score_threshold = arg.retrieval_setting.get("score_threshold", 0.6)
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 3)
    batch_size = int(arg.retrieval_setting.get("batch_size", 16))
    candidate_k = _candidate_top_k(top_k)

    pipeline = get_pipeline(arg.knowledge_name)

    prompts_cfg = _config_manager.load_prompts()

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=candidate_k,
                                                 reranker_top_k=candidate_k,
                                                 subgraph_depth=subgraph_depth,
                                                 batch_size=batch_size,
                                                 use_text=False,
                                                 entity_extract_prompt=QUERY_ENTITY_EXACT_PROMPT_DEFAULT)

    graph_items = [{"content": info.get("content", ""), "metadata": info.get("metadata", {})}
                   for info in sub_graph["chunks"] if info.get("content")]
    ranked = _rerank_sources(arg.query, graph_items, candidate_k, score_threshold, "graph_query")
    final_contexts = [_normalize_source(item["content"], item.get("metadata"), item.get("score", 0), index,
                                         arg.knowledge_name) for index, item in enumerate(ranked, start=1)]
    final_contexts = _coalesce_media_sources(final_contexts, top_k)
    logger.info(f"---------------raw_chunks:{len(graph_items)}  reranker chunks:{len(final_contexts)}")

    # 使用可能自定义的 RAG Template
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = _citation_prompt(final_contexts, arg.query, rag_template)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content=_query_response(response, final_contexts, arg.knowledge_name))


@router.post("/normal_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    candidate_k = _candidate_top_k(top_k)
    q_docs = retrieve_similarity_docs(arg.query, candidate_k, score_threshold, arg.knowledge_name)
    source_items = [{"content": doc.page_content, "metadata": doc.metadata} for doc in q_docs]
    ranked = _rerank_sources(arg.query, source_items, candidate_k, score_threshold, "normal_query")
    final_contexts = [_normalize_source(item["content"], item.get("metadata"), item.get("score", 0), index,
                                         arg.knowledge_name) for index, item in enumerate(ranked, start=1)]
    final_contexts = _coalesce_media_sources(final_contexts, top_k)
    logger.info(f"---------------raw_chunks:{len(source_items)}  reranker chunks:{len(final_contexts)}")

    pipeline = get_pipeline(arg.knowledge_name)
    # 使用可能自定义的 RAG Template
    prompts_cfg = _config_manager.load_prompts()
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = _citation_prompt(final_contexts, arg.query, rag_template)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content=_query_response(response, final_contexts, arg.knowledge_name))


@router.post("/fusion_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    candidate_k = _candidate_top_k(top_k)
    q_docs = retrieve_similarity_docs(arg.query, candidate_k, score_threshold, arg.knowledge_name)

    pipeline = get_pipeline(arg.knowledge_name)
    prompts_cfg = _config_manager.load_prompts()
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 3)
    batch_size = int(arg.retrieval_setting.get("batch_size", 64))
    use_semantic_triples = bool(arg.retrieval_setting.get("use_semantic_triples", True))

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=candidate_k,
                                                 reranker_top_k=candidate_k,
                                                 subgraph_depth=subgraph_depth,
                                                 batch_size=batch_size,
                                                 use_semantic_triples=use_semantic_triples,
                                                 use_text=False,
                                                 entity_extract_prompt=QUERY_ENTITY_EXACT_PROMPT_DEFAULT)

    graph_items = [{"content": info.get("content", ""), "metadata": info.get("metadata", {})}
                   for info in sub_graph["chunks"] if info.get("content")]
    source_items = graph_items + [{"content": doc.page_content, "metadata": doc.metadata} for doc in q_docs]
    ranked = _rerank_sources(arg.query, source_items, candidate_k, score_threshold, "fusion_query")
    final_contexts = [_normalize_source(item["content"], item.get("metadata"), item.get("score", 0), index,
                                         arg.knowledge_name) for index, item in enumerate(ranked, start=1)]
    final_contexts = _coalesce_media_sources(final_contexts, top_k)
    logger.info(f"---------------raw_chunks:{len(source_items)}  reranker chunks:{len(final_contexts)}")

    # 使用可能自定义的 RAG Template
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = _citation_prompt(final_contexts, arg.query, rag_template)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content=_query_response(response, final_contexts, arg.knowledge_name))
