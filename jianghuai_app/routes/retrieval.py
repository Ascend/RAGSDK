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

from ..model_clients import get_reranker, _query_llm_answer
from ..pipelines import get_pipeline
from ..retrieval import retrieve_similarity_docs, _rerank_contexts
from ..runtime import _config_manager


router = APIRouter()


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

    pipeline = get_pipeline(arg.knowledge_name)

    prompts_cfg = _config_manager.load_prompts()

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=top_k,
                                                 reranker_top_k=top_k,
                                                 subgraph_depth=subgraph_depth,
                                                 batch_size=batch_size,
                                                 use_text=False,
                                                 entity_extract_prompt=QUERY_ENTITY_EXACT_PROMPT_DEFAULT)

    graph_chunks = [info['content'] for info in sub_graph['chunks']]
    final_contexts = _rerank_contexts(
        arg.query, graph_chunks, top_k, score_threshold, "graph_query",
        reranker=get_reranker(),
    )
    logger.info(f"---------------raw_chunks:{len(graph_chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([context[0] for context in final_contexts])

    # 使用可能自定义的 RAG Template
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = rag_template.format(context=knowledge_context, question=arg.query)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content={"answer": response, "chunks":final_contexts})


@router.post("/normal_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold, arg.knowledge_name)
    chunks = [doc.page_content for doc in q_docs]
    chunks = list(set(chunks))

    final_contexts = _rerank_contexts(
        arg.query, chunks, top_k, score_threshold, "normal_query",
        reranker=get_reranker(),
    )
    logger.info(f"---------------raw_chunks:{len(chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([context[0] for context in final_contexts])

    pipeline = get_pipeline(arg.knowledge_name)
    # 使用可能自定义的 RAG Template
    prompts_cfg = _config_manager.load_prompts()
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = rag_template.format(context=knowledge_context, question=arg.query)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content={"answer": response, "chunks":final_contexts})


@router.post("/fusion_query")
async def retrieve(arg: RetrievalParam):
    logger.info(f"doing retrieval, knowledge_name: {arg.knowledge_name}")

    top_k = int(arg.retrieval_setting.get("top_k", 5))

    try:
        score_threshold = arg.retrieval_setting.get("score_threshold", 0.5)
    except (ValueError, TypeError):
        score_threshold = 0.5

    q_docs = retrieve_similarity_docs(arg.query, top_k, score_threshold, arg.knowledge_name)

    pipeline = get_pipeline(arg.knowledge_name)
    prompts_cfg = _config_manager.load_prompts()
    subgraph_depth = arg.retrieval_setting.get("subgraph_depth", 3)
    batch_size = int(arg.retrieval_setting.get("batch_size", 64))
    use_semantic_triples = bool(arg.retrieval_setting.get("use_semantic_triples", True))

    sub_graph = pipeline.retrieve_graph_with_ppr(question=arg.query,
                                                 similarity_tail_threshold=score_threshold,
                                                 retrieval_top_k=top_k,
                                                 reranker_top_k=top_k,
                                                 subgraph_depth=subgraph_depth,
                                                 batch_size=batch_size,
                                                 use_semantic_triples=use_semantic_triples,
                                                 use_text=False,
                                                 entity_extract_prompt=QUERY_ENTITY_EXACT_PROMPT_DEFAULT)

    graph_chunks = [info['content'] for info in sub_graph['chunks']]

    chunks = graph_chunks + [doc.page_content for doc in q_docs]
    chunks = list(set(chunks))

    final_contexts = _rerank_contexts(
        arg.query, chunks, top_k, score_threshold, "fusion_query",
        reranker=get_reranker(),
    )
    logger.info(f"---------------raw_chunks:{len(chunks)}  reranker chunks:{len(final_contexts)}")
    knowledge_context = "\n\n".join([ context[0] for context in final_contexts])

    # 使用可能自定义的 RAG Template
    rag_template = prompts_cfg.get("retrieval", {}).get("rag_template", TEXT_RAG_TEMPLATE_DEFAULT)
    prompt = rag_template.format(context=knowledge_context, question=arg.query)
    # 回答生成：优先使用配置的检索问答模型，未配置时回退到默认 LLM（原流程）
    response = _query_llm_answer(prompt, pipeline.primary_llm)

    return JSONResponse(content={"answer": response, "chunks": final_contexts})
