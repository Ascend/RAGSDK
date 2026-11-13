"""Map known retrieval preconditions without changing retrieval implementations."""

from fastapi import FastAPI, Request
from starlette.responses import JSONResponse


def install_retrieval_error_handlers(app: FastAPI) -> None:
    # The SDK is already initialized by the application entry point.
    from mx_rag.graphrag.graphrag_pipeline import GraphRAGError

    async def graph_not_ready(request: Request, exc: GraphRAGError):
        if (request.url.path in {"/graph_query", "/fusion_query"}
                and str(exc) == "Empty graph, first build the graph"):
            return JSONResponse(status_code=409, content={
                "error": "知识库尚未建图，请先上传资料并完成入库，再使用图谱或融合检索。",
                "code": "knowledge_graph_not_ready",
            })
        # Preserve existing handling for unrelated SDK failures and routes.
        raise exc

    app.add_exception_handler(GraphRAGError, graph_not_ready)
