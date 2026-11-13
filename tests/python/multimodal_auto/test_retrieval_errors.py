"""HTTP checks for the empty-graph failure observed during live acceptance."""
import ast
import asyncio
import sys
import types
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from jianghuai_app.retrieval_errors import install_retrieval_error_handlers


@pytest.fixture
def environment(monkeypatch):
    # Execute the actual SDK exception definition without importing model runtimes.
    path = Path(__file__).resolve().parents[3] / "mx_rag/graphrag/graphrag_pipeline.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.ClassDef) and n.name == "GraphRAGError")
    sdk = types.ModuleType("mx_rag.graphrag.graphrag_pipeline")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), sdk.__dict__)
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)
    app = FastAPI()
    install_retrieval_error_handlers(app)
    return app, sdk.GraphRAGError


def response(app, path):
    async def send():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path)
    return asyncio.run(send())


@pytest.mark.parametrize("path", ["/graph_query", "/fusion_query"])
def test_empty_graph_returns_actionable_conflict(environment, path):
    app, error = environment

    @app.post(path)
    async def retrieve():
        raise error("Empty graph, first build the graph")

    result = response(app, path)
    assert result.status_code == 409
    assert result.json()["code"] == "knowledge_graph_not_ready"
    assert "先上传资料" in result.json()["error"]


@pytest.mark.parametrize("path,message", [
    ("/graph_query", "Unexpected SDK failure"),
    ("/normal_query", "Empty graph, first build the graph"),
    ("/unrelated", "Empty graph, first build the graph"),
])
def test_other_failures_keep_existing_server_error(environment, path, message):
    app, error = environment

    @app.post(path)
    async def retrieve():
        raise error(message)

    result = response(app, path)
    assert result.status_code == 500
    assert message not in result.text


def test_successful_retrieval_is_unchanged(environment):
    app, _ = environment
    original = {"answer": "80公里/小时。[1]", "sources": [{"id": "1"}]}

    @app.post("/graph_query")
    async def retrieve():
        return original

    result = response(app, "/graph_query")
    assert result.status_code == 200 and result.json() == original
