"""阶段 8：multipart 问答、错误映射、临时文件和媒体访问路由。"""

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from jianghuai_app.media_index import MediaIndexError
from jianghuai_app.routes import multimodal_query as routes
from jianghuai_app.visual_embedding import VisualEmbeddingServiceError
from jianghuai_app.visual_qa import VisualAnswerServiceError
from jianghuai_app.visual_retrieval import VisualQueryInputError, VisualQueryTooLargeError


def _internal_result(answer_markdown="", answer_basis="none"):
    return {
        "retrieval_mode": "visual_only",
        "answer_markdown": answer_markdown,
        "answer_basis": answer_basis,
        "matches": [{
            "id": 123,
            "match_type": "exact",
            "score": 1.0,
            "document_id": 7,
            "source_type": "image",
            "source_file": "设备.md",
            "asset_key": "a" * 64 + ".png",
            "segment_index": None,
            "start_time": None,
            "end_time": None,
            "knowledge_name": "知识库 A",
        }],
    }


class _ASGIClient:
    """避开旧 Starlette TestClient 与新版 httpx 的构造参数冲突。"""

    def __init__(self, app):
        self.app = app

    def request(self, method, url, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(send())

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)


def _client(monkeypatch, handler):
    monkeypatch.setattr(routes, "_knowledge_exists", lambda name: name == "知识库 A")
    monkeypatch.setattr(routes, "run_multimodal_query", handler)
    app = FastAPI()
    app.include_router(routes.router)
    return _ASGIClient(app)


def test_multipart_query_once_and_temporary_file_removed(monkeypatch):
    captured = {}

    def handler(knowledge_name, file_path, **kwargs):
        path = Path(file_path)
        captured.update({"knowledge_name": knowledge_name, "path": path, "data": path.read_bytes(), **kwargs})
        assert path.exists()
        return _internal_result("这是设备。[1]", "visual_and_linked_context")

    client = _client(monkeypatch, handler)
    response = client.post("/multimodal_query", data={
        "knowledge_name": "知识库 A",
        "query": "这是什么？",
        "answer": "true",
        "top_k": "3",
        "score_threshold": "0.7",
    }, files={"file": ("query.png", b"image bytes", "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_mode"] == "visual_only"
    assert body["answer_basis"] == "visual_and_linked_context"
    assert body["matches"] == [{
        "id": "123",
        "match_type": "exact",
        "score": 1.0,
        "source_type": "image",
        "source_file": "设备.png",
        "asset_url": "/visual_asset/%E7%9F%A5%E8%AF%86%E5%BA%93%20A/123",
        "segment_index": None,
        "start_time": None,
        "end_time": None,
    }]
    assert "asset_key" not in body["matches"][0] and "document_id" not in body["matches"][0]
    assert captured["knowledge_name"] == "知识库 A"
    assert captured["data"] == b"image bytes"
    assert captured["query"] == "这是什么？"
    assert captured["answer"] is True and captured["top_k"] == 3
    assert captured["score_threshold"] == 0.7
    assert not captured["path"].exists()


def test_missing_knowledge_and_fastapi_missing_file(monkeypatch):
    client = _client(monkeypatch, lambda *args, **kwargs: pytest.fail("不应执行查询"))
    missing = client.post("/multimodal_query", data={"knowledge_name": "不存在"},
                          files={"file": ("query.png", b"x", "image/png")})
    assert missing.status_code == 404
    no_file = client.post("/multimodal_query", data={"knowledge_name": "知识库 A"})
    assert no_file.status_code == 422


def test_upload_extension_size_and_empty_file_errors(monkeypatch):
    client = _client(monkeypatch, lambda *args, **kwargs: pytest.fail("不应执行查询"))
    unsupported = client.post("/multimodal_query", data={"knowledge_name": "知识库 A"},
                              files={"file": ("query.txt", b"x", "text/plain")})
    assert unsupported.status_code == 400

    monkeypatch.setattr(routes, "MAX_QUERY_IMAGE_BYTES", 3)
    too_large = client.post("/multimodal_query", data={"knowledge_name": "知识库 A"},
                            files={"file": ("query.png", b"1234", "image/png")})
    assert too_large.status_code == 413
    empty = client.post("/multimodal_query", data={"knowledge_name": "知识库 A"},
                        files={"file": ("query.png", b"", "image/png")})
    assert empty.status_code == 400


@pytest.mark.parametrize("exception,status", [
    (VisualQueryInputError("bad media"), 400),
    (VisualQueryTooLargeError("too large"), 413),
    (MediaIndexError("rebuild"), 409),
    (VisualEmbeddingServiceError("embedding down"), 503),
    (VisualAnswerServiceError("vlm down"), 503),
])
def test_component_errors_map_to_contract_status(monkeypatch, exception, status):
    def handler(*args, **kwargs):
        raise exception

    client = _client(monkeypatch, handler)
    response = client.post("/multimodal_query", data={"knowledge_name": "知识库 A"},
                           files={"file": ("query.png", b"x", "image/png")})
    assert response.status_code == status
    assert response.json()["error"] == str(exception)


def test_visual_asset_requires_active_record_in_same_knowledge(monkeypatch, tmp_path):
    asset = tmp_path / ("a" * 64 + ".png")
    asset.write_bytes(b"png")
    monkeypatch.setattr(routes, "_knowledge_exists", lambda name: name == "demo")

    class Index:
        def __init__(self, knowledge_name):
            self.knowledge_name = knowledge_name

        def get(self, record_id):
            if self.knowledge_name == "demo" and record_id == 9:
                return {
                    "source_type": "image", "source_file": "photo.md",
                    "asset_key": asset.name,
                }
            return None

    class Store:
        def __init__(self, knowledge_name):
            assert knowledge_name == "demo"

        def resolve(self, key):
            assert key == asset.name
            return asset

    monkeypatch.setattr(routes, "MediaIndex", Index)
    monkeypatch.setattr(routes, "MediaAssetStore", Store)
    app = FastAPI()
    app.include_router(routes.router)
    client = _ASGIClient(app)
    response = client.get("/visual_asset/demo/9")
    assert response.status_code == 200 and response.content == b"png"
    assert "photo.png" in response.headers["content-disposition"]
    assert client.get("/visual_asset/demo/10").status_code == 404
    assert client.get("/visual_asset/other/9").status_code == 404
