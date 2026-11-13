"""阶段 2：真实 ASGI/multipart 路由，外部视觉/存储依赖隔离。"""

import asyncio
import importlib.util
import io
import sys
import threading
import types
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, UploadFile

from jianghuai_app import multimodal_auto as auto
from jianghuai_app import routes as routes_package


ROOT = Path(__file__).resolve().parents[3]


def _module(monkeypatch, name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def environment(monkeypatch):
    # 只隔离外部数据库、视觉模型和媒体解码依赖；被测新路由、旧路由的
    # 校验/流式保存/公开响应和实际自动适配均执行真实源码，不替换这些实现。
    index_error = type("MediaIndexError", (RuntimeError,), {})
    query_error = type("VisualQueryInputError", (ValueError,), {})
    large_error = type("VisualQueryTooLargeError", (query_error,), {})
    embed_config_error = type("VisualEmbeddingConfigError", (ValueError,), {})
    embed_input_error = type("VisualEmbeddingInputError", (ValueError,), {})
    embed_service_error = type("VisualEmbeddingServiceError", (RuntimeError,), {})
    answer_config_error = type("VisualAnswerConfigError", (ValueError,), {})
    answer_service_error = type("VisualAnswerServiceError", (RuntimeError,), {})
    _module(monkeypatch, "jianghuai_app.media_index", MediaIndex=Mock(), MediaIndexError=index_error)
    _module(monkeypatch, "jianghuai_app.media_store", MediaAssetStore=Mock(), MediaStoreError=RuntimeError)
    knowledge_store = Mock()
    knowledge_store.check_knowledge_exist.side_effect = lambda name, user: name == "知识库 A" and user == "knowledge_demo"
    _module(monkeypatch, "jianghuai_app.resources", get_knowledge_store=lambda: knowledge_store)
    _module(monkeypatch, "jianghuai_app.visual_embedding",
            VisualEmbeddingConfigError=embed_config_error, VisualEmbeddingInputError=embed_input_error,
            VisualEmbeddingServiceError=embed_service_error)
    runner = Mock(return_value=_result())
    _module(monkeypatch, "jianghuai_app.visual_qa", MAX_QUERY_LENGTH=4000,
            VisualAnswerConfigError=answer_config_error, VisualAnswerServiceError=answer_service_error,
            run_multimodal_query=runner)
    _module(monkeypatch, "jianghuai_app.visual_retrieval",
            MAX_QUERY_IMAGE_BYTES=50 * 1024 * 1024, MAX_QUERY_VIDEO_BYTES=100 * 1024 * 1024,
            VisualQueryInputError=query_error, VisualQueryTooLargeError=large_error)
    legacy = _load("jianghuai_app/routes/multimodal_query.py", "jianghuai_app.routes._auto_test_legacy")
    monkeypatch.setitem(sys.modules, "jianghuai_app.routes.multimodal_query", legacy)
    monkeypatch.setattr(routes_package, "multimodal_query", legacy, raising=False)
    routes = _load("jianghuai_app/routes/multimodal_query_auto.py", "jianghuai_app.routes._auto_test_routes")
    classifier = Mock()
    classifier.classify.return_value = auto.MultimodalIntent.ANSWER
    monkeypatch.setattr(auto, "_configured_intent_client", lambda: classifier)
    app = FastAPI()
    app.include_router(legacy.router)
    app.include_router(routes.router)
    return types.SimpleNamespace(app=app, routes=routes, legacy=legacy, runner=runner,
                                 classifier=classifier, knowledge_store=knowledge_store)


def _result(source_type="image"):
    return {
        "retrieval_mode": "visual_only", "answer_markdown": "这是设备。[1]",
        "answer_basis": "visual_and_linked_context",
        "matches": [{
            "id": 123, "document_id": 7, "match_type": "visual", "score": 0.9,
            "source_type": source_type,
            "source_file": "设备.md" if source_type == "image" else "视频.mp4",
            "asset_key": "a" * 64 + (".png" if source_type == "image" else ".mp4"),
            "segment_index": 2 if source_type == "video" else None,
            "start_time": 10.0 if source_type == "video" else None,
            "end_time": 15.0 if source_type == "video" else None,
        }],
    }


def _post(environment, *, data=None, filename="query.png", content=b"image bytes", path="/multimodal_query_auto", files=True):
    async def send():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=environment.app), base_url="http://test") as client:
            kwargs = {"data": {"knowledge_name": "知识库 A", **(data or {})}}
            if files:
                kwargs["files"] = {"file": (filename, content, "application/octet-stream")}
            return await client.post(path, **kwargs)
    return asyncio.run(send())


@pytest.mark.parametrize("source_type", ["image", "video"])
def test_multipart_uses_real_adapter_and_preserves_public_media_fields(environment, source_type):
    captured = {}

    def runner(knowledge_name, path, **kwargs):
        captured.update(knowledge_name=knowledge_name, path=Path(path), data=Path(path).read_bytes(), **kwargs)
        return _result(source_type)

    environment.runner.side_effect = runner
    response = _post(environment, data={"query": "这是什么？", "top_k": "3", "score_threshold": "0.7"})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "answer" and body["answer_markdown"] == "这是设备。[1]"
    match = body["matches"][0]
    assert match["id"] == "123" and match["source_type"] == source_type
    assert match["asset_url"] == "/visual_asset/%E7%9F%A5%E8%AF%86%E5%BA%93%20A/123"
    assert match["source_file"] == ("设备.png" if source_type == "image" else "视频.mp4")
    if source_type == "video":
        assert (match["segment_index"], match["start_time"], match["end_time"]) == (2, 10.0, 15.0)
    assert not {"asset_key", "document_id"} & match.keys()
    assert captured["data"] == b"image bytes" and captured["answer"] is True
    assert captured["query"] == "这是什么？" and captured["top_k"] == 3 and captured["score_threshold"] == 0.7
    assert not captured["path"].exists() and not captured["path"].parent.exists()
    environment.knowledge_store.check_knowledge_exist.assert_called_once_with("知识库 A", "knowledge_demo")


@pytest.mark.parametrize("intent,answer", [("search_similar", False), ("search_and_answer", True)])
def test_nonempty_query_intent_controls_answer_not_client_flag(environment, intent, answer):
    environment.classifier.classify.return_value = auto.MultimodalIntent(intent)
    response = _post(environment, data={"query": "用户请求", "answer": str(not answer).lower()})
    assert response.status_code == 200 and response.json()["intent"] == intent
    assert environment.runner.call_args.kwargs["answer"] is answer


def test_empty_query_bypasses_model_and_unsupported_does_not_retrieve(environment):
    assert _post(environment).json()["intent"] == "search_similar"
    environment.classifier.classify.assert_not_called()
    assert environment.runner.call_args.kwargs["answer"] is False
    environment.runner.reset_mock()
    environment.classifier.classify.return_value = auto.MultimodalIntent.UNSUPPORTED
    response = _post(environment, data={"query": "找相反颜色的图"})
    assert response.status_code == 200
    assert response.json()["matches"] == [] and response.json()["intent"] == "unsupported"
    assert response.json()["answer_markdown"] == auto.UNSUPPORTED_MESSAGE
    environment.runner.assert_not_called()


@pytest.mark.parametrize("data,status", [
    ({"knowledge_name": "另一用户的库"}, 404),
    ({"knowledge_name": "x" * 1025}, 404),
    ({"query": "x" * 4001}, 400),
    ({"top_k": "0"}, 422), ({"top_k": "21"}, 422), ({"top_k": "1.5"}, 422),
    ({"score_threshold": "-0.1"}, 422), ({"score_threshold": "1.1"}, 422),
    ({"score_threshold": "nan"}, 422), ({"score_threshold": "inf"}, 422),
])
def test_invalid_requests_do_not_call_model_or_retrieval(environment, data, status):
    response = _post(environment, data=data)
    assert response.status_code == status
    environment.classifier.classify.assert_not_called()
    environment.runner.assert_not_called()


def test_missing_file_and_openapi_contract(environment):
    assert _post(environment, files=False).status_code == 422
    schemas = environment.app.openapi()["components"]["schemas"]
    properties = next(schema["properties"] for key, schema in schemas.items()
                      if key.startswith("Body_multimodal_query_auto_"))
    assert set(properties) == {"file", "knowledge_name", "query", "top_k", "score_threshold"}
    assert "answer" not in properties
    environment.runner.assert_not_called()


@pytest.mark.parametrize("filename,content,status", [
    ("q.txt", b"x", 400), ("q.png", b"", 400),
    ("q.png", b"1234", 413), ("q.mp4", b"1234", 413),
])
def test_upload_limits_cleanup_and_close(environment, monkeypatch, filename, content, status):
    monkeypatch.setattr(environment.legacy, "MAX_QUERY_IMAGE_BYTES", 3)
    monkeypatch.setattr(environment.legacy, "MAX_QUERY_VIDEO_BYTES", 3)
    directories, uploads = [], []
    original = environment.legacy._save_query_upload

    async def save(upload, directory):
        directories.append(Path(directory))
        uploads.append(upload)
        return await original(upload, directory)

    monkeypatch.setattr(environment.legacy, "_save_query_upload", save)
    response = _post(environment, filename=filename, content=content)
    assert response.status_code == status
    assert directories and all(not path.exists() for path in directories)
    assert all(upload.file.closed for upload in uploads)
    environment.classifier.classify.assert_not_called()
    environment.runner.assert_not_called()


@pytest.mark.parametrize("exception_name,status", [
    ("VisualQueryInputError", 400), ("VisualQueryTooLargeError", 413),
    ("MediaIndexError", 409), ("VisualEmbeddingInputError", 400),
    ("VisualEmbeddingConfigError", 503), ("VisualEmbeddingServiceError", 503),
    ("VisualAnswerConfigError", 503), ("VisualAnswerServiceError", 503),
])
def test_existing_error_statuses_and_cleanup(environment, monkeypatch, exception_name, status):
    captured = {}
    error = getattr(environment.legacy, exception_name)("组件失败")

    def runner(knowledge, path, **kwargs):
        captured["path"] = Path(path)
        raise error

    environment.runner.side_effect = runner
    response = _post(environment)
    assert response.status_code == status and response.json()["error"] == "组件失败"
    assert not captured["path"].parent.exists()


@pytest.mark.parametrize("error,status,message", [
    (auto.MultimodalIntentServiceError("意图识别失败，请重试"), 503, "意图识别失败，请重试"),
    (TimeoutError("private address"), 503, "多模态查询超时，请重试"),
    (RuntimeError("private path"), 500, "多模态查询失败"),
])
def test_classifier_errors_close_file_remove_temporary_and_hide_internal_details(environment, monkeypatch, error, status, message):
    uploads, directories = [], []
    original = environment.legacy._save_query_upload

    async def save(upload, directory):
        uploads.append(upload)
        directories.append(Path(directory))
        return await original(upload, directory)

    monkeypatch.setattr(environment.legacy, "_save_query_upload", save)
    environment.classifier.classify.side_effect = error
    response = _post(environment, data={"query": "这是什么"})
    assert response.status_code == status and response.json()["error"] == message
    assert all(upload.file.closed for upload in uploads)
    assert all(not directory.exists() for directory in directories)
    environment.runner.assert_not_called()


def test_knowledge_store_failure_closes_upload(environment):
    async def execute():
        file = UploadFile(io.BytesIO(b"x"), filename="q.png")
        environment.knowledge_store.check_knowledge_exist.side_effect = RuntimeError("private db")
        response = await environment.routes.multimodal_query_auto(
            file=file, knowledge_name="知识库 A", query="", top_k=5, score_threshold=0.5)
        assert response.status_code == 500 and file.file.closed
        assert b"private db" not in response.body
    asyncio.run(execute())


def test_cancelled_request_keeps_media_until_worker_finishes(environment):
    started, release = threading.Event(), threading.Event()
    captured = {}

    def runner(knowledge, path, **kwargs):
        captured["path"] = Path(path)
        started.set()
        assert release.wait(5), "测试工作线程未及时释放"
        assert Path(path).read_bytes() == b"video"
        return _result("video")

    environment.runner.side_effect = runner

    async def execute():
        file = UploadFile(io.BytesIO(b"video"), filename="q.mp4")
        task = asyncio.create_task(environment.routes.multimodal_query_auto(
            file=file, knowledge_name="知识库 A", query="", top_k=5, score_threshold=0.5))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            await asyncio.sleep(0)
            assert captured["path"].exists()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not captured["path"].parent.exists() and file.file.closed
    asyncio.run(execute())


def test_old_endpoint_keeps_answer_flag_and_response_contract(environment):
    response = _post(environment, path="/multimodal_query", data={"query": "这是什么", "answer": "false"})
    assert response.status_code == 200 and "intent" not in response.json()
    assert environment.runner.call_args.kwargs["answer"] is False
    environment.classifier.classify.assert_not_called()


def test_startup_diff_is_only_new_adapter_registration():
    # 不导入真实启动入口；移除新路由和错误边界注册后与基线原文逐字相同。
    import hashlib
    baseline = __import__("json").loads((ROOT / "docs/multimodal_integration_baseline.json").read_text(encoding="utf-8"))
    source = (ROOT / "dify_graph_jianghuai.py").read_text(encoding="utf-8")
    additions = [
        "from jianghuai_app.routes.multimodal_query_auto import router as multimodal_query_auto_router\n",
        "app.include_router(multimodal_query_auto_router)\n",
        "from jianghuai_app.retrieval_errors import install_retrieval_error_handlers\n",
        "install_retrieval_error_handlers(app)\n",
    ]
    for addition in additions:
        assert source.count(addition) == 1
        source = source.replace(addition, "")
    assert hashlib.sha256(source.encode()).hexdigest() == baseline["allowed_integration_files"]["dify_graph_jianghuai.py"]["sha256_lf"]
