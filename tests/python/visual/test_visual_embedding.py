"""阶段 2：视觉服务配置与图片编码客户端的离线测试。"""

import io
import json

import httpx
import pytest
from PIL import Image

from jianghuai_app.visual_embedding import (
    MAX_BATCH_IMAGES,
    VisualEmbeddingClient,
    VisualEmbeddingConfigError,
    VisualEmbeddingInputError,
    VisualEmbeddingServiceError,
    VisualEmbeddingSettings,
)
from mx_rag.graphrag.config_manager import ConfigManager


def _image_bytes(color=(255, 0, 0), format="PNG"):
    output = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(output, format=format)
    return output.getvalue()


def _settings(**overrides):
    config = {
        "visual_embedding_url": "http://clip.example/encode",
        "visual_embedding_model_id": "clip-v1",
        "visual_embedding_token": "secret",
        "visual_embedding_timeout": 10,
    }
    config.update(overrides)
    return VisualEmbeddingSettings.from_multimodal_config(config)


def test_config_persists_independently_of_text_embedding(tmp_path):
    manager = ConfigManager(str(tmp_path))
    before = manager.load_runtime_config()
    multimodal = before["multimodal"]
    multimodal.update({
        "visual_embedding_url": "http://clip.example/encode",
        "visual_embedding_model_id": "clip-v1",
        "visual_embedding_timeout": 10,
    })
    saved = manager.save_runtime_config("multimodal", multimodal)
    assert saved["embedding"] == before["embedding"]
    assert ConfigManager(str(tmp_path)).get_multimodal_config()["visual_embedding_model_id"] == "clip-v1"


def test_runtime_config_rejects_invalid_visual_fields(tmp_path):
    manager = ConfigManager(str(tmp_path))
    multimodal = manager.get_multimodal_config()
    multimodal["visual_embedding_url"] = "not-a-url"
    with pytest.raises(ValueError, match="visual_embedding_url"):
        manager.save_runtime_config("multimodal", multimodal)
    multimodal["visual_embedding_url"] = "http://clip.example/encode"
    multimodal["visual_embedding_model_id"] = "   "
    with pytest.raises(ValueError, match="visual_embedding_model_id"):
        manager.save_runtime_config("multimodal", multimodal)


@pytest.mark.parametrize("overrides", [
    {"visual_embedding_url": ""},
    {"visual_embedding_model_id": ""},
    {"visual_embedding_timeout": 0},
    {"visual_embedding_token": "x" * 129},
])
def test_incomplete_or_invalid_config_is_rejected(overrides):
    with pytest.raises(VisualEmbeddingConfigError):
        _settings(**overrides)


def test_batch_request_matches_existing_clip_protocol_and_auth():
    captured = []

    def respond(request):
        captured.append(request)
        payload = json.loads(request.content)
        assert payload["parameters"] == {"drop_image_content": True}
        assert len(payload["data"]) == 2
        assert all(set(item) == {"blob"} for item in payload["data"])
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]})

    client = VisualEmbeddingClient(_settings(), transport=httpx.MockTransport(respond))
    vectors = client.embed_images([_image_bytes(), _image_bytes((0, 0, 255), "JPEG")])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert captured[0].headers["Authorization"] == "Bearer secret"
    assert str(captured[0].url) == "http://clip.example/encode"


def test_vllm_image_embedding_protocol_and_batch():
    captured = []

    def respond(request):
        captured.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "Qwen3-VL-Embedding-2B"
        assert payload["encoding_format"] == "float"
        assert len(payload["messages"]) == 1
        image = payload["messages"][0]["content"][0]
        assert image["type"] == "image_url"
        assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return httpx.Response(200, json={"data": [{"embedding": [float(len(captured)), 0.2]}]})

    settings = _settings(
        visual_embedding_url="http://vllm.example/v1/embeddings",
        visual_embedding_model_id="Qwen3-VL-Embedding-2B",
    )
    client = VisualEmbeddingClient(settings, transport=httpx.MockTransport(respond))
    vectors = client.embed_images([_image_bytes(), _image_bytes((0, 0, 255), "JPEG")])
    assert vectors == [[1.0, 0.2], [2.0, 0.2]]
    assert len(captured) == 2
    assert all(request.headers["Authorization"] == "Bearer secret" for request in captured)


@pytest.mark.parametrize("response", [
    httpx.Response(500),
    httpx.Response(200, json={"data": []}),
    httpx.Response(200, json={"data": [{"embedding": []}]}),
])
def test_vllm_image_embedding_failures_are_explicit(response):
    settings = _settings(
        visual_embedding_url="http://vllm.example/v1/embeddings",
        visual_embedding_model_id="Qwen3-VL-Embedding-2B",
    )
    client = VisualEmbeddingClient(settings, transport=httpx.MockTransport(lambda request: response))
    with pytest.raises(VisualEmbeddingServiceError):
        client.embed_image(_image_bytes())


def test_invalid_images_are_rejected_before_network():
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={"data": []})

    client = VisualEmbeddingClient(_settings(), transport=httpx.MockTransport(respond))
    for images in ([], [b"not an image"], [_image_bytes()] * (MAX_BATCH_IMAGES + 1)):
        with pytest.raises(VisualEmbeddingInputError):
            client.embed_images(images)
    assert not calls


@pytest.mark.parametrize("response", [
    httpx.Response(503),
    httpx.Response(200, json={"data": []}),
    httpx.Response(200, json={"data": [{"embedding": ["NaN"]}]}),
    httpx.Response(200, json={"data": [{"embedding": []}]}),
])
def test_service_failures_are_explicit(response):
    client = VisualEmbeddingClient(_settings(), transport=httpx.MockTransport(lambda request: response))
    with pytest.raises(VisualEmbeddingServiceError):
        client.embed_image(_image_bytes())


def test_vector_dimension_change_is_rejected():
    replies = iter([
        httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]}),
        httpx.Response(200, json={"data": [{"embedding": [0.1]}]}),
    ])
    client = VisualEmbeddingClient(_settings(), transport=httpx.MockTransport(lambda request: next(replies)))
    assert client.embed_image(_image_bytes()) == [0.1, 0.2]
    with pytest.raises(VisualEmbeddingServiceError, match="维度"):
        client.embed_image(_image_bytes())

@pytest.mark.parametrize("url", [
    "http://vllm.example/v1/embeddings",
    "http://vllm.example/v1/embeddings/",
    "http://vllm.example/v1/embeddings?api-version=1",
    "http://192.168.191.137/v2/infer/d0e31e7d-004e-4acd-83a1-2e8cfefeabd2/v1/embeddings",
])
def test_vllm_protocol_detection_accepts_gateway_prefix(url):
    captured = []

    def respond(request):
        captured.append(request)
        payload = json.loads(request.content)
        assert "messages" in payload
        assert "data" not in payload
        assert payload["model"] == "Qwen3-VL-Embedding-2B"
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    settings = _settings(
        visual_embedding_url=url,
        visual_embedding_model_id="Qwen3-VL-Embedding-2B",
    )
    client = VisualEmbeddingClient(settings, transport=httpx.MockTransport(respond))
    assert client.embed_image(_image_bytes()) == [0.1, 0.2]
    assert str(captured[0].url) == url


def test_prefixed_clip_url_still_uses_clip_protocol():
    captured = []

    def respond(request):
        captured.append(request)
        payload = json.loads(request.content)
        assert "parameters" in payload
        assert "data" in payload
        assert "messages" not in payload
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    url = "http://gateway.example/v2/infer/demo/encode"
    client = VisualEmbeddingClient(
        _settings(visual_embedding_url=url),
        transport=httpx.MockTransport(respond),
    )
    assert client.embed_image(_image_bytes()) == [0.1, 0.2]
    assert str(captured[0].url) == url


def test_explicit_vllm_protocol_overrides_url_suffix():
    captured = []

    def respond(request):
        captured.append(request)
        payload = json.loads(request.content)
        assert "messages" in payload
        assert "data" not in payload
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    url = "http://gateway.example/custom/infer"
    client = VisualEmbeddingClient(
        _settings(visual_embedding_url=url, visual_embedding_protocol="vllm"),
        transport=httpx.MockTransport(respond),
    )
    assert client.embed_image(_image_bytes()) == [0.1, 0.2]
    assert str(captured[0].url) == url


def test_explicit_clip_protocol_overrides_url_suffix():
    captured = []

    def respond(request):
        captured.append(request)
        payload = json.loads(request.content)
        assert "parameters" in payload
        assert "data" in payload
        assert "messages" not in payload
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    url = "http://gateway.example/v1/embeddings"
    client = VisualEmbeddingClient(
        _settings(visual_embedding_url=url, visual_embedding_protocol="clip"),
        transport=httpx.MockTransport(respond),
    )
    assert client.embed_image(_image_bytes()) == [0.1, 0.2]
    assert str(captured[0].url) == url


def test_auto_protocol_failure_logs_mismatch_hint(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "jianghuai_app.visual_embedding.logger.warning",
        lambda message, *args, **kwargs: warnings.append(message.format(*args)),
    )
    client = VisualEmbeddingClient(
        _settings(visual_embedding_url="http://gateway.example/custom"),
        transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    with pytest.raises(VisualEmbeddingServiceError):
        client.embed_image(_image_bytes())
    assert warnings
    assert "visual_embedding_protocol" in warnings[0]
    assert "clip" in warnings[0]


def test_settings_and_config_manager_validate_protocol(tmp_path):
    with pytest.raises(VisualEmbeddingConfigError, match="协议"):
        _settings(visual_embedding_protocol="grpc")

    manager = ConfigManager(str(tmp_path))
    multimodal = manager.get_multimodal_config()
    assert multimodal["visual_embedding_protocol"] == "auto"
    multimodal["visual_embedding_protocol"] = "grpc"
    with pytest.raises(ValueError, match="visual_embedding_protocol"):
        manager.save_runtime_config("multimodal", multimodal)
