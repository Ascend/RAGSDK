"""阶段 8：多模态问答编排与单次 VLM 请求。"""

import base64
import io
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from jianghuai_app import visual_qa


def _jpeg(color=(20, 30, 40)):
    output = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(output, format="JPEG")
    return output.getvalue()


def _match(record_id=1, *, source_type="image", segment_index=None):
    return {
        "id": record_id,
        "match_type": "visual",
        "score": 0.9,
        "document_id": 7,
        "source_type": source_type,
        "source_file": "photo.md" if source_type == "image" else "movie.mp4",
        "asset_key": "a" * 64 + (".png" if source_type == "image" else ".mp4"),
        "segment_index": segment_index,
        "start_time": 10.0 if source_type == "video" else None,
        "end_time": 20.0 if source_type == "video" else None,
    }


class _AnswerClient:
    def __init__(self, response="回答 [1]"):
        self.response = response
        self.calls = []

    def answer(self, prompt, images):
        self.calls.append((prompt, images))
        return self.response


def test_no_query_or_answer_false_only_returns_retrieval(monkeypatch, tmp_path):
    match = _match()
    monkeypatch.setattr(visual_qa, "retrieve_visual", lambda *args, **kwargs: [dict(match)])
    monkeypatch.setattr(visual_qa, "_answer_images",
                        lambda *args, **kwargs: pytest.fail("不应准备 VLM 图片"))
    result = visual_qa.run_multimodal_query("demo", tmp_path / "unused.png", query="")
    assert result["answer_basis"] == "none"
    assert result["answer_markdown"] == ""
    assert result["matches"][0]["knowledge_name"] == "demo"

    result = visual_qa.run_multimodal_query(
        "demo", tmp_path / "unused.png", query="图里是什么", answer=False)
    assert result["answer_basis"] == "none"


def test_no_match_still_answers_query_media_and_forces_notice(monkeypatch, tmp_path):
    monkeypatch.setattr(visual_qa, "retrieve_visual", lambda *args, **kwargs: [])
    monkeypatch.setattr(visual_qa, "_answer_images", lambda *args: [("用户查询画面 1", _jpeg())])
    client = _AnswerClient("图中是一台设备。[99]")
    result = visual_qa.run_multimodal_query(
        "demo", tmp_path / "unused.png", query="图里是什么？",
        answer_settings=SimpleNamespace(), answer_client=client,
    )
    assert result["answer_basis"] == "query_media"
    assert result["matches"] == []
    assert result["answer_markdown"].startswith("未在知识库中找到匹配素材。")
    assert "[99]" not in result["answer_markdown"]
    assert len(client.calls) == 1
    assert "无知识库匹配素材" in client.calls[0][0]


def test_linked_context_reads_document_id_and_prefers_video_segment():
    chunks = [
        SimpleNamespace(page_content="片段一", metadata={"segment_index": 1}),
        SimpleNamespace(page_content="片段二", metadata={"segment_index": 2}),
        SimpleNamespace(page_content="片段三", metadata={"segment_index": 3}),
    ]

    class Store:
        calls = []

        def search_by_document_id(self, document_id):
            self.calls.append(document_id)
            return chunks

    contexts = visual_qa.load_linked_contexts(
        [{**_match(source_type="video", segment_index=2), "knowledge_name": "demo"}],
        chunk_store=Store(),
    )
    assert Store.calls == [7]
    assert contexts == [{"citation_id": 1, "source_file": "movie.mp4", "content": "片段二"}]


def test_answer_uses_visual_matches_and_direct_context_without_text_retrieval(monkeypatch, tmp_path):
    matches = [_match(1), _match(2, source_type="video", segment_index=2)]
    monkeypatch.setattr(visual_qa, "retrieve_visual",
                        lambda *args, **kwargs: [dict(item) for item in matches])
    monkeypatch.setattr(visual_qa, "load_linked_contexts", lambda items, chunk_store=None: [{
        "citation_id": 2, "source_file": "movie.mp4", "content": "每月检查一次滤芯",
    }])
    monkeypatch.setattr(visual_qa, "_answer_images", lambda *args: [
        ("用户查询画面 1", _jpeg()), ("知识库匹配素材 [1]", _jpeg((1, 2, 3))),
    ])
    client = _AnswerClient("应每月检查滤芯。[2] 不存在的引用 [8]")
    result = visual_qa.run_multimodal_query(
        "demo", tmp_path / "unused.png", query="如何维护？",
        answer_settings=SimpleNamespace(), answer_client=client,
    )
    assert result["answer_basis"] == "visual_and_linked_context"
    assert "[2]" in result["answer_markdown"] and "[8]" not in result["answer_markdown"]
    assert "每月检查一次滤芯" in client.calls[0][0]
    assert len(client.calls) == 1


def test_visual_answer_client_sends_all_images_in_one_request():
    captured = {}

    def handler(request):
        captured["json"] = __import__("json").loads(request.content)
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "正常回答"}}]})

    settings = visual_qa.VisualAnswerSettings(
        "http://vlm.example/v1/chat/completions", "qwen-vl", "secret", max_tokens=100)
    client = visual_qa.VisualAnswerClient(settings, transport=httpx.MockTransport(handler))
    assert client.answer("问题", [("查询画面", _jpeg()), ("匹配素材", _jpeg((5, 6, 7)))]) == "正常回答"
    assert captured["authorization"] == "Bearer secret"
    content = captured["json"]["messages"][0]["content"]
    assert [item["type"] for item in content] == ["text", "text", "image_url", "text", "image_url"]
    encoded = content[2]["image_url"]["url"].split(",", 1)[1]
    assert base64.b64decode(encoded).startswith(b"\xff\xd8")


def test_visual_answer_settings_and_query_length_validation(monkeypatch, tmp_path):
    with pytest.raises(visual_qa.VisualAnswerConfigError):
        visual_qa.VisualAnswerSettings.from_multimodal_config({})
    settings = visual_qa.VisualAnswerSettings.from_multimodal_config({
        "vlm_servers": [["http://vlm.example/v1/chat/completions"]],
        "vlm_model_name": "qwen-vl",
    })
    assert settings.url == "http://vlm.example/v1/chat/completions"

    monkeypatch.setattr(visual_qa, "retrieve_visual",
                        lambda *args, **kwargs: pytest.fail("超长问题不应开始召回"))
    with pytest.raises(ValueError, match="最长"):
        visual_qa.run_multimodal_query("demo", tmp_path / "unused", query="问" * 4001)

def test_linked_context_keeps_all_parts_of_matched_segment():
    chunks = [
        SimpleNamespace(page_content=f"part-{index}", metadata={"segment_index": 2})
        for index in range(5)
    ]

    class Store:
        def search_by_document_id(self, _document_id):
            return chunks

    contexts = visual_qa.load_linked_contexts(
        [{**_match(source_type="video", segment_index=2), "knowledge_name": "demo"}],
        chunk_store=Store(),
    )

    assert contexts == [{
        "citation_id": 1,
        "source_file": "movie.mp4",
        "content": "part-0\npart-1\npart-2\npart-3\npart-4",
    }]
