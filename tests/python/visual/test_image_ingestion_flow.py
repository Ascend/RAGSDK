"""阶段 4：验证现有文本入库链路的图片视觉索引提示与非图片兼容性。"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

from jianghuai_app import ingestion_service


def _run_ingest(monkeypatch, tmp_path, original_name, visual_action):
    calls = []

    class FakeKnowledgeDB:
        def check_document_exist(self, name):
            return False

        def add_file(self, file_obj, texts, embedding, metadata):
            calls.append("text_add")
            assert embedding["dense"](["caption"]) == [[0.1, 0.2]]

    class FakePipeline:
        work_dir = str(tmp_path)
        graph_name = "test_graph"
        primary_llm = None

        def set_docs(self, docs):
            pass

        def build_graph(self, **kwargs):
            calls.append("graph_build")
            return []

    monkeypatch.setattr(ingestion_service, "get_embedding",
                        lambda: SimpleNamespace(embed_documents=lambda texts, batch_size: [[0.1, 0.2]]))
    monkeypatch.setattr(ingestion_service, "get_knowledge_db", lambda name: FakeKnowledgeDB())
    monkeypatch.setattr(ingestion_service, "get_pipeline", lambda name: FakePipeline())
    monkeypatch.setattr(ingestion_service._config_manager, "load_prompts", lambda: {"extraction": {}})
    monkeypatch.setattr(ingestion_service, "_progress_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingestion_service, "_progress_file_done", lambda *args, **kwargs: None)

    def fake_index(*args):
        calls.append("visual_add")
        return visual_action()

    monkeypatch.setattr(ingestion_service, "index_uploaded_image", fake_index)
    monkeypatch.setattr(ingestion_service, "index_uploaded_video", fake_index)
    result = asyncio.run(ingestion_service._ingest_file({
        "filename": original_name,
        "file_obj": Path("photo.md"),
        "original_path": str(tmp_path / original_name),
        "texts": ["caption"],
        "meta_data": [{}],
        "docs": [SimpleNamespace(page_content="caption", metadata={})],
    }, "demo"))
    return result, calls


def test_image_visual_failure_is_explicit_but_text_stays_successful(monkeypatch, tmp_path):
    def fail():
        raise RuntimeError("visual service unavailable")

    result, calls = _run_ingest(monkeypatch, tmp_path, "photo.png", fail)
    assert calls == ["text_add", "graph_build", "visual_add"]
    assert result["error_info"] is None
    assert "视觉索引未完成" in result["info"]
    assert result["metrics"]["visual_index_error"] == "visual service unavailable"


def test_image_visual_success_is_reported(monkeypatch, tmp_path):
    result, calls = _run_ingest(monkeypatch, tmp_path, "photo.png", lambda: 1)
    assert calls == ["text_add", "graph_build", "visual_add"]
    assert result["metrics"]["visual_index_count"] == 1
    assert "视觉索引未完成" not in result["info"]


def test_non_image_never_calls_visual_index(monkeypatch, tmp_path):
    result, calls = _run_ingest(monkeypatch, tmp_path, "paper.pdf", lambda: 1)
    assert calls == ["text_add", "graph_build"]
    assert "visual_index_count" not in result["metrics"]


def test_video_visual_success_is_reported(monkeypatch, tmp_path):
    result, calls = _run_ingest(monkeypatch, tmp_path, "movie.mp4", lambda: 2)
    assert calls == ["text_add", "graph_build", "visual_add"]
    assert result["metrics"]["visual_index_count"] == 2
    assert result["error_info"] is None


def test_video_visual_failure_keeps_text_success(monkeypatch, tmp_path):
    def fail():
        raise RuntimeError("video embedding unavailable")

    result, calls = _run_ingest(monkeypatch, tmp_path, "movie.mp4", fail)
    assert calls == ["text_add", "graph_build", "visual_add"]
    assert result["metrics"]["visual_index_error"] == "video embedding unavailable"
    assert "视觉索引未完成" in result["info"]
    assert result["error_info"] is None
