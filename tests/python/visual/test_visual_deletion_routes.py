"""阶段 6：删除接口必须先切断视觉索引并兼容图片 .md 映射。"""

import asyncio
import json
from types import SimpleNamespace

from jianghuai_app.routes import deletion


def test_delete_original_image_maps_to_ingested_markdown(monkeypatch, tmp_path):
    calls = []

    class KnowledgeDB:
        def get_all_documents(self):
            return [SimpleNamespace(document_name="photo.md")]

        def delete_file(self, name):
            calls.append(("db", name))

    class Pipeline:
        work_dir = str(tmp_path)
        graph_name = "graph"
        graph_save_path = str(tmp_path / "graph.json")
        graph = SimpleNamespace(save=lambda path: None)
        triples_chunks_store = SimpleNamespace(delete=lambda value: None)

        def _init_vector_db(self, batch_size):
            calls.append(("vector", batch_size))

    monkeypatch.setattr(deletion, "get_knowledge_db", lambda name: KnowledgeDB())
    monkeypatch.setattr(deletion, "get_pipeline", lambda name: Pipeline())
    monkeypatch.setattr(deletion, "_remove_file_from_graph",
                        lambda pipeline, name: calls.append(("graph", name)))
    monkeypatch.setattr(deletion, "delete_visual_files",
                        lambda knowledge, names: calls.append(("visual", names)) or {
                            "source_files": ["photo.md"], "removed_assets": ["asset.png"],
                            "cleanup_errors": [],
                        })
    monkeypatch.setattr(deletion, "upload_file_dir", str(tmp_path))
    monkeypatch.setattr(deletion, "_clear_ingest_markers",
                        lambda knowledge, name: calls.append(("marker", name)))
    (tmp_path / "photo.png").write_bytes(b"image")

    response = asyncio.run(deletion.delete_file("demo", "photo.png"))
    body = json.loads(response.body)
    assert calls[0] == ("visual", ["photo.png", "photo.md"])
    assert ("db", "photo.md") in calls
    assert ("graph", "photo.md") in calls
    assert ("marker", "photo.png") in calls
    assert ("marker", "photo.md") in calls
    assert body["deleted"]["removed_disk_files"] == ["photo.png"]
    assert not (tmp_path / "photo.png").exists()


def test_visual_deactivation_failure_stops_text_delete(monkeypatch):
    calls = []
    knowledge_db = SimpleNamespace(
        get_all_documents=lambda: [SimpleNamespace(document_name="movie.mp4")],
        delete_file=lambda name: calls.append(name),
    )
    monkeypatch.setattr(deletion, "get_knowledge_db", lambda name: knowledge_db)
    monkeypatch.setattr(deletion, "delete_visual_files",
                        lambda *args: (_ for _ in ()).throw(RuntimeError("milvus unavailable")))
    response = asyncio.run(deletion.delete_file("demo", "movie.mp4"))
    assert response.status_code == 500
    assert calls == []
