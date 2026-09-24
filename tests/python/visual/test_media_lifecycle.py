"""阶段 6：视觉记录、素材生命周期及预览优先回填。"""

from types import SimpleNamespace
import io

import pytest
from PIL import Image

from jianghuai_app import image_ingestion, media_lifecycle
from jianghuai_app.media_generation import MediaGenerationStore
from jianghuai_app.media_index import MediaIndex, MediaRecord
from jianghuai_app.media_store import MediaAssetStore, MediaStoreError
from test_media_index import FakeMilvus


class MultiCollectionMilvus:
    def __init__(self):
        self.collections = {}
        self.fail_drop = set()

    def _get(self, name):
        return self.collections[name]

    def has_collection(self, name):
        return name in self.collections

    def prepare_index_params(self):
        return FakeMilvus().prepare_index_params()

    def create_collection(self, collection_name, schema, index_params):
        backend = FakeMilvus()
        backend.create_collection(collection_name, schema, index_params)
        self.collections[collection_name] = backend

    def describe_collection(self, name):
        return self._get(name).describe_collection(name)

    def load_collection(self, name):
        pass

    def query_iterator(self, collection_name, **kwargs):
        return self._get(collection_name).query_iterator(collection_name=collection_name, **kwargs)

    def upsert(self, collection_name, data):
        return self._get(collection_name).upsert(collection_name, data)

    def flush(self, name):
        pass

    def delete(self, collection_name, **kwargs):
        return self._get(collection_name).delete(collection_name=collection_name, **kwargs)

    def search_iterator(self, collection_name, **kwargs):
        return self._get(collection_name).search_iterator(collection_name=collection_name, **kwargs)

    def get(self, collection_name, **kwargs):
        return self._get(collection_name).get(collection_name=collection_name, **kwargs)

    def drop_collection(self, name):
        if name in self.fail_drop:
            raise RuntimeError("drop failed")
        self.collections.pop(name, None)


def _record(asset_key, source_file="photo.md"):
    return MediaRecord(
        document_id=7, source_file=source_file, source_type="image",
        asset_key=asset_key, sha256="a" * 64, phash="b" * 16,
        fingerprint_version="phash-color-v1", model_id="clip-v1",
    )


def _index_setup(monkeypatch, tmp_path):
    backend = FakeMilvus()
    generations = MediaGenerationStore(tmp_path / "meta.db")
    monkeypatch.setattr(media_lifecycle, "MediaIndex",
                        lambda name, **kwargs: MediaIndex(
                            name, client=backend, generations=generations,
                            collection_name=kwargs.get("collection_name"),
                        ))
    monkeypatch.setattr(media_lifecycle, "MediaAssetStore",
                        lambda name: MediaAssetStore(name, tmp_path))
    return backend, generations


def test_file_delete_hides_index_and_removes_unreferenced_asset(monkeypatch, tmp_path):
    backend, generations = _index_setup(monkeypatch, tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(b"image")
    asset = MediaAssetStore("demo", tmp_path).put_file(source)
    index = MediaIndex("demo", client=backend, generations=generations)
    index.replace_file("photo.md", [_record(asset.key)], [[0.1, 0.2]])

    result = media_lifecycle.delete_visual_files("demo", ["photo.md"])
    assert result["source_files"] == ["photo.md"]
    assert result["cleanup_errors"] == []
    assert list(index.iter_metadata()) == []
    with pytest.raises(MediaStoreError, match="不存在"):
        MediaAssetStore("demo", tmp_path).resolve(asset.key)


def test_physical_delete_failure_still_hides_record(monkeypatch, tmp_path):
    backend, generations = _index_setup(monkeypatch, tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(b"image")
    asset = MediaAssetStore("demo", tmp_path).put_file(source)
    index = MediaIndex("demo", client=backend, generations=generations)
    index.replace_file("photo.md", [_record(asset.key)], [[0.1, 0.2]])
    backend.fail_delete = True

    result = media_lifecycle.delete_visual_files("demo", ["photo.md"])
    assert result["cleanup_errors"]
    assert list(index.iter_metadata()) == []
    assert len(backend.rows) == 1


def test_deleting_one_file_keeps_asset_referenced_by_another(monkeypatch, tmp_path):
    backend, generations = _index_setup(monkeypatch, tmp_path)
    source = tmp_path / "shared.png"
    source.write_bytes(b"shared")
    asset = MediaAssetStore("demo", tmp_path).put_file(source)
    index = MediaIndex("demo", client=backend, generations=generations)
    index.replace_file("one.md", [_record(asset.key, "one.md")], [[0.1, 0.2]])
    index.replace_file("two.md", [_record(asset.key, "two.md")], [[0.1, 0.2]])

    media_lifecycle.delete_visual_files("demo", ["one.md"])
    assert MediaAssetStore("demo", tmp_path).resolve(asset.key).is_file()
    assert [row["source_file"] for row in index.iter_metadata()] == ["two.md"]


def test_drop_knowledge_is_isolated_and_clears_generation(monkeypatch, tmp_path):
    backend, generations = _index_setup(monkeypatch, tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(b"image")
    asset = MediaAssetStore("demo", tmp_path).put_file(source)
    other_source = tmp_path / "other.png"
    other_source.write_bytes(b"other")
    other_asset = MediaAssetStore("other", tmp_path).put_file(other_source)
    index = MediaIndex("demo", client=backend, generations=generations)
    index.replace_file("photo.md", [_record(asset.key)], [[0.1, 0.2]])

    media_lifecycle.drop_visual_knowledge("demo")
    assert generations.active_generation("demo", "photo.md") is None
    assert not MediaAssetStore("demo", tmp_path).asset_root.exists()
    assert MediaAssetStore("other", tmp_path).resolve(other_asset.key).is_file()


def test_backfill_requires_unchanged_preview_token(monkeypatch, tmp_path):
    _index_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(media_lifecycle, "upload_file_dir", str(tmp_path))
    monkeypatch.setattr(media_lifecycle._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip/encode",
                                 "visual_embedding_model_id": "clip-v1"})
    document = SimpleNamespace(document_id=7, document_name="photo.md")
    knowledge_db = SimpleNamespace(get_all_documents=lambda: [document])
    monkeypatch.setattr(media_lifecycle, "get_knowledge_db", lambda name: knowledge_db)
    monkeypatch.setattr(media_lifecycle, "get_chunk_store", lambda name: SimpleNamespace())
    source = tmp_path / "photo.png"
    source.write_bytes(b"first")

    preview = media_lifecycle.preview_backfill("demo")
    assert preview["candidates"][0]["action"] == "backfill"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="重新预览"):
        media_lifecycle.execute_backfill(
            "demo", ["photo.md"], rebuild=False,
            confirmation_token=preview["confirmation_token"],
        )


def test_backfill_executes_only_explicit_candidates(monkeypatch, tmp_path):
    _index_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(media_lifecycle, "upload_file_dir", str(tmp_path))
    monkeypatch.setattr(media_lifecycle._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip/encode",
                                 "visual_embedding_model_id": "clip-v1"})
    document = SimpleNamespace(document_id=7, document_name="photo.md")
    knowledge_db = SimpleNamespace(get_all_documents=lambda: [document])
    monkeypatch.setattr(media_lifecycle, "get_knowledge_db", lambda name: knowledge_db)
    monkeypatch.setattr(media_lifecycle, "get_chunk_store", lambda name: SimpleNamespace())
    (tmp_path / "photo.png").write_bytes(b"image")
    calls = []
    monkeypatch.setattr(media_lifecycle, "index_uploaded_image",
                        lambda *args, **kwargs: calls.append(args[1]) or 1)

    preview = media_lifecycle.preview_backfill("demo")
    result = media_lifecycle.execute_backfill(
        "demo", ["photo.md"], rebuild=False,
        confirmation_token=preview["confirmation_token"],
    )
    assert calls == ["photo.md"]
    assert result["completed"] == [{"source_file": "photo.md", "visual_index_count": 1}]
    assert result["failed"] == []


def test_rebuild_requires_all_previewed_media(monkeypatch, tmp_path):
    _index_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(media_lifecycle, "upload_file_dir", str(tmp_path))
    monkeypatch.setattr(media_lifecycle._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip/encode",
                                 "visual_embedding_model_id": "clip-v2"})
    documents = [SimpleNamespace(document_id=7, document_name="one.md"),
                 SimpleNamespace(document_id=8, document_name="two.md")]
    monkeypatch.setattr(media_lifecycle, "get_knowledge_db",
                        lambda name: SimpleNamespace(get_all_documents=lambda: documents))
    (tmp_path / "one.png").write_bytes(b"one")
    (tmp_path / "two.png").write_bytes(b"two")
    preview = media_lifecycle.preview_backfill("demo", rebuild=True)
    with pytest.raises(ValueError, match="全部媒体文件"):
        media_lifecycle.execute_backfill(
            "demo", ["one.md"], rebuild=True,
            confirmation_token=preview["confirmation_token"],
        )


def _png(color):
    output = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(output, format="PNG")
    return output.getvalue()


def _atomic_setup(monkeypatch, tmp_path):
    backend = MultiCollectionMilvus()
    generations = MediaGenerationStore(tmp_path / "atomic.db")

    def factory(name, **kwargs):
        return MediaIndex(
            name, client=backend, generations=generations,
            collection_name=kwargs.get("collection_name"),
        )

    monkeypatch.setattr(media_lifecycle, "MediaIndex", factory)
    monkeypatch.setattr(media_lifecycle, "MediaAssetStore",
                        lambda name: MediaAssetStore(name, tmp_path))
    monkeypatch.setattr(media_lifecycle, "upload_file_dir", str(tmp_path))
    monkeypatch.setattr(image_ingestion, "MediaAssetStore",
                        lambda name: MediaAssetStore(name, tmp_path))
    settings = {"model": "clip-v1"}
    monkeypatch.setattr(media_lifecycle._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip/encode",
                                 "visual_embedding_model_id": settings["model"]})
    monkeypatch.setattr(image_ingestion._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip/encode",
                                 "visual_embedding_model_id": settings["model"]})

    class Embedding:
        def __init__(self, config):
            self.model = config.model_id

        def embed_image(self, data):
            return [0.1, 0.2] if self.model == "clip-v1" else [0.1, 0.2, 0.3]

    monkeypatch.setattr(image_ingestion, "VisualEmbeddingClient", Embedding)
    document = SimpleNamespace(document_id=7, document_name="photo.md")
    knowledge_db = SimpleNamespace(get_all_documents=lambda: [document])
    monkeypatch.setattr(media_lifecycle, "get_knowledge_db", lambda name: knowledge_db)
    monkeypatch.setattr(media_lifecycle, "get_chunk_store", lambda name: SimpleNamespace())
    source = tmp_path / "photo.png"
    source.write_bytes(_png((255, 0, 0)))
    old_index = factory("demo")
    image_ingestion.index_uploaded_image(
        "demo", "photo.md", str(source), knowledge_db, media_index=old_index,
    )
    return backend, generations, settings, knowledge_db, old_index


def test_rebuild_switches_only_after_staging_is_complete(monkeypatch, tmp_path):
    backend, generations, settings, _, old_index = _atomic_setup(monkeypatch, tmp_path)
    old_collection = old_index.name
    settings["model"] = "clip-v2"
    preview = media_lifecycle.preview_backfill("demo", rebuild=True)
    result = media_lifecycle.execute_backfill(
        "demo", ["photo.md"], rebuild=True,
        confirmation_token=preview["confirmation_token"],
    )
    current = MediaIndex("demo", client=backend, generations=generations)
    assert result["switched"] is True
    assert current.name == result["new_collection"] != old_collection
    assert old_collection not in backend.collections
    assert [row["model_id"] for row in current.iter_metadata()] == ["clip-v2"]


def test_failed_staging_keeps_old_collection_active(monkeypatch, tmp_path):
    backend, generations, settings, _, old_index = _atomic_setup(monkeypatch, tmp_path)
    old_collection = old_index.name
    settings["model"] = "clip-v2"
    preview = media_lifecycle.preview_backfill("demo", rebuild=True)
    monkeypatch.setattr(media_lifecycle, "index_uploaded_image",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("encode failed")))
    result = media_lifecycle.execute_backfill(
        "demo", ["photo.md"], rebuild=True,
        confirmation_token=preview["confirmation_token"],
    )
    current = MediaIndex("demo", client=backend, generations=generations)
    assert result["switched"] is False
    assert result["failed"][0]["error"] == "encode failed"
    assert current.name == old_collection
    assert old_collection in backend.collections
    assert [row["model_id"] for row in current.iter_metadata()] == ["clip-v1"]


def test_retired_cleanup_failure_does_not_rollback_switch(monkeypatch, tmp_path):
    backend, generations, settings, _, old_index = _atomic_setup(monkeypatch, tmp_path)
    old_collection = old_index.name
    backend.fail_drop.add(old_collection)
    settings["model"] = "clip-v2"
    preview = media_lifecycle.preview_backfill("demo", rebuild=True)
    result = media_lifecycle.execute_backfill(
        "demo", ["photo.md"], rebuild=True,
        confirmation_token=preview["confirmation_token"],
    )
    current = MediaIndex("demo", client=backend, generations=generations)
    assert result["switched"] is True
    assert result["cleanup_errors"]
    assert current.name != old_collection
    assert generations.retired_collections("demo") == [old_collection]
    assert [row["model_id"] for row in current.iter_metadata()] == ["clip-v2"]


def test_state_change_during_rebuild_aborts_switch(monkeypatch, tmp_path):
    backend, generations, settings, _, old_index = _atomic_setup(monkeypatch, tmp_path)
    old_collection = old_index.name
    settings["model"] = "clip-v2"
    preview = media_lifecycle.preview_backfill("demo", rebuild=True)
    original = media_lifecycle.index_uploaded_image

    def mutate_after_index(*args, **kwargs):
        result = original(*args, **kwargs)
        (tmp_path / "photo.png").write_bytes(_png((0, 255, 0)))
        return result

    monkeypatch.setattr(media_lifecycle, "index_uploaded_image", mutate_after_index)
    result = media_lifecycle.execute_backfill(
        "demo", ["photo.md"], rebuild=True,
        confirmation_token=preview["confirmation_token"],
    )
    current = MediaIndex("demo", client=backend, generations=generations)
    assert result["switched"] is False
    assert "状态已变化" in result["failed"][0]["error"]
    assert current.name == old_collection
    assert [row["model_id"] for row in current.iter_metadata()] == ["clip-v1"]
