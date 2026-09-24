"""阶段 4：独立上传图片视觉入库，不连接真实外部服务。"""

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jianghuai_app import image_ingestion
from jianghuai_app.media_index import MediaIndex
from jianghuai_app.media_generation import MediaGenerationStore
from jianghuai_app.media_store import MediaAssetStore, MediaStoreError
from test_media_index import FakeMilvus


def _image_bytes(color=(255, 0, 0)):
    output = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(output, format="PNG")
    return output.getvalue()


def _setup(monkeypatch, tmp_path):
    backend = FakeMilvus()
    generations = MediaGenerationStore(tmp_path / "meta.db")
    monkeypatch.setattr(image_ingestion, "MediaAssetStore",
                        lambda name: MediaAssetStore(name, tmp_path))
    monkeypatch.setattr(image_ingestion, "MediaIndex",
                        lambda name: MediaIndex(name, client=backend, generations=generations))
    monkeypatch.setattr(image_ingestion._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip.example/encode",
                                 "visual_embedding_model_id": "clip-v1"})

    class FakeEmbedding:
        def __init__(self, settings):
            pass

        def embed_image(self, data):
            return [0.1, 0.2]

    monkeypatch.setattr(image_ingestion, "VisualEmbeddingClient", FakeEmbedding)
    document = SimpleNamespace(document_id=7, document_name="photo.md")
    knowledge_db = SimpleNamespace(get_all_documents=lambda: [document])
    return backend, generations, knowledge_db


def test_independent_image_uses_document_id_and_immutable_asset(monkeypatch, tmp_path):
    backend, generations, knowledge_db = _setup(monkeypatch, tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(_image_bytes())
    assert image_ingestion.index_uploaded_image("demo", "photo.md", str(source), knowledge_db) == 1
    row = next(MediaIndex("demo", client=backend, generations=generations).iter_metadata())
    assert row["document_id"] == 7
    assert row["source_file"] == "photo.md"
    assert row["source_type"] == "image"
    assert row["fingerprint_version"] == image_ingestion.FINGERPRINT_VERSION
    assert MediaAssetStore("demo", tmp_path).resolve(row["asset_key"]).read_bytes() == source.read_bytes()


def test_reupload_replaces_visible_record_without_duplication(monkeypatch, tmp_path):
    backend, generations, knowledge_db = _setup(monkeypatch, tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(_image_bytes())
    image_ingestion.index_uploaded_image("demo", "photo.md", str(source), knowledge_db)
    first_key = next(MediaIndex("demo", client=backend, generations=generations).iter_metadata())["asset_key"]
    source.write_bytes(_image_bytes((0, 0, 255)))
    image_ingestion.index_uploaded_image("demo", "photo.md", str(source), knowledge_db)
    visible = list(MediaIndex("demo", client=backend, generations=generations).iter_metadata())
    assert len(visible) == 1
    assert visible[0]["asset_key"] != first_key
    with pytest.raises(MediaStoreError, match="不存在"):
        MediaAssetStore("demo", tmp_path).resolve(first_key)


def test_non_image_and_missing_document_do_not_write(monkeypatch, tmp_path):
    backend, _, knowledge_db = _setup(monkeypatch, tmp_path)
    assert image_ingestion.index_uploaded_image("demo", "paper.md", str(tmp_path / "paper.pdf"), knowledge_db) == 0
    source = tmp_path / "photo.png"
    source.write_bytes(_image_bytes())
    with pytest.raises(ValueError, match="文档 ID"):
        image_ingestion.index_uploaded_image(
            "demo", "wrong.md", str(source), knowledge_db,
        )
    assert not backend.rows


def test_embedding_failure_does_not_replace_visible_version(monkeypatch, tmp_path):
    backend, generations, knowledge_db = _setup(monkeypatch, tmp_path)
    source = tmp_path / "photo.png"
    source.write_bytes(_image_bytes())
    image_ingestion.index_uploaded_image("demo", "photo.md", str(source), knowledge_db)

    class FailingEmbedding:
        def __init__(self, settings):
            pass

        def embed_image(self, data):
            raise RuntimeError("CLIP unavailable")

    monkeypatch.setattr(image_ingestion, "VisualEmbeddingClient", FailingEmbedding)
    source.write_bytes(_image_bytes((0, 255, 0)))
    with pytest.raises(RuntimeError, match="CLIP unavailable"):
        image_ingestion.index_uploaded_image("demo", "photo.md", str(source), knowledge_db)
    assert len(list(MediaIndex("demo", client=backend, generations=generations).iter_metadata())) == 1


def test_phash_keeps_basic_color_difference():
    red = image_ingestion.image_phash(_image_bytes((255, 0, 0)))
    blue = image_ingestion.image_phash(_image_bytes((0, 0, 255)))
    assert len(red) == len(blue) == 16
    assert (int(red, 16) ^ int(blue, 16)).bit_count() > 8
