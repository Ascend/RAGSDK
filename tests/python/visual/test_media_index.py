"""阶段 3：媒体索引和不可变素材存储的离线测试。"""

import json
import sqlite3

import pytest

from jianghuai_app.media_index import MediaIndex, MediaIndexError, MediaRecord
from jianghuai_app.media_generation import MediaGenerationStore, StaleMediaGeneration
from jianghuai_app.media_store import MediaAssetStore, MediaStoreError


class _IndexParams:
    def add_index(self, **kwargs):
        self.options = kwargs


class _Iterator:
    def __init__(self, rows):
        self.rows = rows
        self.done = False

    def next(self):
        if self.done:
            return []
        self.done = True
        return self.rows

    def close(self):
        pass


class _SearchHit:
    def __init__(self, row):
        self.id = row["id"]
        self.distance = 0.8
        self.entity = {key: value for key, value in row.items() if key not in {"id", "vector"}}

    def get(self, key, default=None):
        return self.entity if key == "entity" else default


class _SearchPage:
    def __init__(self, rows):
        self.rows = rows

    def __bool__(self):
        return bool(self.rows)

    def get_res(self):
        return [[_SearchHit(row) for row in self.rows]]


class _SearchIterator:
    def __init__(self, rows, batch_size):
        self.rows = list(rows)
        self.batch_size = batch_size

    def next(self):
        page = self.rows[:self.batch_size]
        self.rows = self.rows[self.batch_size:]
        return _SearchPage(page)

    def close(self):
        pass


class FakeMilvus:
    def __init__(self):
        self.schema = None
        self.rows = {}
        self.fail_upsert = False
        self.fail_delete = False

    def has_collection(self, name):
        return self.schema is not None

    def prepare_index_params(self):
        return _IndexParams()

    def create_collection(self, collection_name, schema, index_params):
        assert index_params.options["metric_type"] == "COSINE"
        self.schema = schema.to_dict()

    def describe_collection(self, name):
        return self.schema

    def load_collection(self, name):
        pass

    def query_iterator(self, collection_name, filter, output_fields, batch_size):
        if filter.startswith("source_file == "):
            source_file = json.loads(filter.split("== ", 1)[1])
            rows = [row for row in self.rows.values() if row["source_file"] == source_file]
        else:
            rows = list(self.rows.values())
        return _Iterator([{field: row[field] for field in output_fields} for row in rows])

    def upsert(self, collection_name, data):
        for row in data:
            self.rows[row["id"]] = row
            if self.fail_upsert:
                raise RuntimeError("partial write")

    def flush(self, name):
        pass

    def delete(self, collection_name, ids=None, filter=None):
        if self.fail_delete:
            raise RuntimeError("delete failed")
        if ids is not None:
            for record_id in ids:
                self.rows.pop(record_id, None)
        elif filter and filter.startswith("source_file == "):
            source_file = json.loads(filter.split("== ", 1)[1])
            for record_id in [key for key, row in self.rows.items() if row["source_file"] == source_file]:
                del self.rows[record_id]

    def search_iterator(self, collection_name, anns_field, data, batch_size, output_fields,
                        search_params):
        assert search_params == {"metric_type": "COSINE", "params": {}}
        return _SearchIterator(self.rows.values(), batch_size)

    def get(self, collection_name, ids, output_fields):
        return [{field: self.rows[record_id][field] for field in output_fields}
                for record_id in ids if record_id in self.rows]

    def drop_collection(self, name):
        self.schema = None
        self.rows.clear()


def _record(asset_hash="c", source_file="photo.md"):
    return MediaRecord(
        document_id=7, source_file=source_file, source_type="image",
        asset_key=asset_hash * 64 + ".png", sha256="a" * 64, phash="b" * 16,
        fingerprint_version="phash-color-v1", model_id="clip-v1",
    )


def test_media_index_write_search_replace_and_delete(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("知识库 A", client=backend,
                       generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    assert len(backend.rows) == 1
    assert index.search([0.1, 0.2], "clip-v1", "phash-color-v1", 5)[0]["source_file"] == "photo.md"
    assert index.get(_record().stable_id("知识库 A", 1))["asset_key"] == "c" * 64 + ".png"
    index.replace_file("photo.md", [_record("d")], [[0.3, 0.4]])
    assert len(backend.rows) == 1
    assert next(index.iter_file("photo.md"))["asset_key"] == "d" * 64 + ".png"
    index.delete_file("photo.md")
    assert list(index.iter_metadata()) == []


def test_search_iterator_v1_fallback_requires_explicit_cosine(tmp_path):
    class V1FallbackMilvus(FakeMilvus):
        def search_iterator(self, **kwargs):
            # 模拟 pymilvus 在服务端不支持 V2 时回退 V1 的度量类型检查。
            params = kwargs.get("search_params") or {}
            if params.get("metric_type") != "COSINE":
                raise RuntimeError("Cannot set up metrics type for anns_field:vector")
            return super().search_iterator(**kwargs)

    backend = V1FallbackMilvus()
    index = MediaIndex("demo", client=backend,
                       generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    rows = index.search([0.1, 0.2], "clip-v1", "phash-color-v1", 1)
    assert len(rows) == 1 and rows[0]["source_file"] == "photo.md"


def test_model_or_dimension_change_requires_explicit_rebuild(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend, generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    with pytest.raises(MediaIndexError):
        index.ensure(2, "clip-v2", "phash-color-v1")
    with pytest.raises(MediaIndexError):
        index.ensure(3, "clip-v1", "phash-color-v1")
    with pytest.raises(MediaIndexError):
        index.search([0.1, 0.2], "clip-v1", "phash-color-v2", 5)
    assert len(backend.rows) == 1


@pytest.mark.parametrize("with_rows", [False, True])
def test_schema_survives_lite_description_loss_and_store_reopen(tmp_path, with_rows):
    backend = FakeMilvus()
    db = tmp_path / "meta.db"
    index = MediaIndex("demo", client=backend, generations=MediaGenerationStore(db))
    if with_rows:
        index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    else:
        index.ensure(2, "clip-v1", "phash-color-v1")
    backend.schema["description"] = ""
    reopened = MediaIndex("demo", client=backend, generations=MediaGenerationStore(db))
    reopened.ensure(2, "clip-v1", "phash-color-v1")
    assert len(reopened.search([0.1, 0.2], "clip-v1", "phash-color-v1", 5)) == int(with_rows)
    with pytest.raises(MediaIndexError):
        reopened.ensure(2, "different-model", "phash-color-v1")
    with pytest.raises(MediaIndexError):
        reopened.ensure(3, "clip-v1", "phash-color-v1")


@pytest.mark.parametrize("read", ["iter_metadata", "search", "get"])
def test_read_after_restart_loads_released_collection(tmp_path, read):
    class ReleasedMilvus(FakeMilvus):
        loaded = False

        def load_collection(self, name):
            self.loaded = True

        def query_iterator(self, **kwargs):
            assert self.loaded, "collection released"
            return super().query_iterator(**kwargs)

        def search_iterator(self, **kwargs):
            assert self.loaded, "collection released"
            return super().search_iterator(**kwargs)

        def get(self, **kwargs):
            assert self.loaded, "collection released"
            return super().get(**kwargs)

    backend = ReleasedMilvus()
    store = MediaGenerationStore(tmp_path / "meta.db")
    original = MediaIndex("demo", client=backend, generations=store)
    original.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.loaded = False
    backend.schema["description"] = ""
    reopened = MediaIndex("demo", client=backend, generations=MediaGenerationStore(store.db_path))
    if read == "iter_metadata":
        assert len(list(reopened.iter_metadata())) == 1
    elif read == "search":
        assert reopened.search([0.1, 0.2], "clip-v1", "phash-color-v1", 1)
    else:
        assert reopened.get(_record().stable_id("demo", 1)) is not None


def test_legacy_schema_recovers_only_from_consistent_existing_rows(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend,
                       generations=MediaGenerationStore(tmp_path / "old.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.schema["description"] = ""
    # 模拟升级前没有 SQLite 清单的已有视觉索引。
    restored = MediaIndex("demo", client=backend,
                          generations=MediaGenerationStore(tmp_path / "upgraded.db"))
    assert len(restored.search([0.1, 0.2], "clip-v1", "phash-color-v1", 5)) == 0
    restored.ensure(2, "clip-v1", "phash-color-v1")
    assert restored.generations.schema_info("demo", restored.name) is not None
    with pytest.raises(MediaIndexError):
        restored.ensure(2, "current-but-wrong-model", "phash-color-v1")


@pytest.mark.parametrize("case", ["empty", "mixed", "malformed", "dimension_changed"])
def test_schema_recovery_rejects_unknown_or_conflicting_versions(tmp_path, case):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend,
                       generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.schema["description"] = ""
    if case == "dimension_changed":
        next(f for f in backend.schema["fields"] if f["name"] == "vector")["params"]["dim"] = 3
    else:
        index.generations = MediaGenerationStore(tmp_path / "without-manifest.db")
        if case == "empty":
            backend.rows.clear()
        elif case == "mixed":
            backend.rows[99] = {**next(iter(backend.rows.values())), "model_id": "another-model"}
        else:
            backend.schema["description"] = "invalid-json"
    with pytest.raises(MediaIndexError):
        index.ensure(2, "clip-v1", "phash-color-v1")


@pytest.mark.parametrize("cleanup", ["finish_retired", "delete_collection_generations", "delete_knowledge"])
def test_schema_manifest_cleanup_does_not_affect_other_knowledge(tmp_path, cleanup):
    store = MediaGenerationStore(tmp_path / "meta.db")
    info = (2, "a" * 64, "phash-color-v1")
    store.save_schema_info("demo", "collection", info)
    store.save_schema_info("other", "collection", info)
    with pytest.raises(ValueError):
        store.save_schema_info("demo", "collection", (2, "b" * 64, "phash-color-v1"))
    assert store.schema_info("demo", "collection") == info
    args = ("demo",) if cleanup == "delete_knowledge" else ("demo", "collection")
    getattr(store, cleanup)(*args)
    assert store.schema_info("demo", "collection") is None
    assert store.schema_info("other", "collection") == info


def test_partial_upsert_failure_keeps_previous_file_records(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend, generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.fail_upsert = True
    with pytest.raises(RuntimeError, match="partial write"):
        index.replace_file("photo.md", [_record("d")], [[0.3, 0.4]])
    assert list(backend.rows) == [_record().stable_id("demo", 1)]


def test_cleanup_failure_never_exposes_old_version(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend, generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.fail_delete = True
    index.replace_file("photo.md", [_record("d")], [[0.3, 0.4]])
    assert len(backend.rows) == 2
    assert [row["asset_key"] for row in index.iter_file("photo.md")] == ["d" * 64 + ".png"]
    assert [row["asset_key"] for row in index.search([0.3, 0.4], "clip-v1", "phash-color-v1", 5)] == [
        "d" * 64 + ".png"]
    assert index.get(_record().stable_id("demo", 1)) is None


def test_maintenance_removes_inactive_physical_records(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend, generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.fail_delete = True
    index.replace_file("photo.md", [_record("d")], [[0.3, 0.4]])
    assert len(backend.rows) == 2
    backend.fail_delete = False
    assert index.cleanup_inactive() == 1
    assert len(backend.rows) == 1
    assert [row["asset_key"] for row in index.iter_metadata()] == ["d" * 64 + ".png"]


def test_delete_failure_hides_records_before_milvus_cleanup(tmp_path):
    backend = FakeMilvus()
    index = MediaIndex("demo", client=backend, generations=MediaGenerationStore(tmp_path / "meta.db"))
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    backend.fail_delete = True
    with pytest.raises(RuntimeError, match="delete failed"):
        index.delete_file("photo.md")
    assert len(backend.rows) == 1
    assert list(index.iter_metadata()) == []
    assert index.search([0.1, 0.2], "clip-v1", "phash-color-v1", 5) == []


def test_generation_reservation_prevents_late_old_writer(tmp_path):
    generations = MediaGenerationStore(tmp_path / "meta.db")
    first = generations.reserve("demo", "photo.md")
    second = generations.reserve("demo", "photo.md")
    with pytest.raises(StaleMediaGeneration):
        generations.activate("demo", "photo.md", first)
    generations.activate("demo", "photo.md", second)
    assert generations.is_active("demo", "photo.md", second)
    assert not generations.is_active("demo", "photo.md", first)


def test_legacy_generation_migrates_only_once(tmp_path):
    db_path = tmp_path / "meta.db"
    generations = MediaGenerationStore(db_path)
    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            INSERT INTO visual_media_generation
                (knowledge_name, source_file, latest_generation, active_generation, deleted)
            VALUES ('demo', 'photo.md', 2, 2, 0)
        """)
    generations.migrate_legacy("demo", "visual_base")
    assert generations.active_generation("demo", "photo.md", "visual_base") == 2
    generations.delete_collection_generations("demo", "visual_base")
    generations.migrate_legacy("demo", "visual_base")
    assert generations.active_generation("demo", "photo.md", "visual_base") is None


def test_uncommitted_generation_is_not_visible(tmp_path):
    backend = FakeMilvus()
    generations = MediaGenerationStore(tmp_path / "meta.db")
    index = MediaIndex("demo", client=backend, generations=generations)
    index.replace_file("photo.md", [_record()], [[0.1, 0.2]])
    generation = generations.reserve("demo", "photo.md", index.name)
    pending = {**next(index.iter_file("photo.md", include_inactive=True)),
               "id": _record("d").stable_id("demo", generation),
               "asset_key": "d" * 64 + ".png", "generation": generation}
    backend.rows[pending["id"]] = pending
    assert [row["generation"] for row in index.iter_metadata()] == [1]
    assert generations.active_generation("demo", "photo.md", index.name) == 1


def test_knowledge_collections_are_isolated(tmp_path):
    generations = MediaGenerationStore(tmp_path / "meta.db")
    assert MediaIndex("A", client=FakeMilvus(), generations=generations).name != MediaIndex(
        "B", client=FakeMilvus(), generations=generations,
    ).name


def test_asset_copy_is_immutable_and_isolated(tmp_path):
    source = tmp_path / "photo.png"
    source.write_bytes(b"first image bytes")
    first_store = MediaAssetStore("A", tmp_path)
    second_store = MediaAssetStore("B", tmp_path)
    first = first_store.put_file(source)
    second = second_store.put_file(source)
    assert first.created and second.created
    assert not first_store.put_file(source).created
    assert first.path != second.path
    source.write_bytes(b"replaced original")
    assert first_store.resolve(first.key).read_bytes() == b"first image bytes"
    assert not first_store.put_file(source).key == first.key


def test_store_rejects_path_escape_and_bad_key(tmp_path):
    other = tmp_path.parent / "other.png"
    other.write_bytes(b"outside")
    store = MediaAssetStore("demo", tmp_path)
    with pytest.raises(MediaStoreError):
        store.put_file(other)
    with pytest.raises(MediaStoreError):
        store.resolve("../other.png")
    other.unlink()


def test_store_rejects_insufficient_space(monkeypatch, tmp_path):
    source = tmp_path / "photo.png"
    source.write_bytes(b"some bytes")
    monkeypatch.setattr("jianghuai_app.media_store.shutil.disk_usage",
                        lambda path: type("Usage", (), {"free": 0})())
    with pytest.raises(MediaStoreError, match="空间不足"):
        MediaAssetStore("demo", tmp_path).put_file(source)
