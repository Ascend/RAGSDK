"""独立于文本向量集合的 Milvus 视觉媒体索引。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Iterable

from loguru import logger
from pymilvus import DataType, MilvusClient

from .media_generation import MediaGenerationStore, StaleMediaGeneration
from .runtime import _get_milvus_url


_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_16 = re.compile(r"^[0-9a-f]{16}$")
_ASSET_KEY = re.compile(r"^[0-9a-f]{64}\.(?:jpg|jpeg|png|mp4|avi|mov|mkv|flv|wmv|webm)$")
_OUTPUT_FIELDS = [
    "document_id", "source_file", "source_type", "asset_key", "sha256", "phash",
    "fingerprint_version", "model_id", "generation", "segment_index", "frame_index", "start_time", "end_time",
]


class MediaIndexError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaRecord:
    document_id: int
    source_file: str
    source_type: str
    asset_key: str
    sha256: str
    phash: str
    fingerprint_version: str
    model_id: str
    segment_index: int = 0
    frame_index: int = 0
    start_time: float = 0.0
    end_time: float = 0.0

    def stable_id(self, knowledge_name: str, generation: int) -> int:
        parts = (knowledge_name, self.source_file, str(generation), self.asset_key,
                 str(self.segment_index), str(self.frame_index))
        digest = hashlib.sha256("\0".join(parts).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    def validate(self) -> None:
        if not isinstance(self.document_id, int) or self.document_id < 0:
            raise ValueError("document_id 不合法")
        if (not isinstance(self.source_file, str) or not self.source_file
                or len(self.source_file) > 1024 or any(c in self.source_file for c in ("/", "\\", "\x00"))):
            raise ValueError("source_file 必须是文件名")
        if self.source_type not in {"image", "video"}:
            raise ValueError("source_type 不合法")
        if not _ASSET_KEY.fullmatch(self.asset_key):
            raise ValueError("asset_key 不合法")
        if not _HEX_64.fullmatch(self.sha256) or not _HEX_16.fullmatch(self.phash):
            raise ValueError("媒体指纹不合法")
        if (not self.fingerprint_version or len(self.fingerprint_version) > 32
                or not self.model_id or len(self.model_id) > 256):
            raise ValueError("视觉模型或指纹版本不合法")
        if (not isinstance(self.segment_index, int) or self.segment_index < 0
                or not isinstance(self.frame_index, int) or self.frame_index < 0
                or not 0 <= self.start_time <= self.end_time
                or not all(math.isfinite(x) for x in (self.start_time, self.end_time))):
            raise ValueError("视频片段信息不合法")


def _collection_name(knowledge_name: str) -> str:
    if not isinstance(knowledge_name, str) or not knowledge_name or len(knowledge_name) > 1024:
        raise ValueError("knowledge_name 不合法")
    digest = hashlib.sha256(knowledge_name.encode("utf-8")).hexdigest()[:24]
    return f"visual_media_{digest}"


def _model_hash(model_id: str) -> str:
    return hashlib.sha256(model_id.encode("utf-8")).hexdigest()


def _normalized_vector(values: Iterable[float], dim: int) -> list[float]:
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("视觉向量不合法") from exc
    if len(vector) != dim or not all(math.isfinite(value) for value in vector):
        raise ValueError("视觉向量维度不匹配或包含非有限数")
    return vector


class MediaIndex:
    def __init__(self, knowledge_name: str, client: MilvusClient | None = None,
                 generations: MediaGenerationStore | None = None,
                 collection_name: str | None = None):
        self.knowledge_name = knowledge_name
        self.base_name = _collection_name(knowledge_name)
        self._collection_name_override = collection_name
        self.client = client if client is not None else MilvusClient(_get_milvus_url())
        self.generations = generations if generations is not None else MediaGenerationStore()
        self.generations.migrate_legacy(knowledge_name, self.base_name)

    @property
    def name(self) -> str:
        return (self._collection_name_override
                or self.generations.active_collection(self.knowledge_name)
                or self.base_name)

    def exists(self, collection_name: str | None = None) -> bool:
        return self.client.has_collection(collection_name or self.name)

    def _schema_info(self, collection_name: str | None = None) -> tuple[int, str, str]:
        name = collection_name or self.name
        self.client.load_collection(name)
        description = self.client.describe_collection(name)
        try:
            fields = description["fields"]
            field = next(item for item in fields if item["name"] == "vector")
            dim = int(field["params"]["dim"])
            if not 1 <= dim <= 32768:
                raise ValueError("invalid vector dimension")
            raw = description.get("description")
            if raw:
                metadata = json.loads(raw)
                info = (dim, metadata["visual_model_hash"], metadata["fingerprint_version"])
            else:
                # 部分 Milvus Lite 版本不保留 schema.description；版本从独立的
                # SQLite 清单恢复，绝不使用本次请求的模型去猜已有索引的模型。
                info = self.generations.schema_info(self.knowledge_name, name)
                if info is None:
                    versions = {(row["model_id"], row["fingerprint_version"])
                                for row in self._iter_rows(
                                    name, "id >= 0", ["model_id", "fingerprint_version"])}
                    if len(versions) != 1:
                        raise ValueError("missing or inconsistent legacy index version")
                    model_id, version = versions.pop()
                    if not isinstance(model_id, str) or not 1 <= len(model_id) <= 256:
                        raise ValueError("invalid legacy model")
                    info = (dim, _model_hash(model_id), version)
            if (info[0] != dim or not isinstance(info[1], str)
                    or not _HEX_64.fullmatch(info[1]) or not isinstance(info[2], str)
                    or not 1 <= len(info[2]) <= 32):
                raise ValueError("invalid schema metadata")
            self.generations.save_schema_info(self.knowledge_name, name, info)
            return info
        except (KeyError, TypeError, ValueError, StopIteration) as exc:
            raise MediaIndexError("视觉索引结构或版本信息无法识别") from exc

    def ensure(self, dim: int, model_id: str, fingerprint_version: str) -> None:
        name = self.name
        if not isinstance(dim, int) or not 1 <= dim <= 32768:
            raise ValueError("视觉向量维度不合法")
        if not model_id or len(model_id) > 256 or not fingerprint_version or len(fingerprint_version) > 32:
            raise ValueError("视觉模型或指纹版本不合法")
        if self.exists(name):
            actual = self._schema_info(name)
            if actual != (dim, _model_hash(model_id), fingerprint_version):
                raise MediaIndexError("视觉模型、维度或指纹版本与现有索引不一致，须显式重建")
            self.client.load_collection(name)
            return
        metadata = json.dumps({"visual_model_hash": _model_hash(model_id), "fingerprint_version": fingerprint_version},
                              ensure_ascii=False)
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False, description=metadata)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="document_id", datatype=DataType.INT64)
        schema.add_field(field_name="generation", datatype=DataType.INT64)
        for field_name, length in (
            ("source_file", 1024), ("source_type", 16), ("asset_key", 80),
            ("sha256", 64), ("phash", 16), ("fingerprint_version", 32), ("model_id", 256),
        ):
            schema.add_field(field_name=field_name, datatype=DataType.VARCHAR, max_length=length)
        for field_name in ("segment_index", "frame_index"):
            schema.add_field(field_name=field_name, datatype=DataType.INT64)
        for field_name in ("start_time", "end_time"):
            schema.add_field(field_name=field_name, datatype=DataType.DOUBLE)
        params = self.client.prepare_index_params()
        params.add_index(field_name="vector", index_name="visual_index", index_type="FLAT", metric_type="COSINE")
        try:
            self.client.create_collection(collection_name=name, schema=schema, index_params=params)
        except Exception:
            # 并发首写可能已由另一个请求创建；仅在结构完全一致时继续。
            if not self.exists(name) or self._schema_info(name) != (
                    dim, _model_hash(model_id), fingerprint_version):
                raise
        try:
            self.generations.save_schema_info(
                self.knowledge_name, name, (dim, _model_hash(model_id), fingerprint_version))
        except ValueError as exc:
            raise MediaIndexError(str(exc)) from exc
        self.client.load_collection(name)

    def _iter_rows(self, collection_name: str, filter_expression: str, output_fields: list[str]):
        self.client.load_collection(collection_name)
        iterator = self.client.query_iterator(collection_name=collection_name, filter=filter_expression,
                                              output_fields=output_fields, batch_size=1000)
        try:
            while True:
                rows = iterator.next()
                if not rows:
                    break
                yield from rows
        finally:
            iterator.close()

    def iter_file(self, source_file: str, *, include_inactive: bool = False):
        name = self.name
        if not self.exists(name):
            return
        if not isinstance(source_file, str) or not source_file:
            raise ValueError("source_file 不合法")
        value = json.dumps(source_file, ensure_ascii=False)
        for row in self._iter_rows(name, f"source_file == {value}", ["id", *_OUTPUT_FIELDS]):
            if include_inactive or self._is_active(row, name):
                yield row

    def iter_metadata(self, *, include_inactive: bool = False):
        name = self.name
        if self.exists(name):
            for row in self._iter_rows(name, "id >= 0", ["id", *_OUTPUT_FIELDS]):
                if include_inactive or self._is_active(row, name):
                    yield row

    def _is_active(self, row: dict, collection_name: str | None = None) -> bool:
        return self.generations.is_active(
            self.knowledge_name, row["source_file"], row["generation"],
            collection_name or self.name,
        )

    def is_active_row(self, row: dict) -> bool:
        return self._is_active(row)

    def replace_file(self, source_file: str, records: list[MediaRecord],
                     vectors: list[Iterable[float]]) -> None:
        if not records or len(records) != len(vectors):
            raise ValueError("媒体记录和向量数量必须相等且非空")
        for record in records:
            record.validate()
            if (record.source_file != source_file or record.model_id != records[0].model_id
                    or record.fingerprint_version != records[0].fingerprint_version):
                raise ValueError("一批媒体记录只能对应一个文件、模型和指纹版本")
        try:
            supplied = [list(vector) for vector in vectors]
        except TypeError as exc:
            raise ValueError("视觉向量不合法") from exc
        dim = len(supplied[0])
        normalized = [_normalized_vector(vector, dim) for vector in supplied]
        self.ensure(dim, records[0].model_id, records[0].fingerprint_version)
        name = self.name
        generation = self.generations.reserve(
            self.knowledge_name, source_file, name,
        )
        payload = [{"id": record.stable_id(self.knowledge_name, generation),
                    "vector": vector, "generation": generation, **record.__dict__}
                   for record, vector in zip(records, normalized)]
        new_ids = {row["id"] for row in payload}
        if len(new_ids) != len(payload):
            raise ValueError("同一文件内存在重复的片段/帧记录")
        try:
            self.client.upsert(collection_name=name, data=payload)
            self.client.flush(name)
            # SQLite 中的这次条件更新是唯一的生效点。崩溃或并发落后时旧版本仍可见。
            self.generations.activate(
                self.knowledge_name, source_file, generation, name,
            )
        except Exception:
            try:
                self.client.delete(collection_name=name, ids=list(new_ids))
            except Exception:
                logger.exception("视觉索引失败后的新增记录清理也失败，请重试文件索引")
            raise
        # 只清理早于自己的版本；并发较新的重处理即使已激活也不能被本任务删掉。
        obsolete = [row["id"] for row in self._iter_rows(
                        name, f"source_file == {json.dumps(source_file, ensure_ascii=False)}",
                        ["id", *_OUTPUT_FIELDS])
                    if row["generation"] < generation]
        if obsolete:
            try:
                self.client.delete(collection_name=name, ids=obsolete)
                self.client.flush(name)
            except Exception:
                logger.exception("旧视觉索引清理失败；旧版本已不可见，可稍后重试清理")

    def delete_file(self, source_file: str) -> None:
        if not isinstance(source_file, str) or not source_file:
            raise ValueError("source_file 不合法")
        name = self.name
        # 先切断可见性，再清理 Milvus；清理失败也不能让旧记录重新出现。
        self.generations.deactivate(self.knowledge_name, source_file, name)
        if self.exists(name):
            value = json.dumps(source_file, ensure_ascii=False)
            self.client.delete(collection_name=name, filter=f"source_file == {value}")
            self.client.flush(name)

    def drop(self) -> None:
        name = self.name
        if self.exists(name):
            self.client.drop_collection(name)

    def cleanup_inactive(self) -> int:
        """清理已经不生效的物理记录；调用方须与入库流程互斥。"""
        name = self.name
        if not self.exists(name):
            return 0
        obsolete = [row["id"] for row in self._iter_rows(
                        name, "id >= 0", ["id", *_OUTPUT_FIELDS])
                    if not self._is_active(row, name)]
        if obsolete:
            self.client.delete(collection_name=name, ids=obsolete)
            self.client.flush(name)
        return len(obsolete)

    def search(self, vector: Iterable[float], model_id: str, fingerprint_version: str,
               top_k: int) -> list[dict]:
        name = self.name
        if not self.exists(name):
            return []
        dim, actual_model, actual_fingerprint = self._schema_info(name)
        if (actual_model, actual_fingerprint) != (_model_hash(model_id), fingerprint_version):
            raise MediaIndexError("视觉模型或指纹版本与现有索引不一致，须显式重建")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k 不合法")
        query = _normalized_vector(vector, dim)
        iterator = self.client.search_iterator(
            collection_name=name, anns_field="vector", data=[query],
            batch_size=max(32, top_k), output_fields=_OUTPUT_FIELDS,
            # Milvus Lite / 旧版服务不支持 Search Iterator V2。pymilvus 回退 V1 时
            # 不能总是从索引元数据推断度量类型，必须与建索引时的 COSINE 显式一致。
            search_params={"metric_type": "COSINE", "params": {}},
        )
        visible = []
        try:
            while len(visible) < top_k:
                page = iterator.next()
                if not page:
                    break
                for group in page.get_res():
                    for hit in group:
                        entity = hit.get("entity", {})
                        row = {"id": hit.id, "score": float(hit.distance), **entity}
                        if self._is_active(row, name):
                            visible.append(row)
                            if len(visible) >= top_k:
                                break
                    if len(visible) >= top_k:
                        break
        finally:
            iterator.close()
        return visible

    def get(self, record_id: int) -> dict | None:
        name = self.name
        if not self.exists(name):
            return None
        self.client.load_collection(name)
        rows = self.client.get(collection_name=name, ids=[record_id], output_fields=_OUTPUT_FIELDS)
        if rows and self._is_active(rows[0], name):
            return rows[0]
        return None
