"""设置 RAGSDK_TEST_MILVUS_URL 后运行的阶段 3 真实服务冒烟测试。"""

import os
import uuid

import pytest
from pymilvus import MilvusClient

from jianghuai_app.media_generation import MediaGenerationStore
from jianghuai_app.media_index import MediaIndex, MediaRecord


@pytest.mark.skipif(not os.environ.get("RAGSDK_TEST_MILVUS_URL"), reason="未配置测试专用 Milvus 服务")
def test_live_media_collection_lifecycle(tmp_path):
    client = MilvusClient(os.environ["RAGSDK_TEST_MILVUS_URL"])
    index = MediaIndex(f"visual_test_{uuid.uuid4().hex}", client=client,
                       generations=MediaGenerationStore(tmp_path / "meta.db"))
    record = MediaRecord(
        document_id=1, source_file="sample.png", source_type="image",
        asset_key="a" * 64 + ".png", sha256="a" * 64,
        phash="b" * 16, fingerprint_version="phash-color-v1", model_id="clip-test",
    )
    try:
        index.replace_file("sample.png", [record], [[0.1, 0.2, 0.3, 0.4]])
        assert index.get(record.stable_id(index.knowledge_name, 1)) is not None
        assert index.search([0.1, 0.2, 0.3, 0.4], "clip-test", "phash-color-v1", 1)
        index.delete_file("sample.png")
        assert list(index.iter_file("sample.png")) == []
    finally:
        index.drop()
