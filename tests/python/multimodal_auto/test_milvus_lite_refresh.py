"""Prevent the repeated 30-second Lite refresh waits observed during live ingestion."""
from unittest.mock import Mock

import pytest
from pymilvus import MilvusClient

from mx_rag.storage.milvus_compat import is_milvus_lite_client
pytest.importorskip("sqlalchemy", reason="Storage adapters require the server's SQLAlchemy dependency")
from mx_rag.storage.document_store.milvus_storage import MilvusDocstore
from mx_rag.storage.vectorstore.milvus import MilvusDB


@pytest.mark.parametrize("alias,local", [
    ("./data/milvus.db", True),
    ("/tmp/independent-test.db", True),
    ("C:\\data\\test.db", True),
    ("http://localhost:19530", False),
    ("https://host.example/something.db", False),
    ("tcp:remote.db", False),
    ("unknown-alias", False),
    (None, False),
])
def test_only_local_filename_aliases_are_classified_as_lite(alias, local):
    client = Mock(spec=MilvusClient)
    client._using = alias
    assert is_milvus_lite_client(client) is local


@pytest.mark.parametrize("store_type", [MilvusDB, MilvusDocstore])
def test_local_lite_skips_unsupported_refresh_on_first_flush(store_type):
    client = Mock(spec=MilvusClient)
    client._using = "/tmp/isolated-milvus.db"
    client.has_collection.return_value = True
    store = store_type(client, "test_collection")
    store.flush()
    store.flush()
    client.refresh_load.assert_not_called()


@pytest.mark.parametrize("store_type", [MilvusDB, MilvusDocstore])
def test_remote_milvus_keeps_refresh_and_failure_fallback(store_type):
    client = Mock(spec=MilvusClient)
    client._using = "https://remote.example:19530"
    client.has_collection.return_value = True
    store = store_type(client, "test_collection")
    store.flush()
    client.refresh_load.assert_called_once_with(collection_name="test_collection", timeout=30)
    client.refresh_load.side_effect = RuntimeError("temporary service failure")
    store.flush()
    store.flush()
    assert client.refresh_load.call_count == 2
