"""Regression tests for partial-ingest rollback and markers."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph
from mx_rag.graphrag.graphrag_pipeline import GraphRAGPipeline

TEST_TMP_PARENT = Path(__file__).resolve().parents[3] / "tests" / ".tmp"
TEST_TMP_PARENT.mkdir(parents=True, exist_ok=True)


class _FakeKnowledgeDB:
    def __init__(self, exists=True):
        self.exists = exists
        self.deleted = []

    def check_document_exist(self, _name):
        return self.exists

    def delete_file(self, name):
        self.deleted.append(name)
        self.exists = False


class _DeleteRecorder:
    def __init__(self):
        self.deleted = []

    def delete(self, ids):
        self.deleted.extend(ids)


class _FailingDeleteRecorder:
    def __init__(self):
        self.calls = 0

    def delete(self, _ids):
        self.calls += 1
        raise RuntimeError("vector delete failed")


class _VectorAddRecorder:
    def __init__(self):
        self.added = []

    def add(self, ids, vectors):
        self.added.append(list(ids))


class _FailingChunkStore:
    def add(self, *_args, **_kwargs):
        raise RuntimeError("chunk add failed")


class _ChunkDeleteRecorder:
    def __init__(self):
        self.deleted = []

    def delete_by_ids(self, ids):
        self.deleted.extend(ids)


def _write_manifest(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle)


class IngestMarkerTests(unittest.TestCase):
    def setUp(self):
        from jianghuai_app import ingestion_service
        self.module = ingestion_service
        self.temp = tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT)
        self.addCleanup(self.temp.cleanup)
        self.old_upload_dir = ingestion_service.upload_file_dir
        ingestion_service.upload_file_dir = self.temp.name

    def tearDown(self):
        self.module.upload_file_dir = self.old_upload_dir

    def test_marker_state_transitions_and_clear(self):
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "unknown")
        self.module._mark_ingest_started("kb", "a.md")
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "partial")
        self.module._mark_ingest_ready("kb", "a.md")
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "ready")
        self.module._clear_ingest_markers("kb", "a.md")
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "unknown")

    def test_rollback_removes_chunks_graph_subgraph_and_markers(self):
        pipeline = SimpleNamespace(
            work_dir=self.temp.name,
            graph_name="g",
            delete_file=Mock(),
        )
        sub_dir = os.path.join(self.temp.name, "subgraphs", "g")
        os.makedirs(sub_dir)
        sub_path = os.path.join(sub_dir, "a_md_subgraph.json")
        with open(sub_path, "w", encoding="utf-8") as handle:
            handle.write("{}")
        self.module._mark_ingest_started("kb", "a.md")
        db = _FakeKnowledgeDB(exists=True)

        with patch.object(self.module, "get_knowledge_db", return_value=db), \
                patch.object(self.module, "get_pipeline", return_value=pipeline):
            steps = self.module._rollback_ingest("kb", "a.md")

        self.assertEqual(db.deleted, ["a.md"])
        pipeline.delete_file.assert_called_once_with("a.md")
        self.assertFalse(os.path.exists(sub_path))
        self.assertEqual(steps["chunks"], "ok")
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "unknown")


class PipelineDeleteFileTests(unittest.TestCase):
    def test_shared_edge_and_node_are_preserved_for_other_file(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT) as tmp:
            graph = NetworkxGraph(is_digraph=True)
            graph.add_node("A", file_id="a.md,b.md")
            graph.add_node("B", file_id="a.md,b.md")
            graph.add_node("C", file_id="a.md")
            graph.add_node("raw", file_id="a.md")
            graph.add_node("D", file_id="a.md")
            graph.add_edge("A", "B", relation="shared", file_id="a.md,b.md")
            graph.add_edge("B", "C", relation="exclusive", file_id="a.md")
            graph.add_edge("B", "raw", relation="text_conclude", file_id="a.md")
            graph.add_edge("B", "D", relation="other", file_id="b.md")

            pipeline = object.__new__(GraphRAGPipeline)
            pipeline.graph = graph
            pipeline.graph_save_path = os.path.join(tmp, "graph.json")
            pipeline.node_manifest_path = os.path.join(tmp, "node_manifest.json")
            pipeline.triples_manifest_path = os.path.join(tmp, "triples_manifest.json")
            pipeline.triples_chunks_manifest_path = os.path.join(tmp, "chunks_manifest.json")
            pipeline.node_vector_store = _DeleteRecorder()
            pipeline.triples_vector_store = _DeleteRecorder()
            pipeline.triples_chunks_store = _ChunkDeleteRecorder()
            pipeline._rag_model_cache = {}
            _write_manifest(pipeline.node_manifest_path, {"A": 0, "B": 1, "C": 2, "raw": 3, "D": 4})
            _write_manifest(pipeline.triples_manifest_path, {"B exclusive C": 5})
            _write_manifest(pipeline.triples_chunks_manifest_path, {"B->&exclusive->&C": 7})

            pipeline.delete_file("a.md")

            self.assertTrue(graph.has_edge("A", "B"))
            self.assertEqual(graph.get_edge_attributes("A", "B", "file_id"), "b.md")
            self.assertFalse(graph.has_edge("B", "C"))
            self.assertFalse(graph.has_edge("B", "raw"))
            self.assertTrue(graph.has_node("A"))
            self.assertTrue(graph.has_node("B"))
            self.assertFalse(graph.has_node("C"))
            self.assertFalse(graph.has_node("raw"))
            self.assertTrue(graph.has_node("D"))
            self.assertEqual(graph.get_node_attributes("D", "file_id"), "")
            self.assertEqual(graph.get_node_attributes("A", "file_id"), "b.md")
            with open(pipeline.node_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"A": 0, "B": 1, "D": 4})
            with open(pipeline.triples_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {})
            with open(pipeline.triples_chunks_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {})
            self.assertEqual(pipeline.node_vector_store.deleted, [2, 3])
            self.assertEqual(pipeline.triples_vector_store.deleted, [5])
            self.assertEqual(pipeline.triples_chunks_store.deleted, [7])

    def test_full_path_file_id_matches_bare_filename(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT) as tmp:
            graph = NetworkxGraph(is_digraph=True)
            graph.add_node("A", file_id="/uploads/a.csv,/uploads/b.csv")
            graph.add_node("B", file_id="/uploads/a.csv")
            graph.add_node("C", file_id="/uploads/a.csv")
            graph.add_edge(
                "A", "B", relation="shared",
                file_id="/uploads/a.csv,/uploads/b.csv",
            )
            graph.add_edge(
                "B", "C", relation="exclusive",
                file_id="/uploads/a.csv",
            )

            pipeline = object.__new__(GraphRAGPipeline)
            pipeline.graph = graph
            pipeline.graph_save_path = os.path.join(tmp, "graph.json")
            pipeline.node_manifest_path = os.path.join(tmp, "node.json")
            pipeline.triples_manifest_path = os.path.join(tmp, "triples.json")
            pipeline.triples_chunks_manifest_path = os.path.join(tmp, "chunks.json")
            pipeline.node_vector_store = _DeleteRecorder()
            pipeline.triples_vector_store = _DeleteRecorder()
            pipeline.triples_chunks_store = _ChunkDeleteRecorder()
            pipeline._rag_model_cache = {}
            _write_manifest(pipeline.node_manifest_path, {"A": 0, "B": 1, "C": 2})
            _write_manifest(pipeline.triples_manifest_path, {})
            _write_manifest(pipeline.triples_chunks_manifest_path, {})

            pipeline.delete_file("a.csv")

            self.assertTrue(graph.has_edge("A", "B"))
            self.assertFalse(graph.has_edge("B", "C"))
            self.assertEqual(
                graph.get_edge_attributes("A", "B", "file_id"),
                "/uploads/b.csv",
            )
            self.assertEqual(
                graph.get_node_attributes("A", "file_id"),
                "/uploads/b.csv",
            )
            self.assertEqual(graph.get_node_attributes("B", "file_id"), "")
            self.assertFalse(graph.has_node("C"))
            self.assertEqual(pipeline.node_vector_store.deleted, [2])
            with open(pipeline.node_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"A": 0, "B": 1})

    def test_vector_delete_failure_keeps_manifest_and_allows_retry(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT) as tmp:
            graph = NetworkxGraph(is_digraph=True)
            graph.add_node("A", file_id="a.md")
            graph.add_node("B", file_id="a.md")
            graph.add_edge("A", "B", relation="rel", file_id="a.md")

            pipeline = object.__new__(GraphRAGPipeline)
            pipeline.graph = graph
            pipeline.graph_save_path = os.path.join(tmp, "graph.json")
            pipeline.node_manifest_path = os.path.join(tmp, "node.json")
            pipeline.triples_manifest_path = os.path.join(tmp, "triples.json")
            pipeline.triples_chunks_manifest_path = os.path.join(tmp, "chunks.json")
            pipeline.node_vector_store = _DeleteRecorder()
            pipeline.triples_vector_store = _FailingDeleteRecorder()
            pipeline.triples_chunks_store = _ChunkDeleteRecorder()
            pipeline._rag_model_cache = {}
            _write_manifest(pipeline.node_manifest_path, {"A": 0, "B": 1})
            _write_manifest(pipeline.triples_manifest_path, {"A rel B": 2})
            _write_manifest(
                pipeline.triples_chunks_manifest_path, {"A->&rel->&B": 3}
            )

            with self.assertRaises(RuntimeError):
                pipeline.delete_file("a.md")

            self.assertTrue(graph.has_edge("A", "B"))
            self.assertTrue(graph.has_node("A"))
            self.assertTrue(graph.has_node("B"))
            with open(pipeline.triples_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"A rel B": 2})
            with open(
                pipeline.triples_chunks_manifest_path, encoding="utf-8"
            ) as handle:
                self.assertEqual(json.load(handle), {"A->&rel->&B": 3})
            self.assertEqual(pipeline.triples_vector_store.calls, 1)

            pipeline.triples_vector_store = _DeleteRecorder()
            pipeline.delete_file("a.md")

            self.assertFalse(graph.has_edge("A", "B"))
            self.assertFalse(graph.has_node("A"))
            self.assertFalse(graph.has_node("B"))
            self.assertEqual(pipeline.triples_vector_store.deleted, [2])
            self.assertEqual(pipeline.triples_chunks_store.deleted, [3])
            with open(pipeline.node_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {})
            with open(pipeline.triples_manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {})
            with open(
                pipeline.triples_chunks_manifest_path, encoding="utf-8"
            ) as handle:
                self.assertEqual(json.load(handle), {})

class AdditionalRollbackContractTests(unittest.TestCase):
    def setUp(self):
        from jianghuai_app import ingestion_service
        self.module = ingestion_service
        self.temp = tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT)
        self.addCleanup(self.temp.cleanup)
        self.old_upload_dir = ingestion_service.upload_file_dir
        ingestion_service.upload_file_dir = self.temp.name

    def tearDown(self):
        self.module.upload_file_dir = self.old_upload_dir

    def test_rollback_failure_keeps_partial_marker(self):
        pipeline = SimpleNamespace(
            work_dir=self.temp.name,
            graph_name="g",
            delete_file=Mock(side_effect=RuntimeError("graph delete failed")),
        )
        db = _FakeKnowledgeDB(exists=True)
        self.module._mark_ingest_started("kb", "a.md")

        with patch.object(self.module, "get_knowledge_db", return_value=db),                 patch.object(self.module, "get_pipeline", return_value=pipeline):
            steps = self.module._rollback_ingest("kb", "a.md")

        self.assertTrue(str(steps["graph"]).startswith("failed:"))
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "partial")

    def test_rollback_handles_knowledge_db_init_failure(self):
        pipeline = SimpleNamespace(
            work_dir=self.temp.name,
            graph_name="g",
            delete_file=Mock(),
        )
        self.module._mark_ingest_started("kb", "a.md")

        with patch.object(self.module, "get_knowledge_db", side_effect=RuntimeError("db down")),                 patch.object(self.module, "get_pipeline", return_value=pipeline):
            steps = self.module._rollback_ingest("kb", "a.md")

        self.assertTrue(str(steps["chunks"]).startswith("failed:"))
        self.assertEqual(steps["graph"], "ok")
        self.assertEqual(self.module._ingest_state("kb", "a.md"), "partial")

    def test_partial_preclean_exception_is_reported_and_progress_settles(self):
        parsed = {
            "filename": "test.xls",
            "file_obj": Path("test.xls"),
            "texts": ["text"],
            "meta_data": [{}],
            "docs": [object()],
        }
        with patch.object(self.module, "_ingest_state", return_value="partial"),                 patch.object(self.module, "_rollback_ingest", side_effect=RuntimeError("rollback boom")),                 patch.object(self.module, "_progress_step"),                 patch.object(self.module, "_progress_file_done") as progress:
            result = asyncio.run(self.module._ingest_file(parsed, "kb"))

        self.assertIn("上次入库残渣清理失败", result["error_info"])
        progress.assert_called_once()

    def test_clearing_knowledge_markers_removes_all_docs(self):
        self.module._mark_ingest_started("kb", "a.md")
        self.module._mark_ingest_ready("kb", "b.md")

        self.module._clear_knowledge_ingest_markers("kb")

        self.assertEqual(self.module._ingest_state("kb", "a.md"), "unknown")
        self.assertEqual(self.module._ingest_state("kb", "b.md"), "unknown")

    def test_vector_sync_failure_saves_manifest_and_raises(self):
        class EmbeddingModel:
            def __init__(self):
                self.calls = 0

            def embed_documents(self, texts, batch_size=1):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("embedding down")
                return [[0.1] for _ in texts]

        with tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT) as tmp:
            manifest_path = os.path.join(tmp, "manifest.json")
            vector_store = _VectorAddRecorder()
            pipeline = object.__new__(GraphRAGPipeline)
            pipeline.embedding_model = EmbeddingModel()
            pipeline._disable_auto_save = Mock(return_value=False)
            pipeline._enable_auto_save_and_flush = Mock()

            with self.assertRaises(RuntimeError):
                pipeline._sync_vector_store_incremental(
                    ["a", "b"], vector_store, manifest_path, 1, "test"
                )

            with open(manifest_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"a": 0})
            self.assertEqual(vector_store.added, [[0]])

    def test_triple_chunk_sync_failure_raises(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT) as tmp:
            manifest_path = os.path.join(tmp, "chunks.json")
            pipeline = object.__new__(GraphRAGPipeline)
            pipeline.triples_chunks_manifest_path = manifest_path
            pipeline.triples_chunks_store = _FailingChunkStore()

            with self.assertRaises(RuntimeError):
                pipeline._sync_triples_chunks_store_incremental(["a->&r->&b"])

    def test_ingest_completeness_rejects_failed_chunks(self):
        with self.assertRaises(RuntimeError):
            self.module._ensure_ingest_complete({"remaining_failed_chunk_count": 1})
        self.module._ensure_ingest_complete({"remaining_failed_chunk_count": 0})

    def test_upload_skip_disposition_ready_partial_unknown(self):
        from jianghuai_app import upload_service

        with patch.object(upload_service, "_ingest_state", return_value="ready"):
            self.assertTrue(upload_service._should_skip_existing_ingest("kb", "a.md"))
        with patch.object(upload_service, "_ingest_state", return_value="partial"):
            self.assertFalse(upload_service._should_skip_existing_ingest("kb", "a.md"))
        with patch.object(upload_service, "_ingest_state", return_value="unknown"):
            self.assertTrue(upload_service._should_skip_existing_ingest("kb", "a.md"))


class EmptyPipelineDeleteTests(unittest.TestCase):
    def test_empty_graph_and_missing_manifests_are_idempotent(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP_PARENT) as tmp:
            pipeline = object.__new__(GraphRAGPipeline)
            pipeline.graph = NetworkxGraph(is_digraph=True)
            pipeline.graph_save_path = os.path.join(tmp, "graph.json")
            pipeline.work_dir = tmp
            pipeline.graph_name = "g"
            pipeline.node_manifest_path = os.path.join(tmp, "node.json")
            pipeline.triples_manifest_path = os.path.join(tmp, "triples.json")
            pipeline.triples_chunks_manifest_path = os.path.join(tmp, "chunks.json")
            pipeline.node_vector_store = _DeleteRecorder()
            pipeline.triples_vector_store = _DeleteRecorder()
            pipeline.triples_chunks_store = _ChunkDeleteRecorder()
            pipeline._rag_model_cache = {}

            pipeline.delete_file("a.md")
            pipeline.delete_file("a.md")

            self.assertEqual(pipeline.node_vector_store.deleted, [])
            self.assertEqual(pipeline.triples_vector_store.deleted, [])
            self.assertEqual(pipeline.triples_chunks_store.deleted, [])
