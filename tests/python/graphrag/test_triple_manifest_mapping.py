"""Regression tests for triple vector id manifest mapping."""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from mx_rag.graphrag.graph_rag_model import GraphRAGModel
from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph


class _FakeChunkStore:
    def __init__(self, total):
        self.total = total

    def get_ntotal(self):
        return self.total

    def get_all_document_id(self):
        return []

    def delete(self, *_args, **_kwargs):
        return None

    def add(self, *_args, **_kwargs):
        return list(range(self.total))


class _FakeVectorStore:
    def __init__(self, ids=None, scores=None, total=0, stored_ids=None):
        self.ids = ids if ids is not None else []
        self.scores = scores if scores is not None else []
        self.total = total
        self.stored_ids = list(stored_ids) if stored_ids is not None else []
        self.added_ids = []

    def search(self, _query_vectors, _top_k):
        return self.scores, self.ids

    def ntotal(self):
        return self.total

    def get_all_ids(self):
        return list(self.stored_ids)

    def clear(self):
        self.total = 0
        self.stored_ids = []
        self.added_ids = []

    def add(self, vectors, ids=None):
        added = list(ids) if ids is not None else []
        self.added_ids.extend(added)
        self.stored_ids.extend(added)
        self.total += len(vectors)

    def save(self):
        return None


def _build_graph():
    graph = NetworkxGraph(is_digraph=True)
    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")
    graph.add_node("D")
    graph.add_edge("A", "B", relation="r1")
    graph.add_edge("C", "D", relation="r2")
    return graph


class TripleManifestMappingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.manifest_path = os.path.join(self.temp_dir.name, "triples_manifest.json")
        self.graph = _build_graph()

    def _model(self, vector_store, manifest_path=""):
        with patch.object(GraphRAGModel, "_initialize_databases", return_value=None):
            return GraphRAGModel(
                llm=Mock(),
                llm_config=Mock(),
                embed_func=Mock(return_value=[[0.1], [0.2]]),
                graph_store=self.graph,
                vector_store=Mock(),
                triples_vector_store=vector_store,
                triples_chunks_store=_FakeChunkStore(2),
                triples_manifest_path=manifest_path,
            )

    def test_sparse_vector_ids_are_mapped_through_manifest(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"A r1 B": 100, "C r2 D": 0}, handle)
        vector_store = _FakeVectorStore(
            ids=[[100, 0]], scores=[[0.9, 0.8]], total=2, stored_ids=[100, 0]
        )
        model = self._model(vector_store, self.manifest_path)

        triples, scores = model.query_to_triples_by_semantic("query", top_k=2)

        self.assertEqual(triples[0], ["A", "C"])
        self.assertEqual(triples[1], ["r1", "r2"])
        self.assertEqual(triples[2], ["B", "D"])
        self.assertEqual(scores, [0.9, 0.8])

    def test_out_of_range_id_is_filtered_without_index_error(self):
        vector_store = _FakeVectorStore(ids=[[5]], scores=[[0.7]], total=1)
        model = self._model(vector_store, manifest_path="")

        triples, scores = model.query_to_triples_by_semantic("query", top_k=1)

        self.assertEqual(triples, [[], [], []])
        self.assertEqual(scores, [])

    def test_legacy_fallback_uses_shortest_triple_list(self):
        vector_store = _FakeVectorStore(ids=[[0]], scores=[[0.7]], total=1)
        model = self._model(vector_store, manifest_path="")
        model.triple_names = ["A r1 B"]
        model.head_nodes = ["A"]
        model.relations = []
        model.tail_nodes = ["B"]
        model._triple_database_initialized = True
        model._triple_database_manifest_signature = None

        triples, scores = model.query_to_triples_by_semantic("query", top_k=1)

        self.assertEqual(triples, [[], [], []])
        self.assertEqual(scores, [])

    def test_same_count_different_vector_ids_triggers_rebuild(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"A r1 B": 0, "C r2 D": 1}, handle)
        vector_store = _FakeVectorStore(total=2, stored_ids=[0, 99])
        model = self._model(vector_store, self.manifest_path)

        model._build_triple_embedding_database()

        self.assertEqual(vector_store.added_ids, [0, 1])
        self.assertEqual(vector_store.get_all_ids(), [0, 1])
        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest, {"A r1 B": 0, "C r2 D": 1})

    def test_rebuild_rewrites_manifest_to_contiguous_ids(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"stale": 99}, handle)
        vector_store = _FakeVectorStore(total=1)
        model = self._model(vector_store, self.manifest_path)

        model._build_triple_embedding_database()

        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest, {"A r1 B": 0, "C r2 D": 1})
        self.assertEqual(vector_store.added_ids, [0, 1])
        self.assertEqual(model._triple_parts_by_vector_id()[1], ("C", "r2", "D"))

    def test_corrupt_manifest_skips_rebuild_instead_of_clearing_store(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            handle.write("{not valid json")
        vector_store = _FakeVectorStore(total=2, stored_ids=[0, 1])
        model = self._model(vector_store, self.manifest_path)

        model._build_triple_embedding_database()
        triples, scores = model.query_to_triples_by_semantic("query", top_k=2)

        self.assertEqual(vector_store.added_ids, [])
        self.assertEqual(vector_store.get_all_ids(), [0, 1])
        self.assertEqual(triples, [[], [], []])
        self.assertEqual(scores, [])
        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "{not valid json")

    def test_reverse_id_map_is_cached_between_queries(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"A r1 B": 100, "C r2 D": 0}, handle)
        vector_store = _FakeVectorStore(
            ids=[[100, 0]], scores=[[0.9, 0.8]], total=2, stored_ids=[100, 0]
        )
        model = self._model(vector_store, self.manifest_path)

        first = model._triple_parts_by_vector_id()
        with patch.object(model, "_load_triple_manifest", side_effect=AssertionError("manifest reloaded")):
            second = model._triple_parts_by_vector_id()

        self.assertIs(first, second)
        self.assertEqual(first[100], ("A", "r1", "B"))

    def test_index_state_sentinel_avoids_full_id_enumeration(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"A r1 B": 100, "C r2 D": 0}, handle)
        vector_store = _FakeVectorStore(total=2, stored_ids=[100, 0])
        model = self._model(vector_store, self.manifest_path)
        calls = []
        original_get_all_ids = vector_store.get_all_ids

        def counting_get_all_ids():
            calls.append(1)
            return original_get_all_ids()

        vector_store.get_all_ids = counting_get_all_ids
        model._build_triple_embedding_database()
        self.assertEqual(len(calls), 1)

        model._triple_database_initialized = False
        model._triple_database_manifest_signature = None
        model._build_triple_embedding_database()
        self.assertEqual(len(calls), 1)
        self.assertEqual(vector_store.added_ids, [])

    def test_filtered_sentinel_id_keeps_score_alignment(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"A r1 B": 100, "C r2 D": 0}, handle)
        vector_store = _FakeVectorStore(
            ids=[[-1, 100, 0]],
            scores=[[0.95, 0.9, 0.8]],
            total=2,
            stored_ids=[100, 0],
        )
        model = self._model(vector_store, self.manifest_path)

        triples, scores = model.query_to_triples_by_semantic("query", top_k=3)

        self.assertEqual(triples[0], ["A", "C"])
        self.assertEqual(scores, [0.9, 0.8])

    def test_missing_score_defaults_to_zero_without_shifting(self):
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump({"A r1 B": 100, "C r2 D": 0}, handle)
        vector_store = _FakeVectorStore(
            ids=[[100, 0]], scores=[[0.9]], total=2, stored_ids=[100, 0]
        )
        model = self._model(vector_store, self.manifest_path)

        triples, scores = model.query_to_triples_by_semantic("query", top_k=2)

        self.assertEqual(triples[0], ["A", "C"])
        self.assertEqual(scores, [0.9, 0.0])


if __name__ == "__main__":
    unittest.main()
