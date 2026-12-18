"""空图谱三元组检索降级：不应再对空列表调用 Docstore.add。"""

import unittest
from unittest.mock import Mock, patch

from mx_rag.graphrag.graph_rag_model import GraphRAGModel


class EmptyTriplesDegradationTest(unittest.TestCase):
    def _build_model(self, edges):
        graph = Mock()
        graph.get_edges.return_value = edges
        graph.number_of_nodes.return_value = 1
        graph.number_of_edges.return_value = len(edges)

        chunks_store = Mock()
        chunks_store.get_ntotal.return_value = 0
        chunks_store.get_all_document_id.return_value = []

        triples_vector = Mock()
        triples_vector.ntotal.return_value = 0

        with patch.object(GraphRAGModel, "_initialize_databases", return_value=None):
            model = GraphRAGModel(
                llm=Mock(),
                llm_config=Mock(),
                embed_func=Mock(return_value=[]),
                graph_store=graph,
                vector_store=Mock(),
                triples_vector_store=triples_vector,
                triples_chunks_store=chunks_store,
                batch_size=1,
            )
        model._triple_database_initialized = False
        return model, chunks_store, triples_vector

    def test_empty_graph_skips_add(self):
        model, chunks_store, _ = self._build_model([])

        model._build_triple_chunk_database()

        self.assertEqual([], model.triple_names)
        chunks_store.add.assert_not_called()

    def test_only_text_conclude_edges_skip_add(self):
        model, chunks_store, _ = self._build_model([
            ("chunk", "entity", {"relation": "text_conclude"}),
        ])

        model._build_triple_chunk_database()

        self.assertEqual([], model.triple_names)
        chunks_store.add.assert_not_called()

    def test_stale_triples_are_cleared_when_graph_becomes_empty(self):
        model, chunks_store, _ = self._build_model([])
        chunks_store.get_ntotal.return_value = 2
        chunks_store.get_all_document_id.return_value = [0, 1]

        model._build_triple_chunk_database()

        chunks_store.delete.assert_any_call(0)
        chunks_store.delete.assert_any_call(1)
        chunks_store.add.assert_not_called()

    def test_missing_relation_field_is_skipped(self):
        model, chunks_store, _ = self._build_model([
            ("a", "b", {}),
        ])

        model._build_triple_chunk_database()

        self.assertEqual([], model.triple_names)
        chunks_store.add.assert_not_called()

    def test_normal_triples_are_added(self):
        model, chunks_store, _ = self._build_model([
            ("a", "b", {"relation": "属于"}),
        ])

        model._build_triple_chunk_database()

        self.assertEqual(["a 属于 b"], model.triple_names)
        chunks_store.add.assert_called_once()
        documents = chunks_store.add.call_args.args[0]
        self.assertEqual(1, len(documents))
        self.assertEqual("a->&属于->&b", documents[0].page_content)

    def test_empty_triples_clear_stale_embeddings(self):
        model, _, triples_vector = self._build_model([])
        triples_vector.ntotal.return_value = 2

        model._build_triple_embedding_database()

        triples_vector.clear.assert_called_once()
        triples_vector.save.assert_called_once()
        self.assertTrue(model._triple_database_initialized)

    def test_semantic_query_returns_empty_without_embedding(self):
        model, _, _ = self._build_model([])

        triples, distances = model.query_to_triples_by_semantic("问题")

        self.assertEqual([[], [], []], triples)
        self.assertEqual([], distances)
        model.embed_func.assert_not_called()

    def test_bm25_query_returns_empty_without_search(self):
        model, chunks_store, _ = self._build_model([])

        triples, distances = model.query_to_triples_by_bm25("问题")

        self.assertEqual([[], [], []], triples)
        self.assertEqual([], distances)
        chunks_store.full_text_search.assert_not_called()

    def test_get_chunks_by_ppr_short_circuits_empty_triples(self):
        model, _, _ = self._build_model([])
        model._build_neighbor_subgraph = Mock()

        chunks, file_ids = model.get_chunks_by_ppr(5, ([], [], []), [], 2)

        self.assertEqual([], chunks)
        self.assertEqual([], file_ids)
        model._build_neighbor_subgraph.assert_not_called()


if __name__ == "__main__":
    unittest.main()
