"""delete_subgraph must not delete same-safe-name knowledge docs."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph


def _pipeline(temp_dir):
    graph = NetworkxGraph(is_digraph=True)
    graph.add_node("space", file_id="a b.md")
    graph.add_node("underscore", file_id="a_b.md")
    return SimpleNamespace(
        graph=graph,
        work_dir=temp_dir,
        graph_name="test_graph",
        graph_save_path=os.path.join(temp_dir, "graph.json"),
        encrypt_fn=None,
        decrypt_fn=None,
        _setup_graph=lambda: None,
        triples_chunks_store=SimpleNamespace(delete=lambda *a, **k: None),
        _init_vector_db=lambda **kwargs: None,
    )


class _KnowledgeDB:
    def __init__(self):
        self.docs = [
            SimpleNamespace(document_name="a b.md"),
            SimpleNamespace(document_name="a_b.md"),
        ]
        self.deleted = []

    def get_all_documents(self):
        return list(self.docs)

    def delete_file(self, name):
        self.deleted.append(name)
        self.docs = [doc for doc in self.docs if doc.document_name != name]


class DeleteSubgraphKnowledgeDocTests(unittest.IsolatedAsyncioTestCase):
    async def test_original_name_does_not_delete_same_safe_name_doc(self):
        from jianghuai_app.routes.graph_management import (
            DeleteSubgraphParam,
            delete_subgraph,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp)
            knowledge_db = _KnowledgeDB()

            with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=pipeline,
            ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_db",
                return_value=knowledge_db,
            ), patch(
                "jianghuai_app.routes.graph_management._remove_file_from_graph",
                return_value=0,
            ):
                response = await delete_subgraph(
                    DeleteSubgraphParam(
                        knowledge_name="kb",
                        file_names=["a b.md"],
                    )
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(knowledge_db.deleted, ["a b.md"])
        self.assertEqual([doc.document_name for doc in knowledge_db.docs], ["a_b.md"])
