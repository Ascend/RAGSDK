"""Regression tests for exact subgraph file matching and deletion."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from jianghuai_app.routes.browsing import FileSubgraphParam, get_file_subgraph
from jianghuai_app.subgraphs import (
    _match_file_in_graph,
    _match_file_in_relations,
    _remove_file_from_graph,
    _remove_file_from_merged_graph,
)
from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph


class _FakePipeline:
    def __init__(self, graph):
        self.graph = graph


class SubgraphFileMatchTests(unittest.TestCase):
    def test_exact_and_safe_names_match(self):
        matched = [
            ("a.md", "a.md"),
            ("a.md", "/data/uploads/a.md"),
            ("/other/a.md", "/data/uploads/a.md"),
            ("a_md", "a.md"),
            ("a_md", "/data/uploads/a.md"),
            ("a_b.md", "a_b_md"),
            ("a_b_md", "a_b.md"),
            ("人形机器人_md", "人形机器人.md"),
        ]
        for file_name, file_id in matched:
            with self.subTest(file_name=file_name, file_id=file_id):
                self.assertTrue(_match_file_in_relations(file_name, file_id))

    def test_substring_names_do_not_match(self):
        unmatched = [
            ("a.md", "data.md"),
            ("a.md", "/data/uploads/data.md"),
            ("a_md", "data.md"),
            ("a_md", "a_md.md"),
            ("1.md", "11.md"),
            ("report.md", "annual_report.md"),
            ("a b.md", "a_b.md"),
            ("a_b.md", "a b.md"),
        ]
        for file_name, file_id in unmatched:
            with self.subTest(file_name=file_name, file_id=file_id):
                self.assertFalse(_match_file_in_relations(file_name, file_id))

    def test_shared_file_id_is_split_and_matched_exactly(self):
        self.assertTrue(_match_file_in_graph("a.md", "a.md,data.md"))
        self.assertFalse(_match_file_in_graph("a.md", "data.md"))

    def test_remove_file_keeps_other_file_nodes(self):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("a_node", file_id="a.md")
        graph.add_node("data_node", file_id="data.md")
        graph.add_node("unrelated", file_id="other.md")

        removed = _remove_file_from_graph(_FakePipeline(graph), "a.md")

        self.assertEqual(removed, 1)
        self.assertFalse(graph.has_node("a_node"))
        self.assertTrue(graph.has_node("data_node"))
        self.assertTrue(graph.has_node("unrelated"))

    def test_remove_merged_file_keeps_shared_node_for_other_file(self):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("shared", file_id="a.md,data.md")
        graph.add_node("d1", file_id="data.md")
        graph.add_node("d2", file_id="data.md")
        graph.add_edge("shared", "d1", relation="r1", file_id="a.md,data.md")
        graph.add_edge("shared", "d2", relation="r2", file_id="data.md")
        graph.add_edge("d1", "d2", relation="r3", file_id="data.md")

        _remove_file_from_merged_graph(_FakePipeline(graph), "a.md")

        self.assertTrue(graph.has_node("shared"))
        self.assertEqual(graph.get_node_attributes("shared", "file_id"), "data.md")
        self.assertTrue(graph.has_node("d1"))
        self.assertTrue(graph.has_node("d2"))
        self.assertEqual(graph.get_edge_attributes("shared", "d1", "file_id"), "data.md")

    def test_remove_merged_file_keeps_isolated_shared_node(self):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("shared", file_id="a.md,data.md")
        graph.add_node("d1", file_id="data.md")
        graph.add_node("d2", file_id="data.md")
        graph.add_edge("shared", "d1", relation="r1", file_id="a.md")
        graph.add_edge("d1", "d2", relation="r2", file_id="data.md")

        _remove_file_from_merged_graph(_FakePipeline(graph), "a.md")

        self.assertTrue(graph.has_node("shared"))
        self.assertEqual(graph.get_node_attributes("shared", "file_id"), "data.md")
        self.assertTrue(graph.has_node("d1"))
        self.assertTrue(graph.has_node("d2"))

    def test_remove_merged_file_removes_stale_isolated_node(self):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("a_node", file_id="a.md")
        graph.add_node("stale", file_id="old.md")

        removed_nodes, removed_edges, changed = _remove_file_from_merged_graph(
            _FakePipeline(graph), "a.md"
        )

        self.assertTrue(changed)
        self.assertFalse(graph.has_node("a_node"))
        self.assertFalse(graph.has_node("stale"))
        self.assertEqual(removed_nodes, 2)
        self.assertEqual(removed_edges, 0)

    def test_remove_merged_file_reports_attribute_only_change(self):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("shared", file_id="a.md,data.md")
        graph.add_node("d1", file_id="data.md")
        graph.add_node("d2", file_id="data.md")
        graph.add_edge("shared", "d1", relation="r1", file_id="a.md,data.md")
        graph.add_edge("d1", "d2", relation="r2", file_id="data.md")

        removed_nodes, removed_edges, changed = _remove_file_from_merged_graph(
            _FakePipeline(graph), "a.md"
        )

        self.assertTrue(changed)
        self.assertEqual(removed_nodes, 0)
        self.assertEqual(removed_edges, 0)
        self.assertEqual(graph.get_node_attributes("shared", "file_id"), "data.md")
        self.assertEqual(
            graph.get_edge_attributes("shared", "d1", "file_id"), "data.md"
        )


class BrowsingSubgraphFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_file_subgraph_uses_exact_match(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("a_node", file_id="a.md")
        graph.add_node("data_node", file_id="data.md")
        pipeline = SimpleNamespace(
            work_dir=temp_dir.name,
            graph_name="test_graph",
            graph=graph,
            _setup_graph=lambda: None,
        )

        with patch("jianghuai_app.routes.browsing.get_pipeline", return_value=pipeline):
            response = await get_file_subgraph(
                FileSubgraphParam(file_name="a.md", knowledge_name="kb")
            )

        self.assertEqual(response.status_code, 200)
        payload = json.loads(response.body)
        self.assertEqual({node["name"] for node in payload["nodes"]}, {"a_node"})


if __name__ == "__main__":
    unittest.main()


class SafeNameAmbiguityTests(unittest.TestCase):
    """safe 名是多对一映射时的行为。

    回归评审意见 207971312：'a b.md' 与 'a_b.md' 的 _safe_filename 都是
    'a_b_md'，而 delete_subgraph 的入参来自 list_subgraphs（safe 名），
    原先会同时命中两个 file_id 的节点，且 knowledge_db 只删第一个文档。
    """

    def _graph_with_colliding_names(self):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("space_node", file_id="a b.md")
        graph.add_node("underscore_node", file_id="a_b.md")
        return graph

    def test_safe_name_index_reports_both_originals(self):
        from jianghuai_app.subgraphs import _original_names_by_safe

        pipeline = SimpleNamespace(graph=self._graph_with_colliding_names())
        index = _original_names_by_safe(pipeline)
        self.assertEqual(sorted(index["a_b_md"]), ["a b.md", "a_b.md"])

    def test_resolve_safe_name_flags_ambiguity(self):
        from jianghuai_app.subgraphs import SafeNameResolution, _resolve_safe_name

        pipeline = SimpleNamespace(graph=self._graph_with_colliding_names())
        resolution = _resolve_safe_name(pipeline, "a_b_md")
        self.assertIsInstance(resolution, SafeNameResolution)
        self.assertTrue(resolution.ambiguous)
        self.assertEqual(sorted(resolution.names), ["a b.md", "a_b.md"])

    def test_resolve_original_name_is_unambiguous(self):
        from jianghuai_app.subgraphs import _resolve_safe_name

        pipeline = SimpleNamespace(graph=self._graph_with_colliding_names())
        resolution = _resolve_safe_name(pipeline, "a b.md")
        self.assertFalse(resolution.ambiguous)
        self.assertEqual(resolution.names, ["a b.md"])

    def test_list_subgraphs_returns_original_name(self):
        from jianghuai_app.subgraphs import _load_subgraphs_from_directory, _original_names_by_safe

        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("n1", file_id="a b.md")
        pipeline = SimpleNamespace(graph=graph)

        with tempfile.TemporaryDirectory() as temp_dir:
            subgraph_dir = os.path.join(temp_dir, "subgraphs", "g")
            os.makedirs(subgraph_dir)
            path = os.path.join(subgraph_dir, "a_b_md_subgraph.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"nodes": [{"id": "n1"}], "links": []}, handle)

            listed = _load_subgraphs_from_directory(
                subgraph_dir, _original_names_by_safe(pipeline)
            )

        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["file_name"], "a b.md")
        self.assertEqual(listed[0]["safe_name"], "a_b_md")
        self.assertFalse(listed[0]["ambiguous"])


class DeleteSubgraphAmbiguityTests(unittest.IsolatedAsyncioTestCase):
    """歧义 safe 名必须被拒绝，不能误删另一个文件。"""

    async def test_delete_subgraph_rejects_ambiguous_safe_name(self):
        from jianghuai_app.routes.graph_management import (
            DeleteSubgraphParam,
            delete_subgraph,
        )

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("space_node", file_id="a b.md")
        graph.add_node("underscore_node", file_id="a_b.md")
        pipeline = SimpleNamespace(
            work_dir=temp_dir.name,
            graph_name="test_graph",
            graph=graph,
            graph_save_path=os.path.join(temp_dir.name, "graph.json"),
            _setup_graph=lambda: None,
        )

        with patch(
            "jianghuai_app.routes.graph_management.get_pipeline", return_value=pipeline
        ), patch(
            "jianghuai_app.routes.graph_management.get_knowledge_db"
        ) as knowledge_db:
            response = await delete_subgraph(
                DeleteSubgraphParam(knowledge_name="kb", file_names=["a_b_md"])
            )

        self.assertEqual(response.status_code, 400)
        payload = json.loads(response.body)
        self.assertEqual(len(payload["ambiguous"]), 1)
        self.assertEqual(
            sorted(payload["ambiguous"][0]["candidates"]), ["a b.md", "a_b.md"]
        )
        # 未删除任何节点，也未触碰 KnowledgeDB
        self.assertEqual(graph.get_nodes().__len__(), 2)
        knowledge_db.assert_not_called()

    async def test_delete_subgraph_accepts_unambiguous_original_name(self):
        from jianghuai_app.routes.graph_management import (
            DeleteSubgraphParam,
            delete_subgraph,
        )

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("space_node", file_id="a b.md")
        graph.add_node("other_node", file_id="a_b.md")
        pipeline = SimpleNamespace(
            work_dir=temp_dir.name,
            graph_name="test_graph",
            graph=graph,
            graph_save_path=os.path.join(temp_dir.name, "graph.json"),
            _setup_graph=lambda: None,
            triples_chunks_store=SimpleNamespace(delete=lambda *a, **k: None),
            _init_vector_db=lambda **kwargs: None,
        )

        with patch(
            "jianghuai_app.routes.graph_management.get_pipeline", return_value=pipeline
        ), patch(
            "jianghuai_app.routes.graph_management.get_knowledge_db"
        ) as knowledge_db:
            response = await delete_subgraph(
                DeleteSubgraphParam(knowledge_name="kb", file_names=["a b.md"])
            )

        self.assertEqual(response.status_code, 200)
        remaining = {node for node, _ in graph.get_nodes()}
        self.assertEqual(remaining, {"other_node"})
        # 只删除原始名对应的那一个文档
        knowledge_db.return_value.delete_file.assert_called_once_with("a b.md")

    async def test_delete_subgraph_falls_back_to_safe_name_for_doc_record(self):
        """主图 file_id 里查不到时，仍要按 safe 名删掉文档记录。

        回归点：合并产生的节点其 file_id 写的是合并图名，不在
        _original_names_by_safe 的索引里，_resolve_safe_name 会解析为空并
        回退成用户传入的名字。若此时只删一次原始名，文档记录就会漏删，
        造成“图上没数据、库里留残档”。
        """
        from jianghuai_app.routes.graph_management import (
            DeleteSubgraphParam,
            delete_subgraph,
        )

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        graph = NetworkxGraph(is_digraph=True)
        # 合并图谱节点的 file_id 是合并图名，不是原始文件名
        graph.add_node("merged_node", file_id="merged_graph")
        pipeline = SimpleNamespace(
            work_dir=temp_dir.name,
            graph_name="test_graph",
            graph=graph,
            graph_save_path=os.path.join(temp_dir.name, "graph.json"),
            _setup_graph=lambda: None,
            triples_chunks_store=SimpleNamespace(delete=lambda *a, **k: None),
            _init_vector_db=lambda **kwargs: None,
        )

        doc = SimpleNamespace(document_name="a.md")
        knowledge_db = SimpleNamespace(
            delete_file=Mock(),
            get_all_documents=Mock(return_value=[doc]),
        )

        with patch(
            "jianghuai_app.routes.graph_management.get_pipeline", return_value=pipeline
        ), patch(
            "jianghuai_app.routes.graph_management.get_knowledge_db",
            return_value=knowledge_db,
        ):
            response = await delete_subgraph(
                DeleteSubgraphParam(knowledge_name="kb", file_names=["a_md"])
            )

        self.assertEqual(response.status_code, 200)
        deleted = [call.args[0] for call in knowledge_db.delete_file.call_args_list]
        self.assertIn("a.md", deleted)
