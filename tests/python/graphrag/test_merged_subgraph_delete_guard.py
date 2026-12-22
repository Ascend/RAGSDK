"""delete_merged_subgraph 的歧义与空操作回归。

背景：该接口内部用 _remove_file_from_merged_graph → _match_file_in_relations。
safe 名是多对一映射（'a b.md' 与 'a_b.md' 都归一为 'a_b_md'），
用 safe 名摘除会同时命中两个原始文件，一次操作清掉两份数据。
"""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph


def _build_pipeline(temp_dir):
    graph = NetworkxGraph(is_digraph=True)
    graph.add_node("shared", file_id="a b.md,a_b.md")
    graph.add_node("only_space", file_id="a b.md")
    graph.add_node("only_underscore", file_id="a_b.md")
    graph.add_node("other", file_id="z.md")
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


class DeleteMergedSubgraphGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_ambiguous_safe_name(self):
        """safe 名同时对应两个原始文件时必须拒绝，且不动图谱。"""
        from jianghuai_app.routes.graph_management import (
            DeleteMergedSubgraphParam,
            delete_merged_subgraph,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _build_pipeline(tmp)
            before = sorted(n for n, _ in pipeline.graph.get_nodes())

            with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=pipeline,
            ):
                response = await delete_merged_subgraph(
                    DeleteMergedSubgraphParam(
                        knowledge_name="kb", file_name="a_b_md"
                    )
                )

            self.assertEqual(response.status_code, 400)
            payload = json.loads(response.body)
            self.assertEqual(len(payload["ambiguous"]), 1)
            self.assertEqual(
                sorted(payload["ambiguous"][0]["candidates"]),
                ["a b.md", "a_b.md"],
            )
            after = sorted(n for n, _ in pipeline.graph.get_nodes())
            self.assertEqual(before, after, "拒绝时不得修改图谱")
            self.assertFalse(
                os.path.exists(pipeline.graph_save_path),
                "拒绝时不得落盘",
            )

    async def test_original_name_removes_only_that_file(self):
        """传原始名时只影响该文件，另一个文件的专属节点保留。"""
        from jianghuai_app.routes.graph_management import (
            DeleteMergedSubgraphParam,
            delete_merged_subgraph,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _build_pipeline(tmp)

            with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=pipeline,
            ):
                response = await delete_merged_subgraph(
                    DeleteMergedSubgraphParam(
                        knowledge_name="kb", file_name="a b.md"
                    )
                )

            self.assertEqual(response.status_code, 200)
            remaining = sorted(n for n, _ in pipeline.graph.get_nodes())
            self.assertIn("only_underscore", remaining)
            self.assertNotIn("only_space", remaining)
            # shared 仍被 a_b.md 引用，必须保留
            self.assertIn("shared", remaining)

    async def test_historical_merged_graph_name_with_space_is_accepted(self):
        """历史图谱名带空格时也要允许删除并刷新快照。"""
        from jianghuai_app.routes.graph_management import (
            DeleteMergedSubgraphParam,
            delete_merged_subgraph,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _build_pipeline(tmp)
            with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=pipeline,
            ):
                response = await delete_merged_subgraph(
                    DeleteMergedSubgraphParam(
                        knowledge_name="kb",
                        file_name="a b.md",
                        merged_graph_name="历史 图谱",
                    )
                )

            self.assertEqual(response.status_code, 200)
            self.assertTrue(os.path.isdir(
                os.path.join(tmp, "subgraphs", pipeline.graph_name)
            ))

    async def test_nothing_matched_returns_404_instead_of_fake_success(self):
        """名字匹配不到任何节点/边时不能返回 200。"""
        from jianghuai_app.routes.graph_management import (
            DeleteMergedSubgraphParam,
            delete_merged_subgraph,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _build_pipeline(tmp)

            with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=pipeline,
            ):
                response = await delete_merged_subgraph(
                    DeleteMergedSubgraphParam(
                        knowledge_name="kb", file_name="typo_name.md"
                    )
                )

            self.assertEqual(response.status_code, 404)
            payload = json.loads(response.body)
            self.assertIn("未找到", payload["error"])
            self.assertEqual(payload["removed_nodes"], 0)
            self.assertEqual(
                response.status_code < 300, False,
                "不得返回成功状态码",
            )
            self.assertFalse(os.path.exists(pipeline.graph_save_path))

    async def test_shared_reference_change_saves_and_returns_200(self):
        """只摘除共享引用（节点/边数量不变）也必须落盘并返回 200。"""
        from jianghuai_app.routes.graph_management import (
            DeleteMergedSubgraphParam,
            delete_merged_subgraph,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _build_pipeline(tmp)
            graph = NetworkxGraph(is_digraph=True)
            graph.add_node("shared", file_id="a.md,data.md")
            graph.add_node("d1", file_id="data.md")
            graph.add_node("d2", file_id="data.md")
            graph.add_edge("shared", "d1", relation="r1", file_id="a.md,data.md")
            graph.add_edge("d1", "d2", relation="r2", file_id="data.md")
            pipeline.graph = graph

            with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=pipeline,
            ):
                response = await delete_merged_subgraph(
                    DeleteMergedSubgraphParam(
                        knowledge_name="kb", file_name="a.md"
                    )
                )

            self.assertEqual(response.status_code, 200)
            payload = json.loads(response.body)
            self.assertTrue(payload["changed"])
            self.assertEqual(payload["removed_nodes"], 0)
            self.assertEqual(payload["removed_edges"], 0)
            self.assertTrue(os.path.exists(pipeline.graph_save_path))
            self.assertEqual(
                pipeline.graph.get_node_attributes("shared", "file_id"),
                "data.md",
            )
            self.assertEqual(
                pipeline.graph.get_edge_attributes("shared", "d1", "file_id"),
                "data.md",
            )


if __name__ == "__main__":
    unittest.main()
