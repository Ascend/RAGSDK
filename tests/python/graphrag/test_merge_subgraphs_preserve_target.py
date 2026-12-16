"""Regression tests for merging subgraphs into an existing target graph."""

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from jianghuai_app.routes.graph_management import (
    MergeSubgraphsParam,
    _copy_graph_for_merge,
    merge_subgraphs,
)
from mx_rag.graphrag.graph_merger import GraphMerger
from mx_rag.graphrag.graphs.networkx_graph import NetworkxGraph


class _FakeTripleChunkStore:
    def delete(self, _document_id):
        return None


class _FakePipeline:
    def __init__(self, work_dir, graph_name):
        self.work_dir = work_dir
        self.graph_name = graph_name
        self.graph_save_path = os.path.join(work_dir, f"{graph_name}.json")
        self.encrypt_fn = lambda text: text
        self.decrypt_fn = None
        self.graph = NetworkxGraph(is_digraph=True)
        self.triples_chunks_store = _FakeTripleChunkStore()
        self.setup_count = 0
        self.index_count = 0

    def _setup_graph(self):
        self.setup_count += 1
        if os.path.exists(self.graph_save_path):
            self.graph = NetworkxGraph(
                path=self.graph_save_path, decrypt_fn=self.decrypt_fn
            )

    def _init_vector_db(self, batch_size):
        self.index_count += 1


class _FakeKnowledgeStore:
    def check_document_exist(self, *_args):
        return True

    def add_doc_info(self, *_args):
        return None


class MergeSubgraphsRegressionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.work_dir = self.temp_dir.name
        self.pipeline = _FakePipeline(self.work_dir, "test_graph")
        self.subgraph_dir = os.path.join(self.work_dir, "subgraphs", self.pipeline.graph_name)
        os.makedirs(self.subgraph_dir, exist_ok=True)

    def _write_subgraph(self, name, node_id):
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node(node_id)
        graph.save(os.path.join(self.subgraph_dir, f"{name}_subgraph.json"))

    def _param(self, file_names):
        return MergeSubgraphsParam(
            source_knowledge_name="source",
            file_names=file_names,
            target_knowledge_name="target",
            alignment_strategy="exact",
            merged_graph_name="merged_graph",
        )

    def test_graph_merger_save_graph_requires_encrypt_fn(self):
        """漏传 encrypt_fn 必须立即 TypeError，而不是静默写明文。

        回归评审意见 207970936：把 encrypt_fn 改成默认 None 会让未来任何
        漏传的调用静默写明文，而“漏传”正是本 PR 修复的根因。
        """
        graph = NetworkxGraph(is_digraph=True)
        graph.add_node("node_a")
        output_path = os.path.join(self.work_dir, "required_encrypt_fn.json")

        with self.assertRaises(TypeError):
            GraphMerger(graph).save_graph(output_path)

        self.assertFalse(os.path.exists(output_path))

    async def test_graph_merger_branch_passes_encrypt_fn(self):
        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)

        calls = []

        class _FakeGraphMerger:
            def __init__(self, graph):
                self.graph = graph

            def merge(self, _relations, language=None):
                return None

            def save_graph(self, output_path, encrypt_fn, raise_on_error=False):
                calls.append((output_path, encrypt_fn))
                self.graph.save(output_path, encrypt_fn, raise_on_error=raise_on_error)

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch(
                "mx_rag.graphrag.graph_merger.GraphMerger",
                _FakeGraphMerger,
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 200)
        # encrypt_fn 仍被透传；写入改走同目录临时文件，成功后才原子替换
        self.assertEqual(len(calls), 1)
        saved_path, saved_encrypt_fn = calls[0]
        self.assertEqual(saved_encrypt_fn, self.pipeline.encrypt_fn)
        self.assertEqual(
            os.path.dirname(os.path.abspath(saved_path)),
            os.path.dirname(os.path.abspath(self.pipeline.graph_save_path)),
        )
        self.assertTrue(os.path.basename(saved_path).endswith(".tmp"))
        # 原子替换后正式文件可正常读回
        with open(self.pipeline.graph_save_path, "r", encoding="utf-8") as file:
            self.assertIn("nodes", json.load(file))

    async def test_fallback_preserves_existing_target_nodes(self):
        self.pipeline.graph.add_node("keep_me")
        self._write_subgraph("a_md", "a_node")
        self._write_subgraph("b_md", "b_node")

        with patch("jianghuai_app.routes.graph_management.get_pipeline", return_value=self.pipeline), \
                patch("jianghuai_app.routes.graph_management.get_knowledge_store", return_value=_FakeKnowledgeStore()):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.pipeline.graph.has_node("keep_me"))
        self.assertTrue(self.pipeline.graph.has_node("a_node"))
        self.assertTrue(self.pipeline.graph.has_node("b_node"))

        with open(self.pipeline.graph_save_path, "r", encoding="utf-8") as file:
            saved_nodes = {node["id"] for node in json.load(file)["nodes"]}
        self.assertEqual(saved_nodes, {"keep_me", "a_node", "b_node"})
        self.assertEqual(self.pipeline.setup_count, 1)
        self.assertEqual(self.pipeline.index_count, 1)

    async def test_main_path_failure_returns_500_and_keeps_target_file(self):
        self.pipeline.graph.add_node("keep_me")
        self.pipeline.graph.save(self.pipeline.graph_save_path)
        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)

        class _FailingGraphMerger:
            def __init__(self, graph):
                self.graph = graph

            def merge(self, _relations, language=None):
                return None

            def save_graph(self, _output_path, _encrypt_fn, raise_on_error=False):
                raise RuntimeError("save boom")

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch(
                "mx_rag.graphrag.graph_merger.GraphMerger",
                _FailingGraphMerger,
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 500)
        self.assertIn("GraphMerger 合并失败", json.loads(response.body)["error"])
        with open(self.pipeline.graph_save_path, "r", encoding="utf-8") as file:
            saved_nodes = {node["id"] for node in json.load(file)["nodes"]}
        self.assertEqual(saved_nodes, {"keep_me"})
        # 合并发生在 deepcopy 副本上，内存图从未被修改，因此不需要任何回滚
        # 重载（旧实现靠 _setup_graph 从可能已写坏的路径重载，反而会把坏文件读回）。
        self.assertEqual(self.pipeline.setup_count, 0)

    async def test_fallback_non_networkx_target_returns_400(self):
        self._write_subgraph("a_md", "a_node")
        self._write_subgraph("b_md", "b_node")
        target_pipeline = SimpleNamespace(
            graph=object(),
            work_dir=self.work_dir,
            graph_name="target_graph",
            encrypt_fn=None,
            decrypt_fn=None,
        )

        def _get_pipeline(name):
            return self.pipeline if name == "source" else target_pipeline

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                side_effect=_get_pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 400)
        self.assertIn("NetworkX", json.loads(response.body)["error"])

    async def test_main_path_non_networkx_target_returns_400(self):
        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)
        target_pipeline = SimpleNamespace(
            graph=object(),
            work_dir=self.work_dir,
            graph_name="target_graph",
            encrypt_fn=None,
            decrypt_fn=None,
        )

        def _get_pipeline(name):
            return self.pipeline if name == "source" else target_pipeline

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                side_effect=_get_pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 400)
        self.assertIn("NetworkX", json.loads(response.body)["error"])

    async def test_fallback_save_failure_does_not_mutate_live_graph(self):
        self.pipeline.graph.add_node("keep_me")
        self._write_subgraph("a_md", "a_node")
        self._write_subgraph("b_md", "b_node")
        original_save = NetworkxGraph.save

        def _failing_save(graph_self, output_path, encrypt_fn=None):
            if os.path.abspath(output_path) == os.path.abspath(self.pipeline.graph_save_path):
                raise RuntimeError("save failed")
            return original_save(graph_self, output_path, encrypt_fn)

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch.object(NetworkxGraph, "save", new=_failing_save):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 500)
        self.assertTrue(self.pipeline.graph.has_node("keep_me"))
        self.assertFalse(self.pipeline.graph.has_node("a_node"))
        self.assertFalse(self.pipeline.graph.has_node("b_node"))


    async def test_main_path_save_uses_temp_file_and_keeps_target_on_failure(self):
        """主流程写盘必须走临时文件 + 原子替换。

        回归评审意见 207970926：主流程原先在 target_pipeline.graph 上原地
        merge 后直接 save_graph 到正式路径，保存中途失败会把已有图谱变成
        半截/空文件，而 _setup_graph 从同一路径重载等于把坏文件读回来。
        """
        self.pipeline.graph.add_node("keep_me")
        self.pipeline.graph.save(self.pipeline.graph_save_path)
        with open(self.pipeline.graph_save_path, "rb") as handle:
            original_bytes = handle.read()

        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)

        saved_paths = []

        class _PartiallyFailingGraphMerger:
            def __init__(self, graph):
                self.graph = graph

            def merge(self, _relations, language=None):
                # 在副本上合并（调用方传入的就是 deepcopy），不影响正式图
                self.graph.add_node("a_node")

            def save_graph(self, output_path, encrypt_fn, raise_on_error=False):
                saved_paths.append(output_path)
                # 先写入内容，再抛错，模拟“写到一半失败”
                NetworkxGraph.save(self.graph, output_path, encrypt_fn)
                raise RuntimeError("write interrupted")

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch(
                "mx_rag.graphrag.graph_merger.GraphMerger",
                _PartiallyFailingGraphMerger,
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 500)
        # 写入走的是同目录临时文件，不是正式路径
        self.assertTrue(saved_paths)
        for path in saved_paths:
            self.assertNotEqual(
                os.path.abspath(path), os.path.abspath(self.pipeline.graph_save_path)
            )
            self.assertEqual(
                os.path.dirname(os.path.abspath(path)),
                os.path.dirname(os.path.abspath(self.pipeline.graph_save_path)),
            )
            self.assertTrue(os.path.basename(path).startswith("."))
            self.assertTrue(path.endswith(".tmp"))
        # 正式文件仍是改动前的完整内容
        with open(self.pipeline.graph_save_path, "rb") as handle:
            self.assertEqual(handle.read(), original_bytes)
        # 临时文件已被清理
        leftovers = [name for name in os.listdir(self.work_dir) if name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        # 内存图未被污染（合并发生在副本上）
        self.assertTrue(self.pipeline.graph.has_node("keep_me"))
        self.assertFalse(self.pipeline.graph.has_node("a_node"))
        # 内存图未被污染
        self.assertTrue(self.pipeline.graph.has_node("keep_me"))

    async def test_main_path_rejects_partial_write_that_leaves_nonempty_file(self):
        """写进去一半（文件非空但不是合法 JSON）必须被拒绝。

        这是数据丢失的真正危险路径：write_to_json 默认吞掉异常，部分写入
        会留下非空但截断的文件。如果原子保存只校验“文件非空”，这半截文件
        就会被 os.replace 提升为正式图谱，与修复前的数据丢失完全等价。
        """
        self.pipeline.graph.add_node("keep_me")
        self.pipeline.graph.save(self.pipeline.graph_save_path)
        with open(self.pipeline.graph_save_path, "rb") as handle:
            original_bytes = handle.read()

        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)

        saved_paths = []

        class _TruncatingGraphMerger:
            def __init__(self, graph):
                self.graph = graph

            def merge(self, _relations, language=None):
                self.graph.add_node("a_node")

            def save_graph(self, output_path, encrypt_fn, raise_on_error=False):
                saved_paths.append(output_path)
                # 故意只写半截 JSON：不开 raise_on_error，模拟异常被吞掉后的残留
                with open(output_path, "w", encoding="utf-8") as handle:
                    handle.write('{"nodes": [{"id": "a_node"')

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch(
                "mx_rag.graphrag.graph_merger.GraphMerger",
                _TruncatingGraphMerger,
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 500)
        # 半截文件绝不能被提升为正式图谱
        with open(self.pipeline.graph_save_path, "rb") as handle:
            self.assertEqual(handle.read(), original_bytes)
        leftovers = [name for name in os.listdir(self.work_dir) if name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    async def test_main_path_succeeds_when_pipeline_encrypts_graph(self):
        """配置了加密时，原子保存的校验步骤必须能解密，不能误判失败。

        回归点：_save_graph_atomically 写完临时文件后会重新解析校验。
        如果只传路径不传 decrypt_fn，加密后的内容（非 JSON）会解析失败，
        于是每次合并都返回 500 —— 加密配置下合并功能完全不可用。
        """
        self.pipeline.graph.add_node("keep_me")
        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)

        def _encrypt(text):
            # 简单可逆变换，足以让裸 json.loads 失败
            return "ENC:" + text

        def _decrypt(text):
            assert text.startswith("ENC:")
            return text[len("ENC:"):]

        self.pipeline.encrypt_fn = _encrypt
        self.pipeline.decrypt_fn = _decrypt

        class _EncryptingGraphMerger:
            def __init__(self, graph):
                self.graph = graph

            def merge(self, _relations, language=None):
                self.graph.add_node("a_node")

            def save_graph(self, output_path, encrypt_fn, raise_on_error=False):
                self.graph.save(output_path, encrypt_fn, raise_on_error=raise_on_error)

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch(
                "mx_rag.graphrag.graph_merger.GraphMerger",
                _EncryptingGraphMerger,
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 200)
        # 正式文件应是加密内容，且能被 decrypt_fn 还原成合法图谱 JSON
        with open(self.pipeline.graph_save_path, "r", encoding="utf-8") as handle:
            raw = handle.read()
        self.assertTrue(raw.startswith("ENC:"))
        saved = json.loads(_decrypt(raw))
        node_ids = {node["id"] for node in saved["nodes"]}
        self.assertIn("a_node", node_ids)

    def test_merge_copy_is_shallow_and_copy_on_write(self):
        graph = NetworkxGraph(is_digraph=True)
        payload = ["shared"]
        graph.add_node("node", file_id="a.md", payload=payload)

        copied = _copy_graph_for_merge(graph)

        self.assertIsNot(copied, graph)
        self.assertIs(copied.graph.nodes["node"]["payload"], payload)
        copied.update_node_attribute("node", "file_id", "b.md")
        self.assertEqual(graph.graph.nodes["node"]["file_id"], "a.md")

    async def test_main_path_reload_failure_returns_500_without_stale_snapshot(self):
        self.pipeline.graph.add_node("keep_me")
        relations_path = os.path.join(
            self.work_dir, f"{self.pipeline.graph_name}_relations.json"
        )
        with open(relations_path, "w", encoding="utf-8") as file:
            json.dump([
                {"file_id": "a.md", "head": "h1", "relation": "r", "tail": "t1"},
                {"file_id": "b.md", "head": "h2", "relation": "r", "tail": "t2"},
            ], file)

        class _SavingGraphMerger:
            def __init__(self, graph):
                self.graph = graph

            def merge(self, _relations, language=None):
                self.graph.add_node("a_node")

            def save_graph(self, output_path, encrypt_fn, raise_on_error=False):
                self.graph.save(output_path, encrypt_fn, raise_on_error=raise_on_error)

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch(
                "mx_rag.graphrag.graph_merger.GraphMerger",
                _SavingGraphMerger,
        ), patch.object(
                self.pipeline, "_setup_graph",
                side_effect=RuntimeError("reload failed"),
        ):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 500)
        self.assertIn("重载失败", json.loads(response.body)["error"])
        snapshot_path = os.path.join(
            self.subgraph_dir, "merged_graph_subgraph.json"
        )
        self.assertFalse(os.path.exists(snapshot_path))
        with open(self.pipeline.graph_save_path, "r", encoding="utf-8") as file:
            saved_nodes = {node["id"] for node in json.load(file)["nodes"]}
        self.assertEqual(saved_nodes, {"keep_me", "a_node"})

    async def test_fallback_target_save_is_atomic(self):
        self.pipeline.graph.add_node("keep_me")
        self.pipeline.graph.save(self.pipeline.graph_save_path)
        with open(self.pipeline.graph_save_path, "rb") as handle:
            original_bytes = handle.read()
        self._write_subgraph("a_md", "a_node")
        self._write_subgraph("b_md", "b_node")
        original_save = NetworkxGraph.save

        def _partial_save(graph_self, output_path, encrypt_fn=None, raise_on_error=False):
            if output_path.endswith(".tmp"):
                with open(output_path, "w", encoding="utf-8") as handle:
                    handle.write("{")
                return
            return original_save(
                graph_self, output_path, encrypt_fn, raise_on_error=raise_on_error
            )

        with patch(
                "jianghuai_app.routes.graph_management.get_pipeline",
                return_value=self.pipeline,
        ), patch(
                "jianghuai_app.routes.graph_management.get_knowledge_store",
                return_value=_FakeKnowledgeStore(),
        ), patch.object(NetworkxGraph, "save", new=_partial_save):
            response = await merge_subgraphs(self._param(["a_md", "b_md"]))

        self.assertEqual(response.status_code, 500)
        with open(self.pipeline.graph_save_path, "rb") as handle:
            self.assertEqual(handle.read(), original_bytes)
        leftovers = [name for name in os.listdir(self.work_dir) if name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
