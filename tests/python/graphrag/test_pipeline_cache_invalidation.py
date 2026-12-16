"""Pipeline 缓存与图谱文件指纹校验。"""

import ast
import os
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

APP_DIR = Path(__file__).resolve().parents[3] / "jianghuai_app"
SOURCE = APP_DIR / "pipelines.py"
INGESTION_SOURCE = APP_DIR / "ingestion_service.py"
DELETION_SOURCE = APP_DIR / "routes" / "deletion.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass


class _FakePipeline:
    def __init__(self, graph_save_path: str, graph_type: str = "networkx"):
        self.graph_save_path = graph_save_path
        self.graph_type = graph_type


def _load_cache_module(namespace: dict) -> None:
    """只执行缓存相关节点，避免引入 GraphRAGPipeline 的重依赖。"""
    names = {
        "_CachedPipeline",
        "_signature_from_path",
        "_graph_signature",
        "_cached_pipeline",
        "_pipeline_lock",
        "_graph_name",
        "_graph_save_path",
        "get_pipeline",
        "refresh_pipeline_cache",
        "remove_pipeline_cache",
        "clear_pipeline_cache",
    }
    nodes = [
        node for node in TREE.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)


class PipelineCacheInvalidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.graph_path = os.path.join(self.tmp.name, "dify_graph_test.json")
        with open(self.graph_path, "w", encoding="utf-8") as f:
            f.write("{}")

        self.factory_calls = 0
        self.fail_times = 0
        self.namespace = {
            "os": os,
            "re": __import__("re"),
            "threading": threading,
            "dataclass": dataclass,
            "Dict": Dict,
            "Optional": Optional,
            "Tuple": Tuple,
            "logger": _FakeLogger(),
            "WORK_DIR": self.tmp.name,
            "_pipeline_cache": {},
            "_pipeline_cache_lock": threading.Lock(),
            "_pipeline_cache_generation": 0,
            "_pipeline_locks": {},
            "_pipeline_locks_guard": threading.Lock(),
        }
        _load_cache_module(self.namespace)

        def factory(knowledge_name):
            self.factory_calls += 1
            if self.fail_times > 0:
                self.fail_times -= 1
                raise RuntimeError("init failed")
            return _FakePipeline(self._graph_path(knowledge_name))

        self.namespace["init_global_pipeline"] = factory

    def _graph_path(self, knowledge_name):
        return os.path.join(self.tmp.name, f"dify_graph_{knowledge_name}.json")

    def _get(self, knowledge_name="test"):
        return self.namespace["get_pipeline"](knowledge_name)

    def _cache(self):
        return self.namespace["_pipeline_cache"]

    def test_reuses_pipeline_when_graph_file_unchanged(self):
        first = self._get()
        second = self._get()

        self.assertIs(first, second)
        self.assertEqual(1, self.factory_calls)

    def test_rebuilds_when_graph_file_changes(self):
        first = self._get()

        with open(self.graph_path, "w", encoding="utf-8") as f:
            f.write('{"nodes": [], "links": [], "directed": true}')
        os.utime(self.graph_path, ns=(1, 1))

        second = self._get()

        self.assertIsNot(first, second)
        self.assertEqual(2, self.factory_calls)

    def test_rebuilds_when_graph_file_deleted(self):
        first = self._get()
        os.remove(self.graph_path)

        second = self._get()

        self.assertIsNot(first, second)
        self.assertEqual(2, self.factory_calls)

    def test_failed_rebuild_does_not_leave_cache(self):
        self.fail_times = 1
        with self.assertRaises(RuntimeError):
            self._get()

        self.assertEqual({}, self._cache())

        pipeline = self._get()
        self.assertIsInstance(pipeline, _FakePipeline)
        self.assertEqual(2, self.factory_calls)

    def test_remove_pipeline_cache_forces_rebuild(self):
        first = self._get()
        self.namespace["remove_pipeline_cache"]("test")

        second = self._get()

        self.assertIsNot(first, second)
        self.assertEqual(2, self.factory_calls)

    def test_non_networkx_graph_skips_file_signature(self):
        self.namespace["init_global_pipeline"] = lambda name: _FakePipeline(
            self.graph_path, graph_type="opengauss",
        )

        first = self._get()
        with open(self.graph_path, "a", encoding="utf-8") as f:
            f.write('{"changed": true}')
        second = self._get()

        self.assertIs(first, second)

    def test_concurrent_requests_initialize_once(self):
        entered = threading.Event()
        release = threading.Event()

        def blocking_factory(knowledge_name):
            self.factory_calls += 1
            entered.set()
            release.wait(5)
            return _FakePipeline(self.graph_path)

        self.namespace["init_global_pipeline"] = blocking_factory
        results = []

        def request():
            results.append(self._get())

        first = threading.Thread(target=request)
        first.start()
        self.assertTrue(entered.wait(2), "首次请求应进入 Pipeline 构造")
        rest = [threading.Thread(target=request) for _ in range(4)]
        for thread in rest:
            thread.start()
        time.sleep(0.2)
        release.set()
        for thread in rest + [first]:
            thread.join(5)

        self.assertEqual(1, self.factory_calls)
        self.assertEqual(5, len(results))
        self.assertTrue(all(item is results[0] for item in results))

    def test_clear_during_construction_does_not_restore_old_pipeline(self):
        entered = threading.Event()
        release = threading.Event()
        old_pipeline = _FakePipeline(self.graph_path)
        new_pipeline = _FakePipeline(self.graph_path)
        results = []

        def factory(knowledge_name):
            self.factory_calls += 1
            if self.factory_calls == 1:
                entered.set()
                release.wait(5)
                return old_pipeline
            return new_pipeline

        self.namespace["init_global_pipeline"] = factory
        thread = threading.Thread(target=lambda: results.append(self._get()))
        thread.start()
        self.assertTrue(entered.wait(2))
        self.namespace["clear_pipeline_cache"]()
        release.set()
        thread.join(5)

        self.assertFalse(thread.is_alive())
        self.assertEqual(2, self.factory_calls)
        self.assertEqual([new_pipeline], results)
        self.assertIs(new_pipeline, self._cache()["test"].pipeline)

    def test_rebuild_lock_is_per_knowledge_base(self):
        entered = threading.Event()
        release = threading.Event()

        def blocking_factory(knowledge_name):
            self.factory_calls += 1
            if knowledge_name == "slow":
                entered.set()
                release.wait(5)
            return _FakePipeline(self._graph_path(knowledge_name))

        self.namespace["init_global_pipeline"] = blocking_factory
        for name in ("slow", "fast"):
            with open(self._graph_path(name), "w", encoding="utf-8") as f:
                f.write("{}")

        slow_thread = threading.Thread(target=lambda: self._get("slow"))
        slow_thread.start()
        self.assertTrue(entered.wait(2), "slow 知识库应进入 Pipeline 构造")

        fast_done = threading.Event()
        fast_result = {}

        def request_fast():
            try:
                fast_result["pipeline"] = self._get("fast")
            finally:
                fast_done.set()

        fast_thread = threading.Thread(target=request_fast)
        fast_thread.start()
        # fast 不应等待 slow 的构造锁；若仍使用全局锁会超时失败。
        self.assertTrue(fast_done.wait(2), "不同知识库的重建不应互相阻塞")
        self.assertIsInstance(fast_result["pipeline"], _FakePipeline)

        release.set()
        slow_thread.join(5)
        fast_thread.join(5)

    def test_retries_when_graph_changes_during_construction(self):
        def writing_factory(knowledge_name):
            self.factory_calls += 1
            if self.factory_calls == 1:
                with open(self.graph_path, "w", encoding="utf-8") as f:
                    f.write('{"nodes": [], "links": []}')
            return _FakePipeline(self.graph_path)

        self.namespace["init_global_pipeline"] = writing_factory

        pipeline = self._get()

        self.assertEqual(2, self.factory_calls)
        cached = self._cache()["test"]
        self.assertIs(pipeline, cached.pipeline)
        # 缓存指纹必须取自最终稳定状态，不能是「旧图 + 新指纹」。
        self.assertEqual(
            self.namespace["_graph_signature"](pipeline),
            cached.signature,
        )
        self.assertIs(pipeline, self._get())
        self.assertEqual(2, self.factory_calls)

    def test_skips_caching_when_graph_keeps_changing(self):
        def churning_factory(knowledge_name):
            self.factory_calls += 1
            with open(self.graph_path, "a", encoding="utf-8") as f:
                f.write(" ")
            return _FakePipeline(self.graph_path)

        self.namespace["init_global_pipeline"] = churning_factory

        pipeline = self._get()

        self.assertIsInstance(pipeline, _FakePipeline)
        self.assertEqual(2, self.factory_calls)
        self.assertEqual({}, self._cache())

        self._get()
        # 每次 get 都会重试两次构造，因此持续变化时每轮新增两次调用。
        self.assertEqual(4, self.factory_calls)

    def test_refresh_keeps_writer_instance_and_updates_signature(self):
        first = self._get()
        with open(self.graph_path, "w", encoding="utf-8") as f:
            f.write('{"nodes": [1], "links": []}')

        self.namespace["refresh_pipeline_cache"]("test", first)
        second = self._get()

        self.assertIs(first, second)
        self.assertEqual(1, self.factory_calls)
        self.assertEqual(
            self.namespace["_graph_signature"](first),
            self._cache()["test"].signature,
        )

    def test_refresh_invalidates_when_cache_holds_other_instance(self):
        first = self._get()
        other = _FakePipeline(self.graph_path)

        self.namespace["refresh_pipeline_cache"]("test", other)

        self.assertEqual({}, self._cache())
        second = self._get()
        self.assertIsNot(first, second)
        self.assertEqual(2, self.factory_calls)

    def test_refresh_without_cache_entry_is_noop(self):
        self.namespace["refresh_pipeline_cache"]("test", _FakePipeline(self.graph_path))
        self.assertEqual({}, self._cache())


class PipelineCacheCallSiteTest(unittest.TestCase):
    """入库/删除路径必须使用与语义匹配的缓存操作。"""

    def test_ingestion_refreshes_writer_cache(self):
        source = INGESTION_SOURCE.read_text(encoding="utf-8")
        self.assertIn("refresh_pipeline_cache(knowledge_name, pipeline)", source)
        self.assertNotIn("remove_pipeline_cache", source)

    def test_delete_file_invalidates_after_vector_rebuild(self):
        source = DELETION_SOURCE.read_text(encoding="utf-8")
        delete_file = source.split("async def delete_file", 1)[1]
        self.assertGreater(
            delete_file.index("remove_pipeline_cache"),
            delete_file.index("_init_vector_db"),
        )
        self.assertIn("finally:", delete_file)

    def test_delete_graph_invalidates_in_finally_after_cleanup(self):
        source = DELETION_SOURCE.read_text(encoding="utf-8")
        delete_graph = source.split("async def delete_graph", 1)[1].split(
            "async def delete_file", 1,
        )[0]
        self.assertGreater(
            delete_graph.index("remove_pipeline_cache"),
            delete_graph.index("drop_collection"),
        )
        self.assertIn("finally:", delete_graph)


if __name__ == "__main__":
    unittest.main()
