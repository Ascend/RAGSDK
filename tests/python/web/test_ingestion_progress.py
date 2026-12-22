# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# RAGSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#         http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import ast
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from jianghuai_app.model_clients import MultiTEIEmbedding

ROOT = Path(__file__).resolve().parents[3]


def load_function(source, name, namespace):
    tree = ast.parse((ROOT / source).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), source, "exec"), namespace)
    return namespace[name]


class IngestionProgressTests(TestCase):
    def test_backend_progress_is_monotonic_and_clears_file_stage(self):
        records = {"p": {"total_files": 2, "completed_files": 0, "percent": 0.02}}
        namespace = {"Optional": Optional, "threading": threading, "time": time,
                     "_TASK_PROGRESS": records, "_TASK_PROGRESS_LOCK": threading.RLock()}
        step = load_function("jianghuai_app/ingest.py", "_progress_step", namespace)
        done = load_function("jianghuai_app/ingest.py", "_progress_file_done", namespace)

        step("p", stage="抽取", current_file="a", file_fraction=0.3,
             stage_completed=3, stage_total=10)
        self.assertAlmostEqual(records["p"]["percent"], 0.15)
        step("p", stage="抽取", current_file="a", file_fraction=0.1)
        self.assertAlmostEqual(records["p"]["percent"], 0.15)
        self.assertEqual(records["p"]["stage_completed"], 3)
        done("p", filename="a", success=True, message="done")
        self.assertEqual((records["p"]["completed_files"], records["p"]["percent"]), (1, 0.5))
        self.assertEqual((records["p"]["current_file"], records["p"]["stage_total"]), ("", 0))

        records["zero"] = {"total_files": 0, "completed_files": 0, "percent": 0.02}
        step("zero", stage="准备", current_file="", file_fraction=0.5)
        self.assertEqual(records["zero"]["percent"], 0.02)

    def test_stage_ranges_empty_delta_and_observer_failure(self):
        calls = []
        namespace = {"logger": Mock(), "_progress_step": lambda *args, **kwargs: calls.append(kwargs)}
        make_observer = load_function(
            "jianghuai_app/ingestion_service.py", "_make_stage_observer", namespace,
        )
        make_observer("p", "a")("node_vector", 1, 2)
        make_observer("p", "a", retry=True)("node_vector", 1, 2)
        make_observer("p", "a")("triple_vector", 0, 0)
        fractions = [call["file_fraction"] for call in calls]
        for actual, expected in zip(fractions, [0.675, 0.92, 0.75]):
            self.assertAlmostEqual(actual, expected)

        namespace["_progress_step"] = Mock(side_effect=RuntimeError("progress failed"))
        make_observer = load_function(
            "jianghuai_app/ingestion_service.py", "_make_stage_observer", namespace,
        )
        make_observer("p", "a")("node_vector", 1, 1)

        calls.clear()
        namespace["_progress_step"] = lambda *args, **kwargs: calls.append(kwargs)
        namespace["logger"] = Mock()
        make_observer = load_function(
            "jianghuai_app/ingestion_service.py", "_make_stage_observer", namespace,
        )
        make_observer("p", "a")("unregistered_stage", 1, 1)
        self.assertEqual(calls, [])
        namespace["logger"].warning.assert_called_once_with(
            "收到未知图谱进度阶段：{}，已跳过该进度事件", "unregistered_stage",
        )

    def test_multi_tei_counts_out_of_order_batches_by_length(self):
        class Client:
            def embed_documents(self, texts, batch_size):
                if texts[0] == "0":
                    time.sleep(0.05)
                return [[int(text)] for text in texts]

        with patch("jianghuai_app.model_clients.TEIEmbedding", side_effect=[Client(), Client()]):
            embedding = MultiTEIEmbedding([
                {"url": "http://one", "model_name": "m"},
                {"url": "http://two", "model_name": "m"},
            ], "")
        events = []
        result = embedding.embed_documents(
            [str(i) for i in range(5)], batch_size=2,
            on_batch_complete=lambda *event: events.append(event),
        )
        self.assertEqual(result, [[i] for i in range(5)])
        self.assertEqual(events[0], (2, 2, 5))
        self.assertEqual(sum(event[1] for event in events), 5)

    def test_multi_tei_ignores_callback_failure(self):
        class Client:
            def embed_documents(self, texts, batch_size):
                return [[int(text)] for text in texts]

        with patch("jianghuai_app.model_clients.TEIEmbedding", side_effect=[Client(), Client()]):
            embedding = MultiTEIEmbedding([
                {"url": "http://one", "model_name": "m"},
                {"url": "http://two", "model_name": "m"},
            ], "")
        result = embedding.embed_documents(
            [str(i) for i in range(5)], batch_size=2,
            on_batch_complete=Mock(side_effect=RuntimeError("progress failed")),
        )
        self.assertEqual(result, [[i] for i in range(5)])

    def test_frontend_weights_batches_and_survives_missing_progress(self):
        records = [
            {"kind": "ingest", "progress_id": "confirm_ingest_a", "file_names": ["a", "b"]},
            {"kind": "ingest", "progress_id": "confirm_ingest_b", "file_names": ["c", "d", "e"]},
        ]
        running = {"status": "running", "total_files": 2, "completed_files": 0,
                   "current_file": "a", "percent": 0.25, "message": "working"}
        terminal = {"status": "complete", "total_files": 3, "completed_files": 0}
        namespace = {"Optional": Optional, "st": SimpleNamespace(session_state={
            "_ingest_progress_records": records}),
            "_normalize_pending_file_name": lambda name: name or "",
            "_get_ingest_progress_records": lambda: records,
            "_get_task_progress": lambda progress_id: None}
        summarize = load_function("web.py", "_summarize_ingest_progress_records", namespace)

        summary = summarize({"confirm_ingest_a": running, "confirm_ingest_b": terminal})
        self.assertEqual((summary["total"], summary["completed"]), (5, 3))
        self.assertAlmostEqual(summary["effective_completed"], 3.5)
        records[:] = records[1:]
        summary = summarize({"confirm_ingest_b": None})
        self.assertEqual(summary["effective_completed"], 3)

        records[:] = [{"kind": "ingest", "progress_id": "confirm_ingest_a",
                       "file_names": ["a", "b"], "last_progress": {
                           "status": "running", "total_files": 2, "completed_files": 1,
                           "current_file": "b"}}]
        self.assertEqual(summarize({})["effective_completed"], 1)

    def test_every_terminal_status_overrides_running_snapshot(self):
        for status in ("complete", "warning", "error"):
            record = {"progress_id": "p", "file_names": ["a"], "status": "running"}
            namespace = {"Optional": Optional, "List": list,
                         "_get_ingest_progress_records": lambda: [record]}
            store = load_function("web.py", "_store_ingest_progress_snapshot", namespace)
            snapshot = store("p", {"status": "running", "current_file": "a",
                                   "total_files": 1, "percent": 0.4}, status, [])
            self.assertEqual((snapshot["status"], snapshot["current_file"], snapshot["percent"]),
                             (status, "", 1.0))
            self.assertEqual(record["status"], status)

    def test_final_response_overrides_stale_failure_count_and_details(self):
        record = {"progress_id": "p", "file_names": ["a"], "status": "running"}
        namespace = {"Optional": Optional, "List": list,
                     "_get_ingest_progress_records": lambda: [record]}
        store = load_function("web.py", "_store_ingest_progress_snapshot", namespace)
        stale_progress = {
            "status": "error", "total_files": 1, "completed_files": 1,
            "failed_files": 0, "percent": 0.98,
            "details": [{"file": "a", "success": True, "message": "处理中"}],
        }
        final_details = [{"file": "a", "info": None, "error_info": "ingest failed"}]

        snapshot = store("p", stale_progress, "error", final_details)

        self.assertEqual(snapshot["completed_files"], 1)
        self.assertEqual(snapshot["failed_files"], 1)
        self.assertEqual(snapshot["details"], [
            {"file": "a", "success": False, "message": "ingest failed"},
        ])
        self.assertEqual(record["failed_files"], 1)

    def test_render_uses_effective_fraction_but_integer_file_counts(self):
        record = {"kind": "ingest", "progress_id": "confirm_ingest_a", "file_names": ["a"]}
        st = SimpleNamespace(session_state={}, container=MagicMock(), progress=Mock(), markdown=Mock())
        namespace = {
            "st": st, "_get_active_ingest_jobs": dict, "_get_ingest_progress_records": lambda: [record],
            "_get_task_progress": lambda progress_id: None,
            "_summarize_ingest_progress_records": lambda progress: {
                "total": 4, "completed": 1, "effective_completed": 1.5,
                "failed": 0, "running_batches": 1, "current_messages": [],
            },
        }
        load_function("web.py", "_render_active_ingest_jobs", namespace)()
        self.assertEqual(st.progress.call_args.args[0], 0.375)
        self.assertIn("1/4 已完成", st.progress.call_args.kwargs["text"])
