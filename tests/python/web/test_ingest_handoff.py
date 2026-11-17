"""Exercise the remote web.py handoff without starting Streamlit or a backend."""
import ast
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import List, Optional
import unittest

SOURCE = Path(__file__).resolve().parents[3] / 'web.py'
TREE = ast.parse(SOURCE.read_text())


def function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace[name]


class HandoffTests(unittest.TestCase):
    def test_ingest_ticks_do_not_rerun_the_app_until_the_job_finishes(self):
        jobs = {"batch": object()}
        messages = []
        class Rerun(Exception):
            pass

        def rerun():
            raise Rerun()

        namespace = dict(Optional=Optional,
                         st=SimpleNamespace(session_state={}, rerun=rerun),
                         _get_active_ingest_jobs=lambda: jobs,
                         _render_active_ingest_jobs=lambda: None,
                         _render_ingest_result_message=lambda: messages.append("render"))
        interval = function('_upload_poll_interval', namespace)
        render = function('_render_upload_task', namespace)
        for _ in range(3):
            render(interval())
        self.assertEqual(len(messages), 3)
        namespace['_render_active_ingest_jobs'] = jobs.clear
        with self.assertRaises(Rerun):
            render(4)
        self.assertIsNone(interval())
        self.assertEqual(len(messages), 3)
        render(interval())
        self.assertEqual(len(messages), 4)

    def test_click_confirms_only_visible_checked_files_once(self):
        submitted, batches = set(), []
        state = {"_pending_task_id": "task", "keep": False, "send": True,
                 "new": True, "_pending_task_files": [
                     {"filename": name} for name in ("a.txt", "b.md", "late.png")]}
        namespace = dict(st=SimpleNamespace(session_state=state),
                         _get_submitted_ingest_file_names=lambda: submitted,
                         _normalize_pending_file_name=str,
                         _mark_pending_files_submitted=submitted.update,
                         _filter_unsubmitted_pending_files=lambda items: [
                             item for item in items if item["filename"] not in submitted],
                         _start_confirm_ingest_job=lambda task, names: batches.append(names))
        confirm = function('_do_confirm_ingest', namespace)
        visible_at_click = {"send": "a.txt", "keep": "b.md"}
        confirm("task", visible_at_click)
        confirm("task", visible_at_click)
        self.assertEqual(batches, [["a.txt"]])
        self.assertEqual(state["_pending_task_files"], [
            {"filename": "b.md"}, {"filename": "late.png"}])

    def start_job(self, post):
        jobs = {}
        def api_base():
            if threading.current_thread() is not threading.main_thread():
                raise RuntimeError('worker cannot read page session')
            return 'http://172.24.160.6:8820'
        namespace = dict(Optional=Optional, List=List, threading=threading, time=time,
                         api_base=api_base, UPLOAD_TIMEOUT=3600,
                         _new_progress_id=lambda _: 'confirm_ingest_test',
                         _post_with_retry=post,
                         _register_ingest_progress=lambda *args: None,
                         _get_active_ingest_jobs=lambda: jobs)
        function('_start_confirm_ingest_job', namespace)('task-test', ['video.mp4'])
        job = jobs['confirm_ingest_test']
        job['thread'].join(2)
        self.assertFalse(job['thread'].is_alive())
        return job

    def test_submission_uses_selected_backend_without_worker_session_access(self):
        calls = []
        response = object()
        def post(url, **kwargs):
            calls.append((url, kwargs))
            return response, None
        job = self.start_job(post)
        self.assertEqual(calls[0][0], 'http://172.24.160.6:8820/confirm_ingest')
        self.assertEqual(calls[0][1]['json'], {'task_id': 'task-test', 'file_names': ['video.mp4']})
        self.assertIs(job['result']['resp'], response)

    def test_worker_exception_is_reported(self):
        def post(*args, **kwargs):
            raise RuntimeError('submit failed')
        job = self.start_job(post)
        self.assertIn('submit failed', job['result']['error'])

    def test_confirm_preserves_visual_index_failure(self):
        summarize = function('_summarize_confirm_response', {'Optional': Optional})
        details = [{'file': 'manual.pdf', 'error_info': None}]
        response = SimpleNamespace(status_code=200, json=lambda: {'details': details})
        self.assertEqual(summarize(response, None)[0], 'complete')
        details.append({'file': 'wheel.png', 'metrics': {'visual_index_error': 'timeout'}})
        status, message, *_ = summarize(response, None)
        self.assertEqual(status, 'warning')
        for fragment in ('1/2', 'wheel.png', 'timeout'):
            self.assertIn(fragment, message)
        details.append({'file': 'broken.pdf', 'error_info': 'invalid file'})
        self.assertEqual(summarize(response, None)[0], 'error')

    def test_empty_preview_does_not_drop_inflight_job(self):
        class Rerun(Exception):
            pass
        def rerun():
            raise Rerun()
        jobs = {'confirm_ingest_test': {'status': 'running'}}
        state = {'_pending_task_id': 'task-test', '_pending_task_files': [],
                 '_active_ingest_jobs': jobs,
                 '_ingest_progress_records': [{'progress_id': 'confirm_ingest_test'}]}
        namespace = {'st': SimpleNamespace(session_state=state, rerun=rerun),
                     '_clear_pending_task_from_url': lambda: None}
        function('_clear_ingest_tracking_state', namespace)
        function('_clear_pending_task_state', namespace)
        function('_finish_ingest_cleanup', namespace)
        blocks = [n for n in ast.walk(TREE) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == 'not _files_info']
        self.assertEqual(len(blocks), 1)
        code = compile(ast.Module(body=blocks[0].body, type_ignores=[]), str(SOURCE), 'exec')
        with self.assertRaises(Rerun):
            exec(code, namespace)
        self.assertIs(state['_active_ingest_jobs'], jobs)
        self.assertTrue(state['_ingest_progress_records'])
        self.assertNotIn('_pending_task_id', state)


if __name__ == '__main__':
    unittest.main()

