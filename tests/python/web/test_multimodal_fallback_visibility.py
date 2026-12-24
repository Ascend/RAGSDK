#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

RAGSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

"""多模态解析降级信息应在解析预览和入库结果中显式反馈。"""

import ast
import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from jianghuai_app.ingest import _preview_parse_result

SOURCE = Path(__file__).resolve().parents[3] / "web.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


def _function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class _DummyStreamlit:
    def __init__(self):
        self.warnings = []

    def markdown(self, *args, **kwargs):
        pass

    def caption(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def warning(self, message, *args, **kwargs):
        self.warnings.append(message)

    def write(self, *args, **kwargs):
        pass

    def json(self, *args, **kwargs):
        pass

    def checkbox(self, *args, **kwargs):
        return True

    def expander(self, *args, **kwargs):
        return contextlib.nullcontext()

    def columns(self, *args, **kwargs):
        return contextlib.nullcontext(), contextlib.nullcontext()

    def button(self, *args, **kwargs):
        return False


class MultimodalFallbackVisibilityTest(unittest.TestCase):
    def test_preview_parse_result_exposes_fallback(self):
        preview = _preview_parse_result({
            "filename": "a.pdf",
            "metrics": {"multimodal_fallback": "MinerU 请求超时"},
        })
        self.assertEqual(preview["multimodal_fallback"], "MinerU 请求超时")

    def test_confirm_response_marks_fallback_as_warning(self):
        summarize = _function("_summarize_confirm_response", {"Optional": Optional})
        response = SimpleNamespace(status_code=200, json=lambda: {
            "details": [{
                "file": "a.pdf",
                "error_info": None,
                "metrics": {"parse": {"multimodal_fallback": "MinerU 请求超时"}},
            }],
            "remaining_files": [],
            "task_status": "complete",
        })

        status, message, *_ = summarize(response, None)

        self.assertEqual(status, "warning")
        self.assertIn("0/1", message)
        self.assertIn("多模态解析已降级为普通解析", message)
        self.assertIn("MinerU 请求超时", message)

    def test_preview_renders_fallback_warning(self):
        st = _DummyStreamlit()
        namespace = {
            "st": st,
            "icon": lambda *args, **kwargs: "",
            "THEME": {"primary": ""},
            "_filter_unsubmitted_pending_files": lambda files: files,
        }
        render = _function("_render_parse_preview", namespace)
        render([{
            "filename": "a.pdf",
            "multimodal_fallback": "MinerU 请求超时",
            "chunks": [{"page_content": "text", "metadata": {}}],
        }])

        self.assertTrue(any(
            "多模态解析已降级为普通解析" in warning and "MinerU 请求超时" in warning
            for warning in st.warnings
        ))


if __name__ == "__main__":
    unittest.main()
