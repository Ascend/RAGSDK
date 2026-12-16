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

"""入库结果汇总应把「文本已入库但图谱为空」标记为 warning 并展示原因。"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

SOURCE = Path(__file__).resolve().parents[3] / "web.py"
TREE = ast.parse(SOURCE.read_text())


def function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class ConfirmResponseWarningTest(unittest.TestCase):
    def setUp(self):
        self.summarize = function("_summarize_confirm_response", {"Optional": Optional})

    def _response(self, details):
        return SimpleNamespace(status_code=200, json=lambda: {
            "details": details,
            "remaining_files": [],
            "task_status": "complete",
        })

    def test_graph_warning_marks_partial(self):
        resp = self._response([{
            "file": "a.txt",
            "info": "upload file:a.txt successfully",
            "error_info": None,
            "metrics": {"graph_warning": "知识图谱未抽取到任何关系"},
        }])

        status, message, *_ = self.summarize(resp, None)

        self.assertEqual(status, "warning")
        self.assertIn("图谱构建不完整", message)
        self.assertIn("知识图谱未抽取到任何关系", message)
        self.assertIn("请按告警提示处理", message)

    def test_clean_ingest_stays_complete(self):
        resp = self._response([{
            "file": "a.txt",
            "info": "upload file:a.txt successfully",
            "error_info": None,
            "metrics": {},
        }])

        status, message, *_ = self.summarize(resp, None)

        self.assertEqual(status, "complete")
        self.assertEqual(message, "入库完成：1/1 个文件成功")


if __name__ == "__main__":
    unittest.main()
