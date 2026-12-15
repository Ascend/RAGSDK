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

import ast
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / "web.py"
TREE = ast.parse(SOURCE.read_text())


def function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class WebServiceUrlNormalizeTests(unittest.TestCase):
    def setUp(self):
        self.normalize = function("_normalize_service_url", {})

    def test_url_with_path_is_preserved(self):
        urls = (
            "https://llm.example.com/compatible-mode/v1",
            "https://host/v1/embeddings",
            "https://host/v1",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(self.normalize(url, "/v1/embeddings"), url)

    def test_host_port_gets_default_path(self):
        self.assertEqual(
            self.normalize("10.0.0.10:2025", "/v1/embeddings"),
            "http://10.0.0.10:2025/v1/embeddings",
        )


if __name__ == "__main__":
    unittest.main()
