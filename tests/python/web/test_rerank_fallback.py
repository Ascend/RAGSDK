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

"""Reranker 未配置时检索应降级，而不是返回 HTTP 500。"""

import ast
import unittest
from pathlib import Path
from unittest.mock import MagicMock

SOURCE = Path(__file__).resolve().parents[3] / "jianghuai_app" / "multimodal_rag.py"
TREE = ast.parse(SOURCE.read_text())


def rerank_sources(reranker_factory):
    node = next(n for n in TREE.body
                if isinstance(n, ast.FunctionDef) and n.name == "_rerank_sources")
    namespace = {
        "get_reranker": reranker_factory,
        "_rerank_contexts": MagicMock(),
        "logger": MagicMock(),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_rerank_sources"]


class RerankFallbackTest(unittest.TestCase):
    def setUp(self):
        self.items = [
            {"content": "a", "metadata": {"f": 1}},
            {"content": "b", "metadata": {"f": 2}},
            {"content": "a", "metadata": {"f": 3}},
        ]

    def _unconfigured(self):
        def raise_value_error():
            raise ValueError("Reranker 服务未配置")
        return rerank_sources(raise_value_error)

    def test_unconfigured_reranker_keeps_recall_order(self):
        ranked = self._unconfigured()("q", self.items, 5, 0.5, "normal_query")

        self.assertEqual([item["content"] for item in ranked], ["a", "b"])
        self.assertTrue(all(item["score"] == 0.0 for item in ranked))
        self.assertEqual(ranked[0]["metadata"], {"f": 1})

    def test_unconfigured_reranker_respects_top_k(self):
        ranked = self._unconfigured()("q", self.items, 1, 0.5, "graph_query")

        self.assertEqual([item["content"] for item in ranked], ["a"])


if __name__ == "__main__":
    unittest.main()
