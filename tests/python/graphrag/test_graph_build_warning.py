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

"""图谱构建结果告警：避免「入库成功但图谱为空」的静默故障。"""

import ast
import unittest
from pathlib import Path
from typing import Optional

SOURCE = Path(__file__).resolve().parents[3] / "jianghuai_app" / "ingestion_service.py"
TREE = ast.parse(SOURCE.read_text())


def function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class GraphBuildWarningTest(unittest.TestCase):
    def setUp(self):
        self.warning_for = function("_graph_build_warning", {"Optional": Optional})

    def test_all_chunks_failed_reports_truncation(self):
        metrics = {
            "input_chunk_count": 31,
            "relation_extraction": {"primary_llm_truncated_responses": 98},
            "final_graph_edge_count": 0,
        }

        warning = self.warning_for(metrics, 31)

        self.assertIn("全部失败", warning)
        self.assertIn("98", warning)
        self.assertIn("max_tokens", warning)

    def test_zero_edges_reports_empty_graph(self):
        warning = self.warning_for(
            {"input_chunk_count": 31, "final_graph_edge_count": 0}, 0,
        )

        self.assertIn("0 条边", warning)
        self.assertIn("max_tokens", warning)

    def test_partial_failure_reports_counts(self):
        metrics = {
            "input_chunk_count": 31,
            "relation_extraction": {"primary_llm_truncated_responses": 98},
            "final_graph_edge_count": 2500,
        }

        warning = self.warning_for(metrics, 12)

        self.assertIn("部分失败", warning)
        self.assertIn("12/31", warning)
        self.assertIn("成功 19", warning)
        self.assertIn("98", warning)
        self.assertIn("max_tokens", warning)

    def test_partial_failure_sums_retry_truncation(self):
        metrics = {
            "input_chunk_count": 31,
            "relation_extraction": {"primary_llm_truncated_responses": 5},
            "final_graph_edge_count": 2500,
        }
        retry_metrics = {
            "relation_extraction": {"primary_llm_truncated_responses": 7},
        }

        warning = self.warning_for(metrics, 2, retry_metrics)

        self.assertIn("2/31", warning)
        self.assertIn("成功 29", warning)
        self.assertIn("12 次", warning)

    def test_zero_edges_takes_precedence_over_partial_failure(self):
        warning = self.warning_for(
            {"input_chunk_count": 31, "final_graph_edge_count": 0}, 12,
        )

        self.assertIn("0 条边", warning)
        self.assertNotIn("部分失败", warning)

    def test_retry_edges_take_precedence_over_first_round(self):
        # 首轮 0 边、重试后图谱已有边：不应误报「未抽取到任何关系」。
        warning = self.warning_for(
            {"input_chunk_count": 31, "final_graph_edge_count": 0},
            0,
            {"final_graph_edge_count": 4087},
        )

        self.assertIsNone(warning)

    def test_retry_zero_edges_still_reports_empty_graph(self):
        warning = self.warning_for(
            {"input_chunk_count": 31, "final_graph_edge_count": 2500},
            3,
            {"final_graph_edge_count": 0},
        )

        self.assertIn("0 条边", warning)
        self.assertNotIn("部分失败", warning)

    def test_retry_without_edge_count_falls_back_to_first_round(self):
        warning = self.warning_for(
            {"input_chunk_count": 31, "final_graph_edge_count": 0},
            0,
            {"relation_extraction": {"primary_llm_truncated_responses": 1}},
        )

        self.assertIn("0 条边", warning)

    def test_edges_present_returns_no_warning(self):
        self.assertIsNone(self.warning_for(
            {"input_chunk_count": 31, "final_graph_edge_count": 12}, 0,
        ))
        self.assertIsNone(self.warning_for({}, 0))


if __name__ == "__main__":
    unittest.main()
