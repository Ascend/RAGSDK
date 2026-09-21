#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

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


__all__ = ["GraphRAGPipeline", "GraphEvaluator"]


def __getattr__(name):
    # Importing a lightweight submodule such as relation_extraction should not
    # eagerly load the whole pipeline (including PDF/OCR/Paddle native modules).
    if name == "GraphRAGPipeline":
        from .graphrag_pipeline import GraphRAGPipeline
        return GraphRAGPipeline
    if name == "GraphEvaluator":
        from .graph_evaluator import GraphEvaluator
        return GraphEvaluator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
