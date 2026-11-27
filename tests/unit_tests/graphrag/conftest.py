#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# RAGSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""
Pytest configuration for the graphrag unit tests.

The ``mx_rag.graphrag`` package ``__init__`` imports two heavyweight modules
(``graphrag_pipeline`` / ``graph_evaluator``) that pull in the full graphrag
stack (langchain_opengauss, storage, reranker, ...). The multimodal subpackage
itself does not depend on them. In a minimal test environment where those
optional deps are absent, inject lightweight stubs so the multimodal module can
be imported. On a fully provisioned CI environment the real modules import
successfully and no stub is ever injected, so other graphrag tests are unaffected.
"""

import importlib
import sys
import types


def _ensure_stub_if_unavailable(fullname, attr_name):
    try:
        importlib.import_module(fullname)
    except (ImportError, ModuleNotFoundError):
        if fullname not in sys.modules:
            stub = types.ModuleType(fullname)
            setattr(stub, attr_name, type(attr_name, (), {}))
            sys.modules[fullname] = stub


_ensure_stub_if_unavailable("mx_rag.graphrag.graphrag_pipeline", "GraphRAGPipeline")
_ensure_stub_if_unavailable("mx_rag.graphrag.graph_evaluator", "GraphEvaluator")
