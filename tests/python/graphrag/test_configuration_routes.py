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

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def api(monkeypatch):
    manager = Mock()
    manager.reset_runtime_config.return_value = {
        "embedding": {"url": "", "instances": [], "future_field": "from-manager"},
        "reranker": {"url": "", "instances": []},
    }
    runtime = types.ModuleType("jianghuai_app.runtime")
    runtime._config_manager = manager
    pipelines = types.ModuleType("jianghuai_app.pipelines")
    pipelines.clear_pipeline_cache = Mock()
    monkeypatch.setitem(sys.modules, "jianghuai_app.runtime", runtime)
    monkeypatch.setitem(sys.modules, "jianghuai_app.pipelines", pipelines)

    name = "jianghuai_app.routes.configuration"
    spec = importlib.util.spec_from_file_location(name, ROOT / "jianghuai_app/routes/configuration.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    app = FastAPI()
    app.include_router(module.router)
    return TestClient(app), manager, pipelines.clear_pipeline_cache


def test_reset_section_returns_actual_config(api):
    client, manager, clear_cache = api
    response = client.post("/reset_config", params={"section": "embedding"})
    assert response.status_code == 200
    assert response.json() == {
        "message": "ok",
        "reset": "embedding",
        "config": {"url": "", "instances": [], "future_field": "from-manager"},
    }
    manager.reset_runtime_config.assert_called_once_with("embedding")
    clear_cache.assert_called_once_with()


def test_reset_all_returns_complete_config(api):
    client, manager, clear_cache = api
    response = client.post("/reset_config")
    assert response.status_code == 200
    assert response.json()["reset"] == "all"
    assert response.json()["config"] == manager.reset_runtime_config.return_value
    manager.reset_runtime_config.assert_called_once_with(None)
    clear_cache.assert_called_once_with()


def test_reset_unknown_section_keeps_error_contract(api):
    client, manager, clear_cache = api
    manager.reset_runtime_config.side_effect = ValueError("Unknown config section: invalid")
    response = client.post("/reset_config", params={"section": "invalid"})
    assert response.status_code == 400
    assert response.json() == {"error": "Unknown config section: invalid"}
    clear_cache.assert_not_called()
