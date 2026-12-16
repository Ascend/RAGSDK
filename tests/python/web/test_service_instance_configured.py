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
import copy
import unittest
from pathlib import Path
from urllib.parse import urlsplit

SOURCE = Path(__file__).resolve().parents[3] / "web.py"
TREE = ast.parse(SOURCE.read_text())


def function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class FakeResponse:
    def __init__(self, status_code=200, payload=None, json_error=None):
        self.status_code = status_code
        self.payload = payload
        self.json_error = json_error

    def json(self):
        if self.json_error:
            raise self.json_error
        return self.payload


class ServiceConfigSaveTests(unittest.TestCase):
    def setUp(self):
        self.namespace = {
            "urlsplit": urlsplit,
            "EMPTY_SERVICE_INSTANCE": {"url": "http://", "model_name": "", "token": ""},
        }
        for name in (
            "_normalize_service_url", "_init_service_instances", "_service_instance_configured",
            "_prepare_service_instances", "_service_section_save_action", "_save_service_section",
        ):
            function(name, self.namespace)
        self.configured = self.namespace["_service_instance_configured"]
        self.prepare = self.namespace["_prepare_service_instances"]
        self.save_action = self.namespace["_service_section_save_action"]
        self.save = self.namespace["_save_service_section"]
        self.init_instances = self.namespace["_init_service_instances"]

    def run_save(self, drafts, previous=None, response=None):
        state = {"emb_config": previous if previous is not None else {}}
        calls = []

        def request(*args, **kwargs):
            calls.append((args, kwargs))
            return response

        result = self.save(
            "embedding", "emb_config", "emb_instances", drafts, "/v1/embeddings", state, request,
        )
        return result, state, calls

    def previous_config(self):
        return {
            "url": "https://old/v1/embeddings", "urls": ["https://old/v1/embeddings"],
            "model_name": "old", "token": "", "instances": [],
        }

    def test_url_validation(self):
        valid = ("https://host/v1/embeddings", "http://host:8000", "10.0.0.10:2025",
                 "localhost:8000", "host/path", "[::1]:8000", "HTTP://HOST/v1")
        invalid = ("", "http://", "https://", "http:///", "https:///v1", "http:/host",
                   "ftp://host", "http://[::1", "http://host:bad", "http://host:70000")
        for url in valid:
            with self.subTest(valid=url):
                self.assertTrue(self.configured(url, "m"))
        for url in invalid:
            with self.subTest(invalid=url):
                self.assertFalse(self.configured(url, "m"))
        self.assertFalse(self.configured("https://host", "  "))

    def test_prepare_preserves_drafts_and_reports_original_rows(self):
        drafts = [
            {"url": "http://", "model_name": "", "token": ""},
            {"url": "10.0.0.10:2025", "model_name": " m ", "token": " secret "},
            {"url": "https://draft", "model_name": "", "token": "keep"},
            {"url": "ftp://host", "model_name": "m", "token": ""},
            {"url": "https://host/custom/", "model_name": "m2", "token": ""},
        ]
        original = copy.deepcopy(drafts)
        instances, invalid_rows = self.prepare(drafts, "/v1/embeddings")
        self.assertEqual(invalid_rows, [3, 4])
        self.assertEqual(instances, [
            {"url": "http://10.0.0.10:2025/v1/embeddings", "model_name": "m", "token": "secret"},
            {"url": "https://host/custom", "model_name": "m2", "token": ""},
        ])
        self.assertEqual(drafts, original)

    def test_save_action_distinguishes_save_clear_and_skip(self):
        instances = [{"url": "https://host/v1/embeddings", "model_name": "m", "token": ""}]
        self.assertEqual(self.save_action({}, instances, []), "save")
        self.assertEqual(self.save_action(self.previous_config(), [], []), "clear")
        previous = {"instances": [{"url": "https://host/v1/rerank", "model_name": "m"}]}
        self.assertEqual(self.save_action(previous, [], []), "clear")
        self.assertEqual(self.save_action(self.previous_config(), [], [1]), "skip")
        for previous in ({}, {"instances": []}, {"url": "http://", "model_name": ""}):
            with self.subTest(previous=previous):
                self.assertEqual(self.save_action(previous, [], []), "skip")

    def test_save_keeps_incomplete_drafts_and_only_submits_valid_instances(self):
        drafts = [
            {"url": "10.0.0.10:2025", "model_name": "m", "token": "token"},
            {"url": "https://draft", "model_name": "", "token": "keep"},
            {"url": "http://", "model_name": "", "token": ""},
        ]
        (action, ok, invalid_rows), state, calls = self.run_save(
            drafts, self.previous_config(), FakeResponse(),
        )
        self.assertEqual((action, ok, invalid_rows), ("save", True, [2]))
        self.assertEqual(state["emb_instances"], drafts)
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args, ("POST", "/update_config"))
        config = kwargs["json"]["data"]
        self.assertEqual(config["urls"], ["http://10.0.0.10:2025/v1/embeddings"])
        self.assertEqual(len(config["instances"]), 1)
        self.assertEqual(state["emb_config"], config)

    def test_incomplete_draft_does_not_clear_previous_config(self):
        previous = self.previous_config()
        drafts = [{"url": "https://draft", "model_name": "", "token": "keep"}]
        (action, ok, invalid_rows), state, calls = self.run_save(drafts, previous)
        self.assertEqual((action, ok, invalid_rows), ("skip", False, [1]))
        self.assertEqual(calls, [])
        self.assertEqual(state["emb_config"], previous)
        self.assertEqual(state["emb_instances"], drafts)

    def test_empty_placeholders_skip_when_never_configured(self):
        drafts = [{"url": "http://", "model_name": "", "token": ""}]
        (action, ok, invalid_rows), state, calls = self.run_save(drafts)
        self.assertEqual((action, ok, invalid_rows), ("skip", False, []))
        self.assertEqual(calls, [])
        self.assertEqual(state["emb_instances"], drafts)

    def test_clear_uses_actual_backend_config(self):
        configs = [
            {"url": "", "urls": [], "model_name": "", "token": "", "instances": [],
             "future_field": "from-backend"},
            {"url": "https://default", "urls": ["https://default"], "model_name": "m",
             "token": "", "instances": [{"url": "https://default", "model_name": "m", "token": ""}]},
        ]
        for config in configs:
            with self.subTest(config=config):
                drafts = [dict(self.namespace["EMPTY_SERVICE_INSTANCE"])]
                result, state, calls = self.run_save(
                    drafts, self.previous_config(), FakeResponse(payload={"config": config}),
                )
                self.assertEqual(result, ("clear", True, []))
                self.assertEqual(state["emb_config"], config)
                self.assertEqual(state["emb_instances"], self.init_instances(config))
                self.assertEqual(calls[0][0], ("POST", "/reset_config"))

    def test_failed_clear_does_not_replace_previous_config(self):
        responses = (
            None, FakeResponse(500), FakeResponse(payload={}),
            FakeResponse(payload={"config": []}), FakeResponse(json_error=ValueError("bad json")),
        )
        drafts = [dict(self.namespace["EMPTY_SERVICE_INSTANCE"])]
        for response in responses:
            with self.subTest(response=response):
                previous = self.previous_config()
                (action, ok, _), state, calls = self.run_save(drafts, previous, response)
                self.assertEqual((action, ok), ("clear", False))
                self.assertEqual(state["emb_config"], previous)
                self.assertEqual(state["emb_instances"], drafts)
                self.assertEqual(len(calls), 1)

    def test_failed_save_preserves_previous_config_and_all_drafts(self):
        drafts = [{"url": "https://host", "model_name": "m", "token": "raw token"}]
        for response in (None, FakeResponse(500)):
            with self.subTest(response=response):
                previous = self.previous_config()
                (action, ok, _), state, _ = self.run_save(drafts, previous, response)
                self.assertEqual((action, ok), ("save", False))
                self.assertEqual(state["emb_config"], previous)
                self.assertEqual(state["emb_instances"], drafts)

    def test_empty_instance_rows_do_not_share_mutable_dicts(self):
        first = self.init_instances({})
        second = self.init_instances({})
        self.assertIsNot(first[0], second[0])
        first[0]["url"] = "https://changed"
        self.assertEqual(second[0]["url"], "http://")


if __name__ == "__main__":
    unittest.main()
