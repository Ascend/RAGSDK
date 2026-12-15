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

import unittest

from mx_rag.graphrag.config_manager import normalize_service_url


class ServiceUrlNormalizeTests(unittest.TestCase):
    def test_host_port_gets_default_path(self):
        self.assertEqual(
            normalize_service_url("10.0.0.10:2025", "/v1/chat/completions"),
            "http://10.0.0.10:2025/v1/chat/completions",
        )

    def test_url_with_path_is_preserved(self):
        urls = (
            "https://llm.example.com/compatible-mode/v1",
            "https://llm.example.com/compatible-mode/v1/embeddings",
            "https://host/v1",
            "https://host/api/v2",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(normalize_service_url(url, "/v1/embeddings"), url)

    def test_trailing_slash_is_removed_without_adding_endpoint(self):
        self.assertEqual(
            normalize_service_url("https://llm.example.com/compatible-mode/v1/", "/v1/embeddings"),
            "https://llm.example.com/compatible-mode/v1",
        )

    def test_empty_url_and_empty_default_path(self):
        self.assertEqual(normalize_service_url("", "/v1/embeddings"), "")
        self.assertEqual(normalize_service_url("10.0.0.10:8382", ""), "http://10.0.0.10:8382")


if __name__ == "__main__":
    unittest.main()
