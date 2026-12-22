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

import json
import random
import unittest
from typing import Dict
from unittest import mock
from unittest.mock import patch

import numpy as np

from mx_rag.embedding.service import TEIEmbedding
from mx_rag.utils import ClientParam


class TestTEIEmbedding(unittest.TestCase):
    class Result:
        def __init__(self, success: bool, data: str):
            self.success = success
            self.data = data

    def test_batch_progress_reports_only_successful_batches(self):
        events = []

        def mock_post(url, body, headers):
            inputs = json.loads(body)["inputs"]
            return self.Result(True, json.dumps([[0.1] for _ in inputs]))

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(side_effect=mock_post)):
            embed = TEIEmbedding(url='https://localhost:8888/embed', client_param=ClientParam(use_http=True))
            result = embed.embed_documents(["abc"] * 5, batch_size=2, on_batch_complete=lambda *e: events.append(e))
        self.assertEqual(len(result), 5)
        self.assertEqual(events, [(0, 2, 5), (2, 2, 5), (4, 1, 5)])

    def test_batch_progress_failure_does_not_interrupt_embedding(self):
        def mock_post(url, body, headers):
            inputs = json.loads(body)["inputs"]
            return self.Result(True, json.dumps([[0.1] for _ in inputs]))

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(side_effect=mock_post)) as post:
            embed = TEIEmbedding(url='https://localhost:8888/embed', client_param=ClientParam(use_http=True))
            result = embed.embed_documents(
                ["abc"] * 5, batch_size=2,
                on_batch_complete=mock.Mock(side_effect=RuntimeError("progress failed")),
            )
        self.assertEqual(len(result), 5)
        self.assertEqual(post.call_count, 3)

    def test_request_success(self):
        # 测试 /embed接口
        test_embed_length = 1024

        def mock_post(url: str, body: str, headers: Dict):
            data = json.loads(body)
            response_data = []
            for i in range(len(data['inputs'])):
                response_data.append(np.random.rand(test_embed_length).tolist())
            return TestTEIEmbedding.Result(True, json.dumps(response_data))

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(side_effect=mock_post)):
            embed = TEIEmbedding(url='https://localhost:8888/embed', client_param=ClientParam(use_http=True))

            texts = ['abc'] * 100
            encoded_texts = embed.embed_documents(texts=texts)
            self.assertEqual(100, len(encoded_texts))

    def test_request_success_1(self):
        # 测试 /v1/embeddings接口
        test_embed_length = 1024

        def mock_post(url: str, body: str, headers: Dict):
            data = json.loads(body)

            response_data = {
                "object": "list",
                "data": [],
                "model": "bge-large-zh-v1.5",
                "usage": {
                    "prompt_tokens": 69,
                    "total_tokens": 69
                }
            }
            for i in range(len(data['input'])):
                response_data["data"].append(
                    {"object": "embedding", "embedding": np.random.rand(test_embed_length).tolist()})

            return TestTEIEmbedding.Result(True, json.dumps(response_data))

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(side_effect=mock_post)):
            embed = TEIEmbedding(url='https://localhost:8888/v1/embeddings', client_param=ClientParam(use_http=True))

            texts = ['abc'] * 100

            encoded_texts = embed.embed_documents(texts=texts)

            self.assertEqual(100, len(encoded_texts))

    def test_request_success_2(self):
        # 测试 /embed_sparse接口
        def mock_post(url: str, body: str, headers: Dict):
            data = json.loads(body)

            response_data = []
            for input_data in data['inputs']:
                item = [{"index": random.randint(0, 100), "value": random.uniform(1, 100)}
                        for j in range(len(input_data.split()))]
                response_data.append(item)
            return TestTEIEmbedding.Result(True, json.dumps(response_data))

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(side_effect=mock_post)):
            embed = TEIEmbedding(url='https://localhost:8888/embed_sparse', client_param=ClientParam(use_http=True))

            texts = ["I like learn english.", "The capital of China is Beijing."]

            encoded_texts = embed.embed_documents(texts=texts)

            self.assertEqual(2, len(encoded_texts))

    def test_empty_texts(self):
        embed = TEIEmbedding(url='https://localhost:8888/embed', client_param=ClientParam(use_http=True))

        texts = []
        with self.assertRaises(ValueError):
            embed.embed_documents(texts=texts)

    def test_request_failed(self):
        events = []

        def mock_post(*args, **kwargs):
            return TestTEIEmbedding.Result(False, "")

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(side_effect=mock_post)):
            embed = TEIEmbedding(url='https://localhost:8888/embed', client_param=ClientParam(use_http=True))

            texts = ['abc'] * 100
            try:
                encoded_texts = embed.embed_documents(texts=texts, on_batch_complete=lambda *e: events.append(e))
            except Exception as e:
                self.assertEqual(f"{e}", "tei get response failed")
            self.assertEqual(events, [])

    def test_request_failed_reports_http_detail(self):
        class FailedResult:
            success = False
            data = ""
            error = 'HTTP 401: {"error":{"message":"Invalid API-key provided."}}'

        with patch('mx_rag.utils.url.RequestUtils.post', mock.Mock(return_value=FailedResult())):
            embed = TEIEmbedding(url='https://example.com/v1/embeddings',
                                 client_param=ClientParam(use_http=True), model_name='m')
            with self.assertRaises(Exception) as ctx:
                embed.embed_documents(texts=['abc'])
            self.assertIn("HTTP 401", str(ctx.exception))
            self.assertIn("Invalid API-key", str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
