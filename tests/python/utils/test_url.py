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

import os
import ssl
import unittest
from unittest.mock import patch, MagicMock

from urllib3.exceptions import TimeoutError as urllib3_TimeoutError, HTTPError

from mx_rag.utils import ClientParam
from mx_rag.utils.url import is_url_valid, RequestUtils


class TestURL(unittest.TestCase):
    current_dir = os.path.dirname(os.path.realpath(__file__))
    cart_file = os.path.realpath(os.path.join(current_dir, "../../data/root_ca.crt"))

    def test_is_url_valid(self):
        # 简单模式同样允许 https（默认 TLS 上下文仍校验证书），以支持公网
        # HTTPS 模型服务；加固模式（use_http=False）仍只允许 https。
        self.assertTrue(is_url_valid("https://www.google.com", True))
        self.assertTrue(is_url_valid("https://www.google.com", False))
        self.assertTrue(is_url_valid("http://www.google.com", True))
        self.assertFalse(is_url_valid("http://www.google.com", False))
        self.assertFalse(is_url_valid("not a url", True))

    def test_post_streamly_invalid_url_does_not_send_request(self):
        with patch('mx_rag.utils.url.is_url_valid') as mock_is_url_valid:
            mock_is_url_valid.return_value = False
            with patch("mx_rag.utils.url.urllib3.PoolManager") as mock_pool_manager:
                request_utils = RequestUtils(client_param=ClientParam(use_http=True, timeout=10))
                results = list(request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'}))
                mock_pool_manager.return_value.request.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].success)

    def test_check_ca_content(self):
        with self.assertRaises(ValueError):
            client_param = ClientParam(use_http=False, ca_file=self.cart_file)
            request_utils = RequestUtils(client_param=client_param)
            request_utils._check_ca_content(self.cart_file)

        with patch('builtins.open') as mock_open:
            mock_open.side_effect = FileNotFoundError
            with self.assertRaises(ValueError):
                client_param = ClientParam(use_http=False, ca_file=self.cart_file)
                request_utils = RequestUtils(client_param=client_param)
                request_utils._check_ca_content(self.cart_file)

        with patch('builtins.open') as mock_open:
            mock_open.side_effect = PermissionError
            with self.assertRaises(ValueError):
                client_param = ClientParam(use_http=False, ca_file=self.cart_file)
                request_utils = RequestUtils(client_param=client_param)
                request_utils._check_ca_content(self.cart_file)

        with patch('builtins.open') as mock_open:
            mock_open.side_effect = Exception("Unknown error")
            with self.assertRaises(ValueError):
                client_param = ClientParam(use_http=False, ca_file=self.cart_file)
                request_utils = RequestUtils(client_param=client_param)
                request_utils._check_ca_content(self.cart_file)

    @patch("mx_rag.utils.url.urllib3.PoolManager")
    def test_simple_mode_uses_verified_default_tls_context(self, mock_pool_manager):
        RequestUtils(client_param=ClientParam(use_http=True))

        ssl_context = mock_pool_manager.call_args.kwargs["ssl_context"]
        self.assertEqual(ssl_context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ssl_context.check_hostname)

    @patch("mx_rag.utils.url.is_url_valid", return_value=True)
    @patch("mx_rag.utils.url.urllib3.PoolManager")
    def test_post_without_content_length_enforces_response_limit(self, mock_pool_manager, _):
        mock_pool = mock_pool_manager.return_value
        request_utils = RequestUtils(
            client_param=ClientParam(use_http=True, retries=0, response_limit_size=4)
        )
        mock_response = MagicMock(headers={}, status=200)
        mock_pool.request.return_value = mock_response

        mock_response.read.return_value = b"1234"
        result = request_utils.post("http://test.com", "body", {})
        self.assertTrue(result.success)
        self.assertEqual(result.data, b"1234")
        mock_response.read.assert_called_with(amt=5)

        mock_response.read.return_value = b"12345"
        result = request_utils.post("http://test.com", "body", {})
        self.assertFalse(result.success)

    @patch("mx_rag.utils.url.is_url_valid", return_value=True)
    @patch("mx_rag.utils.url.urllib3.PoolManager")
    def test_post_streamly_without_content_length_keeps_stream_limit(self, mock_pool_manager, _):
        mock_pool = mock_pool_manager.return_value
        request_utils = RequestUtils(
            client_param=ClientParam(use_http=True, retries=0, response_limit_size=32)
        )
        mock_response = MagicMock(headers={"Content-Type": "text/event-stream"}, status=200)
        mock_pool.request.return_value = mock_response

        mock_response.stream.return_value = iter([b"data: one\n", b"data: two\n"])
        results = list(request_utils.post_streamly("http://test.com", "body", {}))
        self.assertTrue(all(result.success for result in results))
        self.assertEqual([result.data for result in results], [b"data: one\n", b"data: two\n"])

        request_utils.response_limit_size = 4
        mock_response.stream.return_value = iter([b"12345"])
        results = list(request_utils.post_streamly("http://test.com", "body", {}))
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].success)

    @patch("mx_rag.utils.url.is_url_valid", return_value=True)
    @patch("mx_rag.utils.url.urllib3.PoolManager")
    def test_error_response_logs_raw_body_without_exposing_it(self, mock_pool_manager, _):
        mock_pool = mock_pool_manager.return_value
        request_utils = RequestUtils(client_param=ClientParam(use_http=True, retries=0))
        mock_response = MagicMock(headers={"Content-Length": "600"}, status=400)
        mock_response.read.return_value = b"x" * 600
        mock_pool.request.return_value = mock_response

        with patch("mx_rag.utils.url.logger.error") as mock_logger:
            result = request_utils.post("http://test.com", "body", {})

        self.assertFalse(result.success)
        # 非 JSON 响应只回传状态码，原始内容仅写入服务端日志。
        self.assertEqual(result.error, "HTTP 400")
        mock_logger.assert_any_call("error response body: " + "x" * 500)
        mock_response.read.assert_called_with(amt=500)

    @patch("mx_rag.utils.url.is_url_valid", return_value=True)
    @patch("mx_rag.utils.url.urllib3.PoolManager")
    def test_error_response_only_exposes_whitelisted_message(self, mock_pool_manager, _):
        mock_pool = mock_pool_manager.return_value
        request_utils = RequestUtils(client_param=ClientParam(use_http=True, retries=0))
        body = (
            b'{"error": {"message": "Invalid API-key provided.", "type": "auth"},'
            b' "internal_url": "http://10.0.0.1:8080"}'
        )
        mock_response = MagicMock(headers={"Content-Type": "application/json"}, status=401)
        mock_response.read.return_value = body
        mock_pool.request.return_value = mock_response

        result = request_utils.post("http://test.com", "body", {})

        self.assertFalse(result.success)
        self.assertEqual(result.error, "HTTP 401: Invalid API-key provided.")
        self.assertNotIn("10.0.0.1", result.error)

    @patch("mx_rag.utils.url.is_url_valid", return_value=True)
    @patch("mx_rag.utils.url.urllib3.PoolManager")
    def test_post_returns_connection_on_every_exit(self, mock_pool_manager, _):
        mock_pool = mock_pool_manager.return_value
        request_utils = RequestUtils(
            client_param=ClientParam(use_http=True, retries=0, response_limit_size=4)
        )

        succeeded = MagicMock(headers={}, status=200)
        succeeded.read.return_value = b"1234"
        mock_pool.request.return_value = succeeded
        self.assertTrue(request_utils.post("http://test.com", "body", {}).success)
        succeeded.release_conn.assert_called_once()
        succeeded.close.assert_not_called()

        oversized = MagicMock(headers={}, status=200)
        oversized.read.return_value = b"12345"
        mock_pool.request.return_value = oversized
        self.assertFalse(request_utils.post("http://test.com", "body", {}).success)
        oversized.close.assert_called_once()
        oversized.release_conn.assert_not_called()

        declared = MagicMock(headers={"Content-Length": "5"}, status=200)
        mock_pool.request.return_value = declared
        self.assertFalse(request_utils.post("http://test.com", "body", {}).success)
        declared.close.assert_called_once()

        invalid = MagicMock(headers={"Content-Length": "invalid"}, status=200)
        mock_pool.request.return_value = invalid
        self.assertFalse(request_utils.post("http://test.com", "body", {}).success)
        invalid.close.assert_called_once()

    def test_post(self):
        with patch('mx_rag.utils.url.is_url_valid') as mock_is_url_valid:
            mock_is_url_valid.return_value = False
            client_param = ClientParam(use_http=True, timeout=10)
            request_utils = RequestUtils(client_param=client_param)
            result = request_utils.post('http://test.com', 'body', {'headers': 'headers'})
            self.assertFalse(result.success)
            result = request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'})
            self.assertFalse(list(result)[0].success)

        with patch('mx_rag.utils.url.is_url_valid') as mock_is_url_valid:
            mock_is_url_valid.return_value = True
            with patch("mx_rag.utils.url.urllib3.PoolManager") as mock_pool_manager:
                mock_pool = mock_pool_manager.return_value
                mock_pool.request.side_effect = urllib3_TimeoutError
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://test.com', 'body', {'headers': 'headers'})
                self.assertFalse(result.success)
                result = request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'})
                self.assertFalse(list(result)[0].success)

                mock_pool.request.side_effect = HTTPError
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://test.com', 'body', {'headers': 'headers'})
                self.assertFalse(result.success)
                result = request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'})
                self.assertFalse(list(result)[0].success)

                mock_pool.request.side_effect = Exception
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://test.com', 'body', {'headers': 'headers'})
                self.assertFalse(result.success)
                result = request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'})
                self.assertFalse(list(result)[0].success)

            with patch("mx_rag.utils.url.urllib3.PoolManager") as mock_pool_manager:
                mock_pool = mock_pool_manager.return_value
                # 模拟成功响应对象
                mock_response = MagicMock(headers={'Content-Length': '10', 'Content-Type': 'text/event-stream'},
                                          status=200)  # 模拟有效的 Content-Length
                mock_response.read.return_value = b"response data"
                mock_pool.request.return_value = mock_response
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://www.google.com', 'body', {'headers': 'headers'})
                self.assertTrue(result.success)
                result = list(request_utils.post_streamly('http://www.google.com', 'body', {'headers': 'headers'}))
                self.assertEqual(result, [])

                # 分块响应可能不带 Content-Length，应正常读取而不是直接判失败
                mock_response = MagicMock(headers={'Content-Type': 'application/json'}, status=200)
                mock_response.read.return_value = b'{"data": []}'
                mock_pool.request.return_value = mock_response
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://www.google.com', 'body', {'headers': 'headers'})
                self.assertTrue(result.success)
                self.assertEqual(result.data, b'{"data": []}')

                mock_response = MagicMock(headers={'Content-Length': 'invalid', 'Content-Type': None}, status=200)
                mock_response.read.return_value = b"response data"
                mock_pool.request.return_value = mock_response
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://www.google.com', 'body', {'headers': 'headers'})
                self.assertFalse(result.success)
                result = list(request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'}))
                self.assertFalse(result[0].success)

                mock_response = MagicMock(headers={'Content-Length': '5000', 'Content-Type': 'test'}, status=200)
                mock_response.read.return_value = b"response data"
                mock_pool.request.return_value = mock_response
                request_utils = RequestUtils(client_param=client_param)
                request_utils.response_limit_size = 1000
                result = request_utils.post('http://www.google.com', 'body', {'headers': 'headers'})
                self.assertFalse(result.success)
                result = list(request_utils.post_streamly('http://test.com', 'body', {'headers': 'headers'}))
                self.assertFalse(result[0].success)

                mock_response = MagicMock(headers={'Content-Length': '10', 'Content-Type': 'text/event-stream'},
                                          status=400)
                mock_response.read.return_value = b"response data"
                mock_pool.request.return_value = mock_response
                request_utils = RequestUtils(client_param=client_param)
                result = request_utils.post('http://www.google.com', 'body', {'headers': 'headers'})
                self.assertFalse(result.success)
                self.assertEqual(result.error, "HTTP 400")
