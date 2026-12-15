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

import ipaddress
import ssl
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from mx_rag.utils import ClientParam
from mx_rag.utils.url import RequestUtils


class _PostHandler(BaseHTTPRequestHandler):
    response_body = b"{}"

    def do_POST(self):
        request_length = int(self.headers.get("Content-Length") or 0)
        if request_length:
            self.rfile.read(request_length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.response_body)))
        self.end_headers()
        self.wfile.write(self.response_body)

    def log_message(self, *_):
        pass


def _name(common_name):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _issue_certificate(subject, issuer, subject_key, issuer_key, extensions, lifetime):
    """签发一张证书，扩展项按 (extension, critical) 列表依次附加。"""
    moment = datetime.now(timezone.utc)
    builder = x509.CertificateBuilder(
        subject_name=subject,
        issuer_name=issuer,
        public_key=subject_key.public_key(),
        serial_number=x509.random_serial_number(),
        not_valid_before=moment - timedelta(minutes=5),
        not_valid_after=moment + lifetime,
    )
    for extension, critical in extensions:
        builder = builder.add_extension(extension, critical)
    return builder.sign(issuer_key, hashes.SHA256())


def _create_certificate_files(directory: Path):
    """生成一套临时 CA 与服务器证书，返回 {名称: 文件路径}。"""
    ca_key = ec.generate_private_key(ec.SECP256R1())
    root_subject = _name("RAGSDK Test Root CA")
    root_certificate = _issue_certificate(
        subject=root_subject,
        issuer=root_subject,
        subject_key=ca_key,
        issuer_key=ca_key,
        extensions=[
            (x509.BasicConstraints(ca=True, path_length=0), True),
            (x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False),
        ],
        lifetime=timedelta(days=1),
    )

    leaf_key = ec.generate_private_key(ec.SECP256R1())
    loopback = ipaddress.IPv4Address("127.0.0.1")
    leaf_certificate = _issue_certificate(
        subject=_name("localhost"),
        issuer=root_subject,
        subject_key=leaf_key,
        issuer_key=ca_key,
        extensions=[
            (x509.BasicConstraints(ca=False, path_length=None), True),
            (
                x509.SubjectAlternativeName(
                    [x509.DNSName("localhost"), x509.IPAddress(loopback)]
                ),
                False,
            ),
            (x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False),
            (x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False),
            (x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()), False),
        ],
        lifetime=timedelta(hours=12),
    )

    paths = {
        "ca": directory / "test-root-ca.pem",
        "cert": directory / "test-server-cert.pem",
        "key": directory / "test-server-key.pem",
    }
    paths["ca"].write_bytes(root_certificate.public_bytes(serialization.Encoding.PEM))
    paths["cert"].write_bytes(leaf_certificate.public_bytes(serialization.Encoding.PEM))
    paths["key"].write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return paths


class _LocalHttpsServer:
    """仅在回环地址上提供 HTTPS 端点，供单个测试使用。"""

    def __init__(self):
        self._directory = None
        self._httpd = None
        self._thread = None
        self.url = ""
        self.ca_file = None

    def start(self):
        self._directory = tempfile.TemporaryDirectory()
        files = _create_certificate_files(Path(self._directory.name))
        tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_context.minimum_version = ssl.TLSVersion.TLSv1_3
        tls_context.load_cert_chain(files["cert"], files["key"])

        self._httpd = HTTPServer(("127.0.0.1", 0), _PostHandler)
        self._httpd.socket = tls_context.wrap_socket(self._httpd.socket, server_side=True)
        self._httpd.handle_error = lambda *_: None
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"https://127.0.0.1:{self._httpd.server_port}"
        self.ca_file = files["ca"]
        return self

    def close(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._directory is not None:
            self._directory.cleanup()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


class TestHttpsCertificateValidation(unittest.TestCase):
    def test_real_https_request_requires_trusted_certificate(self):
        with _LocalHttpsServer() as endpoint:
            default_context = ssl.create_default_context

            def context_with_test_root(*args, **kwargs):
                context = default_context(*args, **kwargs)
                context.load_verify_locations(endpoint.ca_file)
                return context

            client_param = ClientParam(use_http=True, retries=0, timeout=5)
            with patch(
                "mx_rag.utils.tlsconfing.ssl.create_default_context",
                side_effect=context_with_test_root,
            ):
                trusted_client = RequestUtils(client_param=client_param)

            trusted_result = trusted_client.post(
                endpoint.url, "{}", {"Content-Type": "application/json"}
            )
            self.assertTrue(trusted_result.success)
            self.assertEqual(trusted_result.data, b"{}")

            untrusted_client = RequestUtils(client_param=client_param)
            untrusted_result = untrusted_client.post(
                endpoint.url, "{}", {"Content-Type": "application/json"}
            )
            self.assertFalse(untrusted_result.success)

            trusted_client.pool.clear()
            untrusted_client.pool.clear()


if __name__ == "__main__":
    unittest.main()
