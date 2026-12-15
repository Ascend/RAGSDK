"""前端错误展示应优先使用后端返回的可读原因，而不是原始 HTTP 文案。"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests

SOURCE = Path(__file__).resolve().parents[3] / "web.py"
TREE = ast.parse(SOURCE.read_text())


def function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


def response(status_code=500, payload=None, text=""):
    def json():
        if payload is None:
            raise ValueError("not json")
        return payload

    return SimpleNamespace(status_code=status_code, json=json, text=text)


class ResponseErrorDetailTests(unittest.TestCase):
    def setUp(self):
        self.detail = function("_response_error_detail", {"requests": requests})

    def test_prefers_detail_field(self):
        resp = response(400, {"detail": "Embedding 服务未配置，请先完成服务配置"})
        self.assertEqual(self.detail(resp), "Embedding 服务未配置，请先完成服务配置")

    def test_falls_back_to_error_field(self):
        resp = response(409, {"error": "知识库尚未建图", "code": "knowledge_graph_not_ready"})
        self.assertEqual(self.detail(resp), "知识库尚未建图")

    def test_uses_plain_text_when_body_is_not_json(self):
        resp = response(500, None, text="Internal Server Error")
        self.assertEqual(self.detail(resp), "Internal Server Error")

    def test_uses_status_when_body_is_empty(self):
        resp = response(502, None, text="")
        self.assertEqual(self.detail(resp), "HTTP 502")


if __name__ == "__main__":
    unittest.main()
