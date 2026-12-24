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
import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

SOURCE = Path(__file__).resolve().parents[3] / "jianghuai_app/upload_service.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))
NODE = next(
    node for node in TREE.body
    if isinstance(node, ast.AsyncFunctionDef) and node.name == "_process_multimodal_upload"
)


def _load_process_multimodal_upload(namespace):
    exec(compile(ast.Module(body=[NODE], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_process_multimodal_upload"]


class MultimodalParseIsolationTest(unittest.TestCase):
    def test_single_document_uses_run_subfolder_and_records_fallback(self):
        get_config = Mock(side_effect=RuntimeError("MinerU unavailable"))
        namespace = {
            "Optional": Optional,
            "logger": Mock(),
            "_check_multimodal_needed": lambda _: True,
            "_is_video_file": lambda _: False,
            "_is_audio_file": lambda _: False,
            "_is_image_file": lambda _: False,
            "_get_multimodal_config": get_config,
        }
        process = _load_process_multimodal_upload(namespace)
        fallback = {}

        result = asyncio.run(process("a.pdf", 1, fallback_info=fallback))

        self.assertEqual(result, ("a.pdf", None))
        self.assertEqual(get_config.call_args.kwargs, {"run_subfolder_prefix": "parse"})
        self.assertIn("MinerU unavailable", fallback["reason"])

    def test_image_fallback_records_reason(self):
        async def _no_markdown(_):
            return None

        namespace = {
            "Optional": Optional,
            "logger": Mock(),
            "_check_multimodal_needed": lambda _: True,
            "_is_video_file": lambda _: False,
            "_is_audio_file": lambda _: False,
            "_is_image_file": lambda _: True,
            "_config_manager": SimpleNamespace(
                get_multimodal_config=lambda: {"image_parser": "vlm"}
            ),
            "_process_image_to_md": _no_markdown,
        }
        process = _load_process_multimodal_upload(namespace)
        fallback = {}

        result = asyncio.run(process("a.png", 1, fallback_info=fallback))

        self.assertEqual(result, ("a.png", None))
        self.assertEqual(
            fallback["reason"],
            "图片多模态解析失败，已降级为 ImageLoader base64",
        )


if __name__ == "__main__":
    unittest.main()
