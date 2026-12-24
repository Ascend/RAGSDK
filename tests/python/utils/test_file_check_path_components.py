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

import os
import tempfile
import unittest
from pathlib import Path

from mx_rag.utils.file_check import FileCheck, FileCheckError


class FileCheckPathComponentTest(unittest.TestCase):
    def test_double_dot_inside_filename_is_allowed(self):
        for path in (
            "/opt/up/a..b.pdf",
            "/opt/up/报告..2024.pdf",
            "/opt/up/DR...项目.pdf",
            "/opt/up/项目 “A” .. 计划.pdf",
        ):
            with self.subTest(path=path):
                FileCheck.check_input_path_valid(path)

    def test_dot_dot_path_component_is_rejected(self):
        for path in (
            "/opt/up/a/../b.pdf",
            "/opt/up/../../etc/passwd",
            "../x",
        ):
            with self.subTest(path=path):
                with self.assertRaises(FileCheckError):
                    FileCheck.check_input_path_valid(path, check_real_path=False)

    def test_backslash_is_treated_as_posix_filename_character(self):
        FileCheck.check_input_path_valid(r"/opt/up/a\..\b.pdf", check_real_path=False)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            (target / "secret.txt").write_text("secret", encoding="utf-8")
            link = root / "link"
            try:
                os.symlink(target, link, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlink is unavailable: {exc}")

            with self.assertRaises(FileCheckError):
                FileCheck.check_input_path_valid(str(link / "secret.txt"))


if __name__ == "__main__":
    unittest.main()
