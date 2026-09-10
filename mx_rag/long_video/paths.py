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

Shared-root relative path resolution (RFC §5.4/§9).

Wire paths are always relative to the shared root; resolution re-checks
realpath containment on the consumer side (defense in depth).
"""

import os
from typing import List

from .errors import LongVideoBadRequestError


def resolve_under_root(shared_root: str, relpath: str) -> str:
    """Resolves one wire relative path to an absolute path under shared_root.

    Raises:
        LongVideoBadRequestError: empty/NUL/absolute/traversing paths, or the
        resolved path escaping the shared root.
    """
    if not isinstance(relpath, str) or not relpath:
        raise LongVideoBadRequestError("相对路径必须为非空字符串")
    if "\x00" in relpath:
        raise LongVideoBadRequestError("相对路径不允许包含空字符")
    if relpath.startswith(("/", "\\")) or (len(relpath) > 1 and relpath[1] == ":"):
        raise LongVideoBadRequestError(f"须为相对路径：{relpath}")
    parts = [p for p in relpath.replace("\\", "/").split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise LongVideoBadRequestError(f"相对路径不允许包含 '..'：{relpath}")

    root = os.path.realpath(shared_root)
    abspath = os.path.realpath(os.path.join(root, relpath))
    if os.path.commonpath([root, abspath]) != root:
        raise LongVideoBadRequestError(f"路径越出共享根：{relpath}")
    return abspath


def resolve_frame_paths(shared_root: str, frame_relpaths: List[str]) -> List[str]:
    """Resolves a list of frame relative paths (order preserved)."""
    if not isinstance(frame_relpaths, list):
        raise LongVideoBadRequestError("frame_relpaths 必须为列表")
    return [resolve_under_root(shared_root, p) for p in frame_relpaths]


def to_relpath(shared_root: str, abspath: str) -> str:
    """Converts an absolute path under shared_root back to a wire relative path."""
    root = os.path.realpath(shared_root)
    real = os.path.realpath(abspath)
    if os.path.commonpath([root, real]) != root:
        raise LongVideoBadRequestError(f"路径越出共享根：{abspath}")
    return os.path.relpath(real, root).replace(os.sep, "/")
