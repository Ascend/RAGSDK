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

Long-video understanding client component (LV-Service consumer, RFC §3/§5).

Placed at the SDK top level (not under ``graphrag/multimodal``) so the
component carries no heavy dependency chain (paddle/torch) and stays
independently importable and testable.
"""

__all__ = [
    "LongVideoServiceClient",
    "LongVideoConfig",
    "LongVideoError",
    "LongVideoBadRequestError",
    "LongVideoServiceUnavailableError",
    "LongVideoTimeoutError",
    "LongVideoConcurrencyError",
    "resolve_under_root",
    "resolve_frame_paths",
    "to_relpath",
]

from mx_rag.long_video.client import LongVideoServiceClient
from mx_rag.long_video.config import LongVideoConfig
from mx_rag.long_video.errors import (
    LongVideoBadRequestError,
    LongVideoConcurrencyError,
    LongVideoError,
    LongVideoServiceUnavailableError,
    LongVideoTimeoutError,
)
from mx_rag.long_video.paths import resolve_frame_paths, resolve_under_root, to_relpath
