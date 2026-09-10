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

Exception taxonomy of the long-video service client (RFC §5.2 status mapping).

Mapping aligned with the integration RFC (youzhen_ragsdk side semantics):

- ``LongVideoBadRequestError``        -> upstream/user error, demo maps to 400
- ``LongVideoServiceUnavailableError``-> LV-Service / embedding unreachable, demo maps to 502
- ``LongVideoTimeoutError``           -> task/watchdog/poll timeout, demo maps to 504
- ``LongVideoConcurrencyError``       -> service gate full (429), demo提示稍后重试
"""


class LongVideoError(Exception):
    """Base error of the long-video client component."""


class LongVideoBadRequestError(LongVideoError):
    """The request or the video itself is not processable (400 family)."""


class LongVideoServiceUnavailableError(LongVideoError):
    """LV-Service or its downstream (embedding) is unavailable (502 family)."""


class LongVideoTimeoutError(LongVideoError):
    """Task-level or wait-level timeout (504 family)."""


class LongVideoConcurrencyError(LongVideoError):
    """The service concurrency gate is full (429); caller should retry later."""
