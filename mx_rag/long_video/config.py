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

Configuration object of the long-video service client (RFC §5.4).
"""

import os
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class LongVideoConfig:
    """Typed configuration for the long-video orchestration branch.

    Routing rule (RFC §4.1): the branch is active exactly when
    ``service_url`` is configured; there is deliberately no ``enabled``
    switch.
    """

    service_url: str  # LV-Service base url, http(s)://ip:port; empty = branch inactive
    shared_root: str  # local shared root; wire paths are relative to it
    target_segment_duration: float = 25.0
    dedup_diff_threshold: float = 0.05
    max_frames_per_segment: int = 8
    poll_interval_sec: float = 5.0
    max_wait_sec: float = 1800.0
    describe_concurrency: int = 8
    graph_build_async: bool = True
    fallback_to_legacy_video_service: bool = False
    token: str = ""  # optional bearer token (empty = no auth header)
    extra: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.service_url, str):
            raise TypeError("service_url must be str")
        if self.service_url and not (self.service_url.startswith("http://") or self.service_url.startswith("https://")):
            raise ValueError(f"service_url 须以 http:// 或 https:// 开头：{self.service_url}")
        if self.service_url.endswith("/"):
            self.service_url = self.service_url.rstrip("/")
        if self.is_active:
            if not isinstance(self.shared_root, str) or not self.shared_root:
                raise ValueError("启用长视频链路时 shared_root 必须为非空字符串")
            if not os.path.isabs(self.shared_root):
                raise ValueError(f"shared_root 须为绝对路径：{self.shared_root}")
        if not (0 < self.target_segment_duration <= 86400):
            raise ValueError("target_segment_duration must be in (0, 86400]")
        if not (0 <= self.dedup_diff_threshold < 1.0):
            raise ValueError("dedup_diff_threshold must be in [0, 1)")
        if not (1 <= self.max_frames_per_segment <= 24):
            raise ValueError("max_frames_per_segment must be in [1, 24]")
        if self.poll_interval_sec <= 0 or self.max_wait_sec <= 0:
            raise ValueError("poll_interval_sec and max_wait_sec must be positive")
        if self.describe_concurrency < 1:
            raise ValueError("describe_concurrency must be a positive integer")
        if not isinstance(self.token, str) or len(self.token) > 128:
            raise ValueError("token must be a string with length <= 128")

    @property
    def is_active(self) -> bool:
        """The long-video branch routes videos only when a service is configured."""
        return bool(self.service_url)

    def to_request_defaults(self) -> Dict[str, object]:
        """Fields transmitted to LV-Service inside the segment request body."""
        return {
            "target_segment_duration": self.target_segment_duration,
            "dedup_diff_threshold": self.dedup_diff_threshold,
            "max_frames_per_segment": self.max_frames_per_segment,
        }
