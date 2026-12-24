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
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from mx_rag.utils.file_check import SecDirCheck


SUPPORTED_IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "PNG"]
MAX_FILE_SIZE_10M = 100 * 1024 * 1024
DEFAULT_OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), "multimodal_output")
# MinerU 解析输出目录的文件数上限：一个复杂 PDF 可能输出数百个图片+md 文件，
# 且 output_folder 为共享目录不会自动清理，512 过小，调整为 10000
MAX_OUTPUT_FILE_NUM = 10000

@dataclass
class MultimodalConfig:
    parser_server: str
    vlm_servers: List[List[str]]
    vlm_model_name: str
    parser_servers: Optional[List[str]] = None
    vlm_model_path: Optional[str] = None
    vlm_headers: Dict[str, str] = field(default_factory=lambda: {"Content-Type": "application/json"})
    # 第三方 API 鉴权 token；留空时 VLM 请求不携带 Authorization 头（兼容无鉴权内部服务）
    vlm_token: str = ""
    emb_model_path: Optional[str] = None
    emb_server_url: Optional[str] = None
    emb_model_name: Optional[str] = None
    filter_type: int = 4
    truncate_dim: int = 512
    num_workers_per_server: int = 8
    batch_size: int = 64
    output_folder: Optional[str] = None
    merge_type: str = "replace"
    prompt_path: Optional[str] = None
    vlm_result_name: str = "tmp"
    device: str = "npu:0"
    timeout: int = 300
    vlm_max_tokens: int = 1024
    vlm_temperature: float = 0.1
    save_mineru_zip: bool = True
    mineru_zip_dir: str = "./mineru_results"
    # MinerU 任务级总超时（秒）：单次 HTTP timeout 只约束一次请求，
    # 任务停在 running 时需要该上限兜底，否则轮询循环永不退出。
    # 默认值与 long_video.max_wait_sec 一致（1800s），避免大文档在新版本上
    # 由"成功"退化为"超时失败"。
    max_wait: int = 1800

    def __post_init__(self):
        if not isinstance(self.save_mineru_zip, bool):
            raise ValueError("save_mineru_zip must be a bool")
        if (not isinstance(self.mineru_zip_dir, str) or not self.mineru_zip_dir.strip()
                or "\x00" in self.mineru_zip_dir):
            raise ValueError("mineru_zip_dir must be a non-empty path")
        self.mineru_zip_dir = os.path.abspath(os.path.expanduser(self.mineru_zip_dir))
        if not self.output_folder:
            self.output_folder = DEFAULT_OUTPUT_FOLDER
            os.makedirs(self.output_folder, 0o750, exist_ok=True)
        SecDirCheck(self.output_folder, MAX_FILE_SIZE_10M, max_file_num=MAX_OUTPUT_FILE_NUM).check()
        if self.parser_servers is None:
            self.parser_servers = [self.parser_server] if self.parser_server else []
        self.parser_servers = [
            server.strip()
            for server in self.parser_servers
            if isinstance(server, str) and server.strip()
        ]
        if not self.parser_servers:
            raise ValueError("parser_server or parser_servers must be configured")
        if not self.parser_server:
            self.parser_server = self.parser_servers[0]
        if not self.vlm_servers and not self.vlm_model_path:
            raise ValueError(
                "either vlm_servers (service mode) or vlm_model_path (local mode) must be configured"
            )
        if not self.vlm_model_name:
            raise ValueError("vlm_model_name must be a non-empty str")
        if self.merge_type not in ("replace", "append"):
            raise ValueError("merge_type must be 'replace' or 'append'")
        if self.filter_type not in (1, 2, 3, 4):
            raise ValueError("filter_type must be 1, 2, 3, or 4")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.num_workers_per_server < 1:
            raise ValueError("num_workers_per_server must be >= 1")
        if (isinstance(self.max_wait, bool) or not isinstance(self.max_wait, int)
                or not 1 <= self.max_wait <= 86400):
            raise ValueError("max_wait must be an int in [1, 86400]")
