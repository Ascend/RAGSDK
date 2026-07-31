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

from typing import List



from langchain.text_splitter import TextSplitter
from mx_rag.utils.common import validate_params, MAX_SPLIT_SIZE


class MarkdownTableSplitter(TextSplitter):
    """Text splitter for Markdown documents with hierarchical header support."""

    @validate_params(
        chunk_size=dict(
            validator=lambda x: isinstance(x, int) and x > 0,
            message="chunk_size must be a positive integer",
        ),
        chunk_overlap=dict(
            validator=lambda x: isinstance(x, int) and x >= 0,
            message="chunk_overlap must be a non-negative integer",
        )
    )
    def __init__(
        self,
        chunk_size: int = 1024,
        chunk_overlap: int = 10,
        **kwargs,
    ):
        """Initialize the text splitter with chunk size and overlap settings."""
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        
    @validate_params(
        text=dict(
            validator=lambda x: isinstance(x, str) and len(x) <= MAX_SPLIT_SIZE,
            message="text must be a string, length range [0, 100 * 1024 * 1024]",
        )
    )
    def split_text(self, text: str) -> List[str]:
        """
            切分标准Github Markdown表格
            :return: 切分后的子表格字符串列表
        """
        # 清洗行，去除空行
        raw_lines = [line.rstrip("\n") for line in text.splitlines()]
        table_lines = [ln for ln in raw_lines if ln.strip() != ""]

        # 表格至少需要表头+分隔行
        if len(table_lines) < 2:
            return [text]

        header_line = table_lines[0]
        sep_line = table_lines[1]
        data_lines = table_lines[2:]
        total_data_num = len(data_lines)

        # 没有数据行直接返回
        if total_data_num == 0:
            return [text]

        chunks: List[str] = []
        start_idx = 0

        while start_idx < total_data_num:
            current_sum = 0
            end_idx = start_idx
            selected_lines = []

            # 从start_idx向后收集数据行
            while end_idx < total_data_num:
                line_text = data_lines[end_idx]
                line_len = len(line_text)

                # 单行超过限制，优先处理
                if line_len > self.chunk_size:
                    # 如果已经收集到内容，先存入chunk
                    if selected_lines:
                        sub_table = "\n".join([header_line, sep_line] + selected_lines)
                        chunks.append(sub_table)
                        selected_lines.clear()
                        current_sum = 0

                    # 当前超长行独立作为一块
                    sub_table = "\n".join([header_line, sep_line, line_text])
                    chunks.append(sub_table)
                    end_idx += 1
                    start_idx = end_idx
                    break

                # 判断加上当前行会超限
                if current_sum + line_len > self.chunk_size and len(selected_lines) > 0:
                    break

                current_sum += line_len
                selected_lines.append(line_text)
                end_idx += 1
            else:
                # end_idx走到末尾，收集完毕
                pass

            # 跳出内层循环，如果没有选中任何行，终止（防异常）
            if not selected_lines:
                break

            # 生成当前子表格
            sub_table = "\n".join([header_line, sep_line] + selected_lines)
            chunks.append(sub_table)

            # ==========关键防死循环逻辑==========
            next_start = end_idx - self.chunk_overlap
            # 强制保证起点必须前进，不能原地不动
            if next_start <= start_idx:
                next_start = end_idx
            start_idx = next_start

        return chunks
