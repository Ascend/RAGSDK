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
        chunk_overlap: int = 0,
        **kwargs,
    ):
        """Initialize the text splitter with chunk size and overlap settings."""
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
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
        长度约束规则：仅统计【数据行】字符长度，表头、分隔行、换行不计入长度预算
        每个分片均为合法markdown子表格（表头+分隔线+若干数据行）
        修复：超长单行处理后不会直接终止外层循环
        """
        raw_lines = [line.rstrip("\n") for line in text.splitlines()]
        table_lines = [ln for ln in raw_lines if ln.strip() != ""]

        if len(table_lines) < 2:
            return [text]

        header_line = table_lines[0]
        sep_line = table_lines[1]
        data_lines = table_lines[2:]
        total_data_num = len(data_lines)

        if total_data_num == 0:
            return [text]

        chunks: List[str] = []
        start_idx = 0

        while start_idx < total_data_num:
            current_data_len = 0
            selected_data: List[str] = []
            end_idx = start_idx
            handle_long_line = False

            while end_idx < total_data_num:
                line = data_lines[end_idx]
                line_len = len(line)

                # 情况1：当前单行自身超过chunk_size
                if line_len > self.chunk_size:
                    # 先输出已经收集到的数据行
                    if selected_data:
                        sub_table = "\n".join([header_line, sep_line] + selected_data)
                        chunks.append(sub_table)
                        selected_data.clear()
                        current_data_len = 0
                    # 超长行按 chunk_size 拆分为多段，每段作为独立子表格（表头+分隔线+段行），
                    # 使 chunk_size 对超长数据行同样生效，避免「一行一 chunk」不受控；
                    # 拆分步长考虑 chunk_overlap（防御 step>=1 防止死循环）。
                    step = max(1, self.chunk_size - self.chunk_overlap)
                    for seg_start in range(0, line_len, step):
                        segment = line[seg_start: seg_start + self.chunk_size]
                        single_table = "\n".join([header_line, sep_line, segment])
                        chunks.append(single_table)
                    end_idx += 1
                    start_idx = end_idx
                    handle_long_line = True
                    break

                # 情况2：加上当前行会超出限额，停止收集
                if current_data_len + line_len > self.chunk_size and len(selected_data) > 0:
                    break

                # 可以加入当前分组
                current_data_len += line_len
                selected_data.append(line)
                end_idx += 1
            else:
                # 遍历到数据末尾正常退出
                pass

            # 如果刚刚处理了超长单行，直接进入下一轮外层循环，跳过下方selected_data判断
            if handle_long_line:
                continue

            # 如果收集到行，则生成表格
            if selected_data:
                sub_table = "\n".join([header_line, sep_line] + selected_data)
                chunks.append(sub_table)
                if end_idx >= total_data_num:
                    # 数据已全部消费，无需再为下一分片预留重叠，避免尾部重复分片
                    break
                # 计算下一轮起始索引：chunk_overlap 是字符预算，需从尾部按行回退，
                # 不能直接当作行数（否则重叠字符数被成倍放大或丢失）
                next_start = end_idx
                overlap_len = 0
                while next_start > start_idx:
                    row_len = len(data_lines[next_start - 1])
                    if overlap_len + row_len > self.chunk_overlap:
                        break
                    overlap_len += row_len
                    next_start -= 1
                if next_start <= start_idx:
                    next_start = end_idx
                start_idx = next_start
            else:
                # 没有收集任何行，终止循环防止死循环
                break

        return chunks

