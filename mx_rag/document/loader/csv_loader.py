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
import csv
from pathlib import Path
from typing import Iterator, List

from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from loguru import logger

from mx_rag.document.loader.base_loader import BaseLoader as mxBaseLoader
from mx_rag.utils import file_check
from mx_rag.utils.common import validate_params, STR_TYPE_CHECK_TIP_1024, MAX_ROW_NUM, MAX_COL_NUM

OPENPYXL_EXTENSION = (".csv",)


class CsvLoader(BaseLoader, mxBaseLoader):
    @validate_params(
        line_sep=dict(validator=lambda x: isinstance(x, str) and 0 < len(x) <= 1024, message=STR_TYPE_CHECK_TIP_1024)
    )
    def __init__(self, file_path: str):
        super().__init__(file_path)

    def lazy_load(self) -> Iterator[Document]:
        """
        ：返回：逐行读取表,返回 string list
        """
        suffix = Path(self.file_path).suffix
        if suffix not in OPENPYXL_EXTENSION:
            raise ValueError(f"file type is not csv, file_path: {self.file_path}")

        file_check.SecFileCheck(self.file_path, self.MAX_SIZE).check()

        return self._load_csv()

    def clean_cell_content(self, text: str, keep_line_break: bool = True) -> str:
        """
        清洗CSV单元格内容，处理换行/空白字符，保留原有格式
        :param text: 原始单元格文本
        :param keep_line_break: True=保留单元格内换行（用<br>兼容Markdown）；False=合并换行到单行
        :return: 清洗后的文本，完全保留原格式且兼容Markdown
        """
        if text is None:
            return ""

        # 统一转为字符串，处理数字/空值类型
        text = str(text)

        # 1. 统一所有换行格式为标准\n（兼容Windows \r\n、旧Mac \r）
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # 2. 按需求处理换行，完全保留原格式
        if keep_line_break:
            # 保留单元格内换行，替换为Markdown兼容的<br>，仅在单元格内换行，不破坏表格结构
            text = text.replace('\n', '<br>')
        else:
            # 把所有换行替换为空格，合并成单行，彻底避免换行导致的格式问题
            text = text.replace('\n', ' ')

        # 3. 保留原有的制表符/空格，仅处理首尾多余空白，避免无意义空字符
        text = text.strip()

        return text

    def csv_to_markdown(self,
            delimiter: str = ',',
            encoding: str = 'utf-8',
            keep_cell_line_break: bool = True
    ) -> str:
        """
        CSV文件转标准Github风格Markdown表格
        自动兼容utf-8/gbk编码
        """
        rows: List[List[str]] = []

        # 编码尝试优先级
        encodings_to_try = [encoding, "gbk", "gb2312", "cp1252"]
        file_handle = None

        for enc in encodings_to_try:
            try:
                file_handle = open(self.file_path, mode='r', encoding=enc, newline='')
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                raise e

        if file_handle is None:
            raise RuntimeError(f"文件编码识别失败！尝试编码 {encodings_to_try} 均无法打开")

        # 读取csv
        with file_handle:
            csv_reader = csv.reader(file_handle, delimiter=delimiter)
            for row in csv_reader:
                cleaned_row = [self.clean_cell_content(cell, keep_cell_line_break) for cell in row]
                rows.append(cleaned_row)

        # 过滤全空行
        valid_rows = []
        for row in rows:
            if any(cell.strip() != '' for cell in row):
                valid_rows.append(row)

        if len(valid_rows) == 0:
            logger.warning("invalid csv file")
            return ""

        header = valid_rows[0]
        content_rows = valid_rows[1:]

        # 手动构建markdown（无pandas依赖版本，避免额外库）
        def build_md_table(headers, data_rows):
            lines = []
            # 表头
            head_line = "| " + " | ".join(headers) + " |"
            sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
            lines.append(head_line)
            lines.append(sep_line)
            for r in data_rows:
                row_line = "| " + " | ".join(r) + " |"
                lines.append(row_line)
            return "\n".join(lines)

        md_table = build_md_table(header, content_rows)

        return md_table

    def _load_csv(self):
        try:
            md_table=self.csv_to_markdown()
            yield Document(page_content=md_table, metadata={"source": self.file_path, "file_type":"csv"})
        except Exception as e:
            logger.error(f"An error occurred while loading file '{self.file_path}': {e}")
            return
