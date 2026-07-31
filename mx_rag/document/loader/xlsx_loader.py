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
import re
from datetime import datetime, timedelta
from typing import Iterator

import pandas as pd
import xlrd
from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from loguru import logger
from openpyxl import load_workbook, Workbook
from openpyxl.cell import MergedCell

from mx_rag.document.loader.base_loader import BaseLoader as mxBaseLoader
from mx_rag.utils import file_check
from mx_rag.utils.common import validate_params, STR_TYPE_CHECK_TIP_1024, MAX_ROW_NUM, MAX_COL_NUM

OPENPYXL_EXTENSION = (".xlsx",)


class XlsxLoader(BaseLoader, mxBaseLoader):
    @validate_params(
        line_sep=dict(validator=lambda x: isinstance(x, str) and 0 < len(x) <= 1024, message=STR_TYPE_CHECK_TIP_1024)
    )
    def __init__(self, file_path: str):
        super().__init__(file_path)

    def lazy_load(self) -> Iterator[Document]:
        """
        ：返回：逐行读取表,返回 string list
        """
        file_check.SecFileCheck(self.file_path, self.MAX_SIZE).check()
        # 判断文件种类：支持 xlsx 与 xls 格式
        file_format = xlrd.inspect_format(self.file_path)
        if not file_format or file_format != "xlsx":
            raise ValueError('file type is not xlsx')

        if self._is_zip_bomb():
            raise ValueError(f"file is a risk of zip bombs")
        else:
            return self._load_xlsx()

    def clean_cell_content(self, text, keep_line_break=True):
        """
        清洗单元格内容，处理换行符、空白字符
        :param text: 原始单元格文本
        :param keep_line_break: True=保留单元格内换行（用<br>兼容Markdown）；False=把换行替换为空格合并成一行
        :return: 清洗后的文本
        """
        if text is None:
            return ""

        # 统一转为字符串，处理数字/空值
        text = str(text).strip()

        # 1. 处理换行符：统一所有换行格式为\n
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # 2. 按模式处理换行
        if keep_line_break:
            # 保留单元格内换行，替换为Markdown兼容的<br>标签（所有平台通用）
            text = text.replace('\n', '<br>')
        else:
            # 把所有换行替换为空格，合并成单行
            text = text.replace('\n', ' ')

        # 3. 处理制表符、连续多个空格，统一替换为单个空格
        text = re.sub(r'\t+', ' ', text)
        text = re.sub(r'\s+', ' ', text)

        # 4. 再次去除首尾空白，避免多余空字符
        text = text.strip()

        return text

    def _load_xlsx_one_sheet(self, ws):
        """
        功能：读取一个xlsx表单的值，每行值以title:value;title:value....的格式
        """
        max_row = ws.max_row
        max_col = ws.max_column

        # 初始化矩阵
        data = [["" for _ in range(max_col)] for _ in range(max_row)]

        # 1. 读取原始单元格内容
        for r in range(1, max_row + 1):
            for c in range(1, max_col + 1):
                cell_val = ws.cell(row=r, column=c).value
                # 先做基础清洗，避免空值/异常字符
                data[r - 1][c - 1] = self.clean_cell_content(cell_val)

        # 2. 处理合并单元格，平铺填充（填充后再次清洗，确保合并内容格式正确）
        for merged_range in ws.merged_cells.ranges:
            min_r = merged_range.min_row
            min_c = merged_range.min_col
            max_r = merged_range.max_row
            max_c = merged_range.max_col
            fill_text = data[min_r - 1][min_c - 1]

            for r_idx in range(min_r, max_r + 1):
                for c_idx in range(min_c, max_c + 1):
                    data[r_idx - 1][c_idx - 1] = fill_text

        # 3. 构建DataFrame，首行作为表头
        df_raw = pd.DataFrame(data)
        # 过滤全空的行，避免输出多余空行
        df_raw = df_raw.dropna(how='all').reset_index(drop=True)

        if len(df_raw) == 0:
            logger.warning("invalid sheet, no data")
            return ""

        header = df_raw.iloc[0].tolist()
        df_content = df_raw[1:].reset_index(drop=True)
        df_content.columns = header

        # 4. 最终空值清洗，输出标准Github格式Markdown
        df_content = df_content.fillna("")
        md_table = df_content.to_markdown(index=False, tablefmt="github")

        return md_table

    def _load_xlsx(self):
        wb = None
        try:
            wb = load_workbook(self.file_path, data_only=True, keep_links=False)
            if len(wb.sheetnames) > self.MAX_PAGE_NUM:
                logger.error(f"file '{self.file_path}' sheets number more than limit")
                return
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                md_table = self._load_xlsx_one_sheet(ws)
                if not md_table:
                    logger.info(f"In file ['{self.file_path}'] sheet ['{sheet_name}'] is empty")
                    continue
                yield Document(page_content=md_table, metadata={"source": self.file_path, "sheet": sheet_name, "file_type":"xlsx"})
        except KeyError as e:
            logger.error(f"Sheet not found in file '{self.file_path}': {str(e)}")
            return
        except Exception as e:
            logger.error(f"An error occurred while loading file '{self.file_path}': {e}")
            return
        finally:
            if wb:
                wb.close()
                logger.info(f"file '{self.file_path}' Loading completed")
