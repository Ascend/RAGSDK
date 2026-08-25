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
from typing import Iterator

import pandas as pd
import xlrd
from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from loguru import logger

from mx_rag.document.loader.base_loader import BaseLoader as mxBaseLoader
from mx_rag.utils import file_check

XLRD_EXTENSION = (".xls",)


class XlsLoader(BaseLoader, mxBaseLoader):
    def __init__(self, file_path: str):
        super().__init__(file_path)

    def lazy_load(self) -> Iterator[Document]:
        """
        :return: 逐个 sheet 读取 xls 表格，返回 Markdown 表格 Document
        """
        file_check.SecFileCheck(self.file_path, self.MAX_SIZE).check()
        file_format = xlrd.inspect_format(self.file_path)
        if not file_format or file_format != "xls":
            raise ValueError('file type is not xls')

        return self._load_xls()

    def clean_cell_content(self, text, keep_line_break=True):
        """
        清洗单元格内容，处理换行符、空白字符
        :param text: 原始单元格文本
        :param keep_line_break: True=保留单元格内换行（用<br>兼容Markdown）；False=把换行替换为空格合并成一行
        :return: 清洗后的文本
        """
        if text is None:
            return ""

        text = str(text).strip()
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        if keep_line_break:
            text = text.replace('\n', '<br>')
        else:
            text = text.replace('\n', ' ')

        text = re.sub(r'\t+', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    @staticmethod
    def _is_blank_row(row):
        return all(cell == "" for cell in row)

    def _load_xls_one_sheet(self, ws):
        """
        功能：读取一个 xls 表单的值，返回标准 Github 格式 Markdown 表格
        """
        if ws.nrows == 0 or ws.ncols == 0:
            logger.warning("invalid sheet, no data")
            return ""

        data = [["" for _ in range(ws.ncols)] for _ in range(ws.nrows)]

        for r in range(ws.nrows):
            for c in range(ws.ncols):
                cell_val = ws.cell_value(rowx=r, colx=c)
                data[r][c] = self.clean_cell_content(cell_val)

        for rlo, rhi, clo, chi in ws.merged_cells:
            fill_text = data[rlo][clo]
            for r_idx in range(rlo, rhi):
                for c_idx in range(clo, chi):
                    data[r_idx][c_idx] = fill_text

        data = [row for row in data if not self._is_blank_row(row)]
        if len(data) == 0:
            logger.warning("invalid sheet, no data")
            return ""

        df_raw = pd.DataFrame(data)

        header = df_raw.iloc[0].tolist()
        df_content = df_raw[1:].reset_index(drop=True)
        df_content.columns = header

        df_content = df_content.fillna("")
        md_table = df_content.to_markdown(index=False, tablefmt="github")

        return md_table

    def _load_xls(self):
        wb = None
        try:
            wb = xlrd.open_workbook(self.file_path, formatting_info=True)
            if wb.nsheets > self.MAX_PAGE_NUM:
                logger.error(f"file '{self.file_path}' sheets number more than limit")
                return
            for i in range(wb.nsheets):
                ws = wb.sheet_by_index(i)
                md_table = self._load_xls_one_sheet(ws)
                if not md_table:
                    logger.info(f"In file ['{self.file_path}'] sheet ['{ws.name}'] is empty")
                    continue
                yield Document(
                    page_content=md_table,
                    metadata={"source": self.file_path, "sheet": ws.name, "file_type": "xls"}
                )
        except xlrd.biffh.XLRDError as e:
            logger.error(f"Excel parsing error for file '{self.file_path}': {e}")
            return
        except IndexError as e:
            logger.error(f"Sheet index error in file '{self.file_path}': {str(e)}")
            return
        except Exception as e:
            logger.error(f"An error occurred while loading file '{self.file_path}': {e}")
            return
        finally:
            if wb:
                wb.release_resources()
                logger.info(f"file '{self.file_path}' Loading completed")
