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
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Iterator

from pathlib import Path
import docx
from loguru import logger
from langchain_core.documents import Document
from langchain_community.document_loaders.base import BaseLoader

from mx_rag.document.loader.base_loader import BaseLoader as mxBaseLoader
from mx_rag.llm import Img2TextLLM
from mx_rag.utils.file_check import SecFileCheck
from mx_rag.utils.common import validate_params, BOOL_TYPE_CHECK_TIP


class DocxLoader(BaseLoader, mxBaseLoader):
    """Loading logic for loading documents from docx."""
    EXTENSION = (".docx",)

    @validate_params(
        vlm=dict(validator=lambda x: isinstance(x, Img2TextLLM) or x is None,
                 message="param must be instance of Img2TextLLM or None")
    )
    def __init__(self, file_path: str, vlm: Img2TextLLM = None):
        """Initialize with filepath and options."""
        super().__init__(file_path)
        self.vlm = vlm
        self.table_index = 0

    def _fallback_extract_text(self) -> str:
        """兜底解析：当 python-docx 因非标准 relationship type 失败时，
        直接从 ZIP 内的 XML 提取文本。

        适用于 Google Docs / LibreOffice 等生成的非标准 DOCX 文件。
        搜索策略：
          1. 优先 word/document.xml（标准路径）
          2. 搜索 word/ 下所有 .xml（排除辅助文件）
          3. 搜索 ZIP 内所有 .xml（兜底）
          4. 尝试读取 ZIP 内的 .txt 文件
        """
        try:
            with zipfile.ZipFile(self.file_path, "r") as zf:
                all_names = zf.namelist()
                logger.info(f"docx archive entries: {all_names}")

                # 辅助文件排除关键词
                auxiliary_keywords = ("theme", "settings", "font", "styles",
                                      "footnote", "endnote", "header", "footer",
                                      "numbering", "core", "app", "custom",
                                      "content_types", "rels")

                def _is_auxiliary(name_lower):
                    return any(kw in name_lower for kw in auxiliary_keywords)

                # 策略1：标准路径
                doc_xml_name = None
                if "word/document.xml" in all_names:
                    doc_xml_name = "word/document.xml"
                else:
                    # 策略2：word/ 下的 .xml（排除辅助文件）
                    for name in all_names:
                        name_lower = name.lower()
                        if (name.startswith("word/") and name_lower.endswith(".xml")
                                and not name_lower.endswith(".rels")
                                and not _is_auxiliary(name_lower)):
                            doc_xml_name = name
                            logger.info(f"found document XML at non-standard path: {name}")
                            break

                    # 策略3：ZIP 内任何 .xml（兜底，排除辅助文件）
                    if not doc_xml_name:
                        for name in all_names:
                            name_lower = name.lower()
                            if (name_lower.endswith(".xml")
                                    and not name_lower.endswith(".rels")
                                    and not _is_auxiliary(name_lower)):
                                doc_xml_name = name
                                logger.info(f"found document XML via global search: {name}")
                                break

                # 策略4：尝试 .txt 文件兜底
                if not doc_xml_name:
                    txt_files = [n for n in all_names if n.lower().endswith(".txt")]
                    if txt_files:
                        logger.info(f"no XML found, trying txt files: {txt_files}")
                        texts = []
                        for txt_name in txt_files:
                            try:
                                content = zf.read(txt_name).decode("utf-8", errors="replace")
                                if content.strip():
                                    texts.append(content)
                            except Exception:
                                continue
                        if texts:
                            return "\n\n".join(texts)
                    logger.error("no document XML or txt found in docx archive")
                    return ""

                xml_content = zf.read(doc_xml_name)

            root = ET.fromstring(xml_content)
            paragraphs = []
            # 提取所有命名空间下的 <w:t> 文本节点
            # Word 命名空间：http://schemas.openxmlformats.org/wordprocessingml/2006/main
            for t in root.iter():
                if t.text and t.text.strip():
                    tag_local = t.tag.split("}")[-1] if "}" in t.tag else t.tag
                    if tag_local == "t":
                        paragraphs.append(t.text)
            return "\n".join(paragraphs) if paragraphs else ""
        except Exception as e:
            logger.error(f"fallback docx text extraction also failed: {e}")
            return ""

    def lazy_load(self) -> Iterator[Document]:
        """Load documents."""
        self._is_document_valid()
        all_text, img_base64_list, image_summaries = [], [], []
        try:
            doc = docx.Document(self.file_path)
        except Exception as e:
            logger.warning(
                f"python-docx failed to open (likely non-standard DOCX): {e}, "
                f"falling back to zipfile XML extraction"
            )
            fallback_text = self._fallback_extract_text()
            if fallback_text.strip():
                yield Document(
                    page_content=fallback_text,
                    metadata={"source": os.path.basename(self.file_path), "type": "text"},
                )
            return

        for element in doc.element.body:
            if element.tag.endswith("tbl"):
                table_text = self._handle_table(doc.tables[self.table_index])
                self.table_index += 1
                all_text.append(table_text)
            elif element.tag.endswith("p"):
                if "pic:pic" in str(element.xml):
                    logger.debug("pic:pic set to empty str")
                    pic_texts = ""
                    all_text.extend(pic_texts)
                paragraph = docx.text.paragraph.Paragraph(element, doc)
                para_text = paragraph.text
                all_text.append(para_text)

        one_text = "\n\n".join([t for t in all_text])
        one_text and (yield Document(page_content=one_text,
                                     metadata={"source": os.path.basename(self.file_path), "type": "text"}))

        if self.vlm:
            for rel in doc.part.rels.values():
                if "image" in rel.target_ref:
                    image_part = rel.target_part
                    image_data = image_part.blob
                    img_base64, image_summary = self._interpret_image(image_data, self.vlm)
                    img_base64 and image_summary and (yield Document(page_content=image_summary,
                                                                     metadata={
                                                                         "source": os.path.basename(
                                                                             self.file_path),
                                                                         "image_base64": img_base64,
                                                                         "type": "image"}))

    def _handle_table(self, element):
        """docx.oxml.table.CT_Tbl"""

        logger.info(f"handle docx table {self.table_index}")
        rows = list(element.rows)
        headers = [cell.text for cell in rows[0].cells]
        data = [[cell.text.replace("\n", " ") for cell in row.cells] for row in rows[1:]]
        if not data:
            res = "；".join(headers)
        else:
            result = ["，".join([f"{x}: {y}" for x, y in zip(headers, subdata)]) for subdata in data]
            res = "；".join(result)
        return res + "。"

    def _is_document_valid(self):
        SecFileCheck(self.file_path, self.MAX_SIZE).check()
        if not self.file_path.endswith(DocxLoader.EXTENSION):
            raise TypeError(f"type '{Path(self.file_path).suffix}' is not support")
        if self._is_zip_bomb():
            raise ValueError(f"file is a risk of zip bombs")
        try:
            doc = docx.Document(self.file_path)
            word_count = 0
            for paragraph in doc.paragraphs:
                word_count += len(paragraph.text)
            if word_count > self.MAX_WORD_NUM:
                raise ValueError(f"too many words {word_count}")
        except Exception as e:
            # 非标准 DOCX（Google Docs / LibreOffice 生成）python-docx 可能无法打开
            # 跳过字数校验，lazy_load 中会走 _fallback_extract_text 兜底
            logger.warning(f"python-docx validation failed, will try fallback in lazy_load: {e}")
