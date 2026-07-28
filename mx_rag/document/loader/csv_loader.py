#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CSV Loader with encoding auto-detection.

自动尝试多种编码（utf-8 → gb18030 → latin-1），避免非 UTF-8 编码的 CSV 文件解析失败。
"""

import csv
import io
from typing import Iterator

from langchain_core.documents import Document
from langchain_community.document_loaders.csv_loader import CSVLoader as _BaseCSVLoader


# 尝试编码的优先级列表（覆盖 UTF-8、GBK/GB2312/GB18030、Windows-1252 等）
_CANDIDATE_ENCODINGS = ["utf-8", "gb18030", "latin-1"]


class CSVLoader(_BaseCSVLoader):
    """CSV Loader with automatic encoding detection.

    继承 langchain CSVLoader，在 lazy_load 中自动尝试多种编码。
    """

    def lazy_load(self) -> Iterator[Document]:
        # 读取原始字节，尝试不同编码
        with open(self.file_path, "rb") as f:
            raw_bytes = f.read()

        decoded_content = None
        used_encoding = None
        for enc in _CANDIDATE_ENCODINGS:
            try:
                decoded_content = raw_bytes.decode(enc)
                used_encoding = enc
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if decoded_content is None:
            # 所有编码都失败，用 utf-8 + errors='replace' 兜底
            decoded_content = raw_bytes.decode("utf-8", errors="replace")
            used_encoding = "utf-8 (with replacement)"

        csv_reader = csv.DictReader(io.StringIO(decoded_content))
        for i, row in enumerate(csv_reader):
            if row:
                content = "\n".join(f"{k}: {v}" for k, v in row.items())
                metadata = {"source": self.file_path, "row": i}
                yield Document(page_content=content, metadata=metadata)
