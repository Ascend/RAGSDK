# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# RAGSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import argparse

from mx_rag.document.loader import MarkdownLoader
from mx_rag.document.splitter import MarkdownTextSplitter


def rag_demo_upload():
    parse = argparse.ArgumentParser()
    parse.add_argument(
        "--file_path",
        type=str,
        required=True,
        help="要上传的文件路径",
    )
    args = parse.parse_args()
    docs = MarkdownLoader(args.file_path).load_and_split(MarkdownTextSplitter(chunk_size=200, chunk_overlap=30))

    print(f"total docs:{len(docs)}")


if __name__ == "__main__":
    rag_demo_upload()
