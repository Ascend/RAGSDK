# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# RAGSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from loguru import logger
from pymilvus import MilvusClient


def main():
    milvus_url: str = "http://my-release-milvus.milvus:19530"
    milvus_client = MilvusClient(milvus_url)
    collection_names = milvus_client.list_collections()
    for collection_name in collection_names:
        milvus_client.drop_collection(collection_name)
        logger.info(f"collection '{collection_name}' dropped successfully")


if __name__ == "__main__":
    main()
