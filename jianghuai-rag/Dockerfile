# Official Python 3.11 Bookworm, pinned by digest and fetched through a registry mirror.
ARG BASE_IMAGE=docker.m.daocloud.io/library/python@sha256:5887f265d8d44d8b4734d3658b21d668edf5aaf92e4945bc0c984afbfab105d3
FROM ${BASE_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
ARG DEBIAN_MIRROR=https://mirrors.ustc.edu.cn
RUN sed -i "s|http://deb.debian.org|$DEBIAN_MIRROR|g" /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends ffmpeg libpq-dev libgl1 libglib2.0-0 libmagic1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/jianghuai
COPY requirements.txt ./
COPY jianghuai-rag/requirements.txt jianghuai-rag/requirements.txt
ARG PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
RUN python -m pip install --no-cache-dir uv==0.9.11 && uv pip install --system --no-cache --index-url "$PIP_INDEX_URL" -r jianghuai-rag/requirements.txt && python -m pip check
ENV NLTK_DATA=/usr/local/share/nltk_data RAGSDK_WORK_DIR=/opt/jianghuai/data UPLOAD_FILE_DIR=/opt/jianghuai/uploads
COPY jianghuai-rag/nltk_data/ /usr/local/share/nltk_data/
COPY .streamlit/ .streamlit/
COPY mx_rag/ mx_rag/
COPY jianghuai_app/ jianghuai_app/
COPY web.py dify_graph_jianghuai.py LICENSE.md ./
RUN python -c "import nltk; from unstructured.partition.md import partition_md; nltk.pos_tag(['test']); assert partition_md(text='This is a test.'); from dify_graph_jianghuai import app"
COPY jianghuai-rag/serve.sh /opt/jianghuai/serve.sh
CMD ["bash","/opt/jianghuai/serve.sh"]
