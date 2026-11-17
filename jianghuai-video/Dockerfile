ARG BASE_IMAGE=quay.nju.edu.cn/ascend/vllm-ascend@sha256:0d6671259d7193a1828e4428b1705d780a6834e4fe00c455bd0addfef410d621
FROM ${BASE_IMAGE}
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN dnf install -y swig ffmpeg git gcc gcc-c++ make patch && dnf clean all
ENV PYTHONPATH=""
WORKDIR /opt/jianghuai-video
ARG PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
COPY jianghuai-video/requirements.txt ./
RUN python3 -m venv /opt/video-python && /opt/video-python/bin/pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt && /opt/video-python/bin/pip check
ENV PATH=/opt/video-python/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0
ARG SDK_COMMIT=33a462235156476a2d8bd57bad2273ebb6c14553
RUN git clone --depth 1 -b tech_v26.2.0 https://gitcode.com/deepSeekya/MultimodalSDK_825.git sdk && cd sdk && git fetch --depth 1 origin "$SDK_COMMIT" && git checkout --detach "$SDK_COMMIT"
COPY jianghuai-video/build-sdk.sh ./
RUN bash build-sdk.sh
ENV PYTHONPATH=/opt/jianghuai-video/sdk/MultimodalSDK:/opt/jianghuai-video/sdk/MultimodalSDK/source
COPY jianghuai-video/serve.sh ./
ENTRYPOINT ["bash", "/opt/jianghuai-video/serve.sh"]
