FROM quay.io/ascend/vllm-ascend:v0.18.0rc1

RUN apt-get update 2>/dev/null; \
    apt-get install -y libgl1-mesa-glx 2>/dev/null || true; \
    rm -rf /var/lib/apt/lists/* 2>/dev/null || true

RUN pip3 install --no-cache-dir \
    doclayout_yolo \
    ultralytics \
    mineru_vl_utils==0.1.22 \
    mineru==2.7.6 \
    "numpy<2.0.0" \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    --trusted-host mirrors.aliyun.com

# 卸载 opencv-python（cv2/typing 遮蔽标准库 typing 导致循环导入），改用 headless 版
# --no-deps 防止 pip 拉高 numpy 版本；==4.11.0.86 满足 vllm-ascend 0.18.0rc1 的约束
RUN pip3 uninstall -y opencv-python 2>/dev/null || true; \
    pip3 install --no-cache-dir --no-deps "opencv-python-headless==4.11.0.86" \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    --trusted-host mirrors.aliyun.com; \
    pip3 install --force-reinstall --no-deps "numpy<2.0.0" \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    --trusted-host mirrors.aliyun.com

# vllm_adapt.patch 是为 v0.13.0 编写的，与 v0.18.0rc1 不兼容，已跳过
# v0.18.0rc1 自带 NPU 支持，无需该补丁
COPY patch/mineru_adapt.patch /tmp/mineru_adapt.patch

RUN MINERU_VL_UTILS_DIR=$(python3 -c "import mineru_vl_utils, os; print(os.path.dirname(mineru_vl_utils.__file__))") && \
    cd "${MINERU_VL_UTILS_DIR}" && \
    patch -p0 < /tmp/mineru_adapt.patch || echo "WARNING: mineru_adapt.patch failed, continuing..."; \
    rm -f /tmp/mineru_adapt.patch
