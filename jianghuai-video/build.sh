#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
: "${SDK_DIR:?请将 SDK_DIR 设置为交付的本地 MultimodalSDK_825 目录}"
sdk=$(cd -- "$SDK_DIR" && pwd -P)
for required in AccSDK/CMakeLists.txt AccSDK/build_script/build.sh MultimodalSDK/source/mm/__init__.py MultimodalSDK/service/long_video/app.py; do
    [[ -f "$sdk/$required" ]] || { echo "SDK_DIR 缺少 $required，请使用包含 LV-Service 的完整源码目录" >&2; exit 1; }
done
image="jianghuai-video:$(git rev-parse --short=12 HEAD)"
context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT
mkdir -p "$context/jianghuai-video" "$context/MultimodalSDK_825"
cp jianghuai-video/{Dockerfile,requirements.txt,build-sdk.sh,serve.sh} "$context/jianghuai-video/"
# Copy working files, including private/uncommitted source. Leave the source directory untouched.
# Exclude only generated artifacts: the SDK is compiled afresh inside Docker.
tar -C "$sdk" --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='*.log' --exclude='*.tar.gz' --exclude='*.whl' \
    --exclude='./.venv' --exclude='./venv' \
    --exclude='./AccSDK/build' --exclude='./AccSDK/output' --exclude='./AccSDK/opensource' \
    --exclude='./AccSDK/acc_data/build' --exclude='./AccSDK/acc_data/output' \
    --exclude='./MultimodalSDK/build' --exclude='./MultimodalSDK/output' \
    --exclude='./MultimodalSDK/source/mm/acc/_impl/lib' \
    --exclude='./MultimodalSDK/source/mm/acc/_impl/opensource' \
    --exclude='./MultimodalSDK/source/mm/acc/_impl/_acc.so' \
    -cf - . | tar -xf - -C "$context/MultimodalSDK_825"
(cd "$context/MultimodalSDK_825" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$context/sdk-source.sha256"
echo "使用本地 SDK：$sdk"
docker build --network=host -f "$context/jianghuai-video/Dockerfile" -t "$image" "$context"
echo "构建完成：$image（本地源码校验清单位于镜像 /opt/jianghuai-video/sdk-source.sha256）"
