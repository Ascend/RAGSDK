#!/usr/bin/env bash
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --no-build ]]; then
  echo '用法：bash jianghuai-rag/start.sh [--no-build]' >&2
  exit 2
fi
cd -- "$(dirname -- "$0")/.."
image="jianghuai-rag:$(git rev-parse --short=12 HEAD)"
name=${RAG_NAME:-jianghuai-rag}
api=${API_PORT:-8820}
web=${WEB_PORT:-8821}
if [[ $(uname -m) != aarch64 && $(uname -m) != arm64 ]]; then echo '本包需要 Linux ARM64' >&2; exit 1; fi
if [[ $api == "$web" ]]; then echo '需要两个不同端口' >&2; exit 1; fi
for port in "$api" "$web"; do
  [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port<65536)) || { echo "无效端口 $port" >&2; exit 1; }
  if [[ -n $(ss -H -ltn "sport = :$port") ]]; then echo "端口 $port 已使用，选择其他端口" >&2; exit 1; fi
done
if docker container inspect "$name" >/dev/null 2>&1; then echo "同名容器已存在。继续使用已有部署请执行 docker start $name" >&2; exit 1; fi
if [[ ${1:-} == --no-build ]]; then
  if ! docker image inspect "$image" >/dev/null; then
    echo "请先构建当前提交的镜像 $image，或省略 --no-build 自动构建。" >&2
    exit 1
  fi
else
  docker build --network=host -f jianghuai-rag/Dockerfile -t "$image" .
fi
host=${RAG_HOST:-$(hostname -I | awk '{print $1}')}
: "${host:?请设置 RAG_HOST 为客户浏览器可达的宿主机地址}"
root=${DATA_ROOT:-$PWD/jianghuai-rag/runtime}
mkdir -p "$root"/{data,uploads,multimodal_output,mineru_results}
root=$(cd "$root" && pwd -P)
docker run -d --name "$name" --init --network host --restart unless-stopped \
  -e API_PORT="$api" -e WEB_PORT="$web" -e RAG_BACKEND_URL="http://$host:$api" \
  -v "$root/data:/opt/jianghuai/data" -v "$root/uploads:/opt/jianghuai/uploads" \
  -v "$root/multimodal_output:/opt/jianghuai/multimodal_output" \
  -v "$root/mineru_results:/opt/jianghuai/mineru_results" "$image"
for i in $(seq 1 120); do
  if docker exec "$name" python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$api/openapi.json',timeout=2); assert u.urlopen('http://127.0.0.1:$web/_stcore/health',timeout=2).read().strip()==b'ok'" >/dev/null 2>&1; then
    echo "页面 http://$host:$web   后端 http://$host:$api/docs"; exit 0
  fi
  sleep 2
done
docker logs --tail 40 "$name"; exit 1
