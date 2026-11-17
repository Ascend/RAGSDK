#!/usr/bin/env bash
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --no-build ]]; then
    echo '用法：bash jianghuai-video/start.sh [--no-build]' >&2
    exit 2
fi
cd -- "$(dirname -- "$0")/.."
name=${VIDEO_NAME:-lv-service-rh}
rag=${RAG_NAME:-jianghuai-rag}
port=${VIDEO_PORT:-8090}
image="jianghuai-video:$(git rev-parse --short=12 HEAD)"
: "${EMBED_URL:?请设置 EMBED_URL，例如 http://服务器IP:18080/v1}"
: "${EMBED_MODEL:?请设置 EMBED_MODEL，例如 Qwen3-VL-Embedding-2B}"
[[ $(uname -m) == aarch64 ]] || { echo '需要 Linux ARM64 昇腾运行环境' >&2; exit 1; }
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port < 65536)) || { echo '端口无效' >&2; exit 1; }
[[ $EMBED_URL == http://*/v1 || $EMBED_URL == https://*/v1 ]] || { echo 'EMBED_URL 应以 /v1 结尾' >&2; exit 1; }
if docker inspect "$name" >/dev/null 2>&1; then
    echo "容器 $name 已存在。继续使用已有部署请执行 docker start $name" >&2
    exit 1
fi
[[ -z $(ss -H -ltn "sport = :$port") ]] || { echo "端口 $port 已占用，请修改 VIDEO_PORT" >&2; exit 1; }
shared_root=/opt/jianghuai/uploads
host_share=$(docker inspect "$rag" --format '{{range .Mounts}}{{if eq .Destination "/opt/jianghuai/uploads"}}{{.Source}}{{end}}{{end}}')
[[ -d "$host_share" ]] || { echo "未找到 $rag 的上传目录，请先完成江淮 RAG 部署" >&2; exit 1; }
for device in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -c $device ]] || { echo "缺少昇腾设备节点 $device" >&2; exit 1; }
done
[[ -d /usr/local/Ascend/driver && -d /usr/local/dcmi ]] || { echo '缺少昇腾驱动目录' >&2; exit 1; }
if [[ ${1:-} == --no-build ]]; then
    docker image inspect "$image" >/dev/null
else
    docker build --network=host -f jianghuai-video/Dockerfile -t "$image" .
fi
docker run -d --name "$name" --init --network host --restart unless-stopped \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v "$host_share:$shared_root" \
    -e LONG_VIDEO_SHARED_ROOT="$shared_root" \
    -e LONG_VIDEO_EMBED_BASE_URL="$EMBED_URL" \
    -e LONG_VIDEO_EMBED_MODEL_NAME="$EMBED_MODEL" \
    -e LONG_VIDEO_EMBED_API_KEY \
    -e LONG_VIDEO_PORT="$port" \
    -e LONG_VIDEO_MAX_CONCURRENT_TASKS=2 "$image"
for attempt in $(seq 1 30); do
    if docker exec "$name" /opt/video-python/bin/python -c "import json,urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:$port/v1/long_video/health',timeout=8)); assert all(r['checks'].values())" >/dev/null 2>&1; then
        host=${RAG_HOST:-$(hostname -I | awk '{print $1}')}
        echo "视频服务 http://$host:$port"
        echo "共享根 $shared_root"
        echo '请在江淮网页的长视频理解配置中填写以上两项，测试连接后保存。'
        exit 0
    fi
    [[ $(docker inspect "$name" --format '{{.State.Running}}') == true ]] || break
    sleep 2
done
docker logs --tail 40 "$name"
echo "健康检查未通过，请检查图片向量接口、驱动与挂载。查看日志：docker logs $name" >&2
exit 1
