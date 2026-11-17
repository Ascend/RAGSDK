#!/usr/bin/env bash
set -eo pipefail
# SDK accepts owner/group-readable files, but rejects world-readable files.
umask 027
source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=/opt/jianghuai-video/lib:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
exec /opt/video-python/bin/python -m service.long_video.main
