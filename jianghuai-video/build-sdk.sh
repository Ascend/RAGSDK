#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
cd /opt/jianghuai-video
git clone https://gitee.com/openeuler/libboundscheck.git boundscheck
git -C boundscheck checkout --detach d561fc71ebc298f79ae0ff244781a43651c70aef
make -C boundscheck -j4
mkdir -p /opt/jianghuai-video/lib
cp boundscheck/lib/libboundscheck.so /opt/jianghuai-video/lib/
ln -s libboundscheck.so /opt/jianghuai-video/lib/libsecurec.so
# The bundled FFmpeg uses Debian's SONAME for the same bzip2 1.0 ABI.
ln -s /usr/lib64/libbz2.so.1 /opt/jianghuai-video/lib/libbz2.so.1.0
cd sdk
curl --fail --location --retry 3 https://mindcluster.obs.cn-north-4.myhuaweicloud.com/opensource.tar.gz -o AccSDK/opensource.tar.gz
tar -xzf AccSDK/opensource.tar.gz -C AccSDK
# Compatibility fixes for the supplied local SDK on openEuler / GCC 12.
python - <<'PY'
from pathlib import Path
for name in ("AccSDK/CMakeLists.txt", "AccSDK/acc_data/src/cpp/CMakeLists.txt"):
    p = Path(name)
    p.write_text(p.read_text().replace("set(SECUREC_PATH /usr/local/Ascend/driver)", "set(SECUREC_PATH /opt/jianghuai-video/lib)"))
p = Path("AccSDK/CMakeLists.txt")
p.write_text(p.read_text().replace(" -s -pie)", " -s)"))
p = Path("AccSDK/source/utils/AudioUtils.cpp")
p.write_text("#include <functional>\n" + p.read_text())
p = Path("MultimodalSDK/source/mm/acc/wrapper/video_wrapper.py")
p.write_text(p.read_text().replace("_acc.video_decode(path_bytes, device_bytes, frame_indices, sample_num)", "_acc.video_decode(path_bytes, device_bytes, _acc.Uint32_tSet(sorted(frame_indices)), sample_num)"))
p = Path("AccSDK/build_script/build.sh")
p.write_text(p.read_text().replace(' -j ||', ' -j4 ||'))
p = Path("AccSDK/acc_data/buildscript/build_env.sh")
p.write_text(p.read_text().replace("export CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_CPUS}", "export CMAKE_BUILD_PARALLEL_LEVEL=4"))
PY
bash AccSDK/build_script/build_acc_data.sh
CMAKE_BUILD_PARALLEL_LEVEL=4 bash AccSDK/build_script/build.sh
cp -a AccSDK/output/_acc.so AccSDK/output/acc.py AccSDK/output/lib AccSDK/output/opensource MultimodalSDK/source/mm/acc/_impl/
export LD_LIBRARY_PATH=/opt/jianghuai-video/lib:$LD_LIBRARY_PATH
# Driver stubs are used only for the build-time import check.
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/aarch64-linux/devlib:$LD_LIBRARY_PATH
PYTHONPATH=MultimodalSDK:MultimodalSDK/source python -c "from openai import OpenAI; from mm import video_info, video_decode, KtsSegmenter; from service.long_video.app import create_app"
rm -rf ../boundscheck AccSDK/opensource.tar.gz
