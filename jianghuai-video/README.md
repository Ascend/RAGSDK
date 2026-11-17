# Jianghuai 视频服务快速启动

LV-Service 为江淮 RAG 提供视频分段和关键帧提取。以下命令在已经启动江淮 RAG 的 Linux ARM64 昇腾服务器上执行，Dockerfile 自动安装系统组件、Python 依赖，并编译交付的本地 MultimodalSDK。图片向量服务需提前启动，视频描述使用江淮 RAG 中配置的视觉模型。

## 下载源码

在自选的可写目录执行。已经按江淮 RAG 指南下载项目时，进入已有 RAGSDK 目录即可。

```bash
git clone -b jianghuai --single-branch https://gitcode.com/wangyongjun/RAGSDK.git
cd RAGSDK
```

## 准备本地 SDK 并构建环境

另向交付人员获取包含私人更新的 `MultimodalSDK_825` 完整源码目录，放到服务器上的自选目录。仅拉取 RAGSDK 不包含这份 SDK，不能用远端 SDK 的同名版本替代。

```bash
export SDK_DIR=/home/r50064658/MultimodalSDK_825  # 换成实际交付的本地 SDK 目录
bash jianghuai-video/build.sh
```

构建脚本把本地实际文件（包括未提交的源码修改）复制到临时构建目录，再调用 Dockerfile；不会修改原目录，也不会拉取远端 SDK。首次构建仍需联网下载公共基础镜像和依赖、编译 SDK。Python 依赖统一在 `jianghuai-video/requirements.txt` 中维护。构建成功后启动容器。

## 启动服务

```bash
export RAG_HOST=192.0.2.10  # 换成客户电脑可访问的本机 IP 或主机名
export EMBED_URL=http://192.0.2.10:18080/v1  # 换成支持图片的向量服务地址
export EMBED_MODEL=Qwen3-VL-Embedding-2B  # 换成接口公布的模型 ID
VIDEO_PORT=8090 bash jianghuai-video/start.sh --no-build  # 端口可换
```

脚本自动从 `jianghuai-rag` 容器读取上传目录，并挂载到视频容器的相同路径。RAG 容器改名时，在启动命令前加 `RAG_NAME=实际容器名`。视频容器默认名为 `lv-service-rh`，可通过 `VIDEO_NAME` 修改。向量服务需要鉴权时，启动前设置环境变量 `LONG_VIDEO_EMBED_API_KEY`。

## 接入江淮 RAG

打开江淮网页，在“多模态解析”中的“长视频理解（LV-Service）”填写启动脚本打印的视频服务地址，共享根填写 `/opt/jianghuai/uploads`。点击测试连接，确认 service、shared_root、embedding 全部通过后保存。

上传一份短视频，检查解析预览中的片段和关键帧，再确认入库。入库成功后，用视频内容提问并检查引用。视频描述所用的 VLM 地址及模型 ID 在江淮网页的多模态配置中设置。

查看日志用 `docker logs -f lv-service-rh`。停止用 `docker stop lv-service-rh`，再次启动用 `docker start lv-service-rh`。

SDK 源码更新后重新运行 `build.sh` 并重建视频容器；单独执行 `docker restart` 不会更新镜像中的 SDK。原 SDK 目录请作为后续维护与重新构建的源文件保留。
