# Jianghuai RAG 快速启动

准备可联网的 Linux ARM64 服务器，安装 Git 和 Docker 并启动 Docker。以下命令在服务器的同一终端执行。

**1. 下载项目。** 在自选的可写目录执行：

```bash
git clone -b jianghuai --single-branch https://gitcode.com/wangyongjun/RAGSDK.git
cd RAGSDK
```

**2. 构建运行镜像。** Dockerfile 先在 Python 3.11 环境中安装系统组件和 Python 依赖，再把当前分支的应用代码复制到镜像内的 `/opt/jianghuai`。构建成功后继续。

```bash
image="jianghuai-rag:$(git rev-parse --short=12 HEAD)"
docker build --network=host -f jianghuai-rag/Dockerfile -t "$image" .
```

**3. 从刚构建的镜像启动服务。**

```bash
export RAG_HOST=192.0.2.10  # 换成客户电脑可访问的服务器 IP 或主机名
# API_PORT 是后端端口，WEB_PORT 是网页端口，可换成两个不同的空闲端口
API_PORT=8820 WEB_PORT=8821 bash jianghuai-rag/start.sh --no-build
```

**4. 确认服务可用。** 在客户电脑打开终端打印的页面地址，点击「测试后端连接」。按需配置向量、重排和问答接口。知识库数据默认保存在宿主机的 `RAGSDK/jianghuai-rag/runtime/`。

需要检查容器内的运行环境时，可执行 `docker exec -it jianghuai-rag bash`，在容器内执行 `pwd` 和 `python --version`，完成后输入 `exit` 返回宿主机。

原有的一步启动方式仍可使用。省略第 2 步并在第 3 步省略 `--no-build`，脚本会先构建再启动。
