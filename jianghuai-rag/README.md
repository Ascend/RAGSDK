# Jianghuai RAG 快速启动

在可联网、已安装 Git 和 Docker 的 Linux ARM64 服务器上运行以下命令。将最后一行的示例 IP 换成浏览器可达的服务器 IP。

```bash
git clone -b jianghuai --single-branch https://gitcode.com/wangyongjun/RAGSDK.git
cd RAGSDK
RAG_HOST=192.0.2.10 bash jianghuai-rag/start.sh
```

脚本通过本目录的 Dockerfile 构建当前检出的代码，安装依赖并启动后端和网页。打开终端打印的页面地址（默认端口 8821），点击「测试后端连接」（默认端口 8820）。在网页分别填入现场的向量、重排和问答模型接口。默认数据目录为仓库内的 `jianghuai-rag/runtime/`。
