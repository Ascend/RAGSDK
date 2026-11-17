# Jianghuai RAG 快速启动

在可联网、已安装 Git 和 Docker 的 Linux ARM64 服务器上运行以下命令。将示例 IP 换成客户浏览器可达的服务器 IP，两个端口可按现场情况修改。

```bash
git clone -b jianghuai --single-branch https://gitcode.com/wangyongjun/RAGSDK.git
cd RAGSDK
export RAG_HOST=192.0.2.10  # 换成服务器 IP 或主机名
# API_PORT 为后端端口，WEB_PORT 为网页端口。可改成两个不同的空闲端口。
API_PORT=8820 WEB_PORT=8821 bash jianghuai-rag/start.sh
```

脚本通过本目录的 Dockerfile 构建当前检出的代码，安装依赖并启动后端和网页。打开终端打印的页面地址（默认端口 8821），点击「测试后端连接」（默认端口 8820）。在网页分别填入现场的向量、重排和问答模型接口。默认数据目录为仓库内的 `jianghuai-rag/runtime/`。
