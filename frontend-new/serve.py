#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态 RAG 前端静态服务（方案A · 生产运行入口）

用法（一行 python 命令启动新前端，端口默认 5052）：
    python3 serve.py                # 默认端口 5052
    python3 serve.py --port 8080    # 指定端口

说明：
    - 构建产物位于 dist/（先执行 npm run build 生成）。
    - 纯 Python 标准库实现，无第三方依赖，适配昇腾 910B 等任意环境。
    - 支持 SPA history 路由回退到 index.html。
    - 后端 FastAPI 默认在 8039（CORS 已放开），前端直连即可。
"""
import argparse
import http.server
import mimetypes
import os
import socketserver

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")


class SpaHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        # 允许跨域调用后端（后端已允许，这里也一并放开便于直连）
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        # 缓存策略：带内容哈希的静态资源可长缓存；index.html 必须 no-cache，
        # 避免浏览器缓存旧入口导致拿到旧版页面（旧逻辑会把单文件当 auto 直接入库）
        if self.path.startswith("/assets"):
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        else:
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def guess_type(self, path):
        mime, _ = mimetypes.guess_type(path)
        return mime or "application/octet-stream"

    def translate_path(self, path):
        # 防御路径穿越
        norm = http.server.SimpleHTTPRequestHandler.translate_path(self, path)
        real_root = os.path.realpath(ROOT)
        real_norm = os.path.realpath(norm)
        if not real_norm.startswith(real_root):
            return os.path.join(real_root, "index.html")
        return norm

    def send_head(self):
        # SPA 回退：未命中的路径返回 index.html
        if not self.path.startswith("/assets") and not self.path.startswith("/api"):
            full_path = self.translate_path(self.path)
            if not os.path.isfile(full_path):
                self.path = "/index.html"
        return super().send_head()


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    parser = argparse.ArgumentParser(description="Serve the built RAG frontend (SPA).")
    parser.add_argument("--port", type=int, default=5052, help="Listen port (default 5052)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    args = parser.parse_args()

    if not os.path.isdir(ROOT):
        print(f"[serve.py] 未找到构建产物目录: {ROOT}")
        print("[serve.py] 请先执行 `npm run build` 生成 dist/ 后再启动。")
        raise SystemExit(1)

    handler = SpaHandler
    httpd = ThreadedHTTPServer((args.host, args.port), handler)
    print(f"[serve.py] 多模态 RAG 前端已启动: http://{args.host}:{args.port}")
    print(f"[serve.py] 静态目录: {ROOT}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve.py] 已停止")
        httpd.shutdown()


if __name__ == "__main__":
    main()
