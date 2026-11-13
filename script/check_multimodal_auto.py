"""对已部署后端做只查询的多模态验收；不创建、上传入库或删除知识库数据。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_checks(client: httpx.Client, *, api_base: str, knowledge: str,
               image: Path, video: Path | None = None, text_query: str = "") -> dict:
    """媒体应已入库；报告只记结果摘要，不记录回答内容或凭证。"""
    cases = []

    def case(name, action):
        started = time.perf_counter()
        try:
            detail = action()
            cases.append({"name": name, "status": "passed", **(detail or {}),
                          "seconds": round(time.perf_counter() - started, 3)})
            return detail
        except httpx.HTTPError as exc:
            cases.append({"name": name, "status": "failed", "error": type(exc).__name__,
                          "seconds": round(time.perf_counter() - started, 3)})
        except (ValueError, KeyError, TypeError) as exc:
            cases.append({"name": name, "status": "failed", "error": str(exc),
                          "seconds": round(time.perf_counter() - started, 3)})
        return None

    def media(path, query="", *, legacy=False):
        data = {"knowledge_name": knowledge, "query": query, "top_k": "5", "score_threshold": "0.5"}
        if legacy:
            data["answer"] = "false"
        endpoint = "/multimodal_query" if legacy else "/multimodal_query_auto"
        with path.open("rb") as source:
            response = client.post(api_base + endpoint, data=data,
                                   files={"file": (path.name, source, "application/octet-stream")})
        require(response.status_code == 200, f"{endpoint} HTTP {response.status_code}")
        body = response.json()
        require(isinstance(body, dict) and isinstance(body.get("matches"), list), "媒体响应缺少 matches")
        return body

    def check_routes():
        response = client.get(api_base + "/openapi.json")
        require(response.status_code == 200, f"OpenAPI HTTP {response.status_code}")
        paths = response.json()["paths"]
        for endpoint in ["/multimodal_query_auto", "/multimodal_query", "/normal_query", "/graph_query", "/fusion_query"]:
            require("post" in paths.get(endpoint, {}), f"尚未部署接口 {endpoint}")
        return {"routes": 5}

    if case("deployed_routes", check_routes) is None:
        return {"status": "failed", "cases": cases}

    for label, path in [("image", image), ("video", video)]:
        if path is None:
            cases.append({"name": label, "status": "skipped", "reason": "未提供已入库查询视频"})
            continue
        baseline = {}

        def compare():
            old = media(path, legacy=True)
            require("intent" not in old, "旧接口响应被改动")
            require(not old.get("answer_markdown"), "旧接口 answer=false 未生效")
            current = media(path)
            require(current.get("intent") == "search_similar", "空 query 未自动相似检索")
            require(not current.get("answer_markdown"), "空 query 不应生成回答")
            require(current["matches"] == old["matches"], "新旧视觉召回结果或排名不同")
            require(bool(current["matches"]), "已入库测试媒体没有召回结果")
            if label == "image":
                require(any(item.get("match_type") == "exact" and item.get("source_type") == "image"
                            for item in current["matches"]), "未命中相同图片，请确认查询图片已建立视觉索引")
            else:
                require(any(item.get("source_type") == "video" and item.get("segment_index") is not None
                            and isinstance(item.get("start_time"), (int, float))
                            and isinstance(item.get("end_time"), (int, float))
                            and 0 <= item["start_time"] < item["end_time"] for item in current["matches"]),
                        "未命中带有效时间范围的视频片段，请确认视频已建立视觉索引")
            baseline.update(current)
            return {"matches": len(current["matches"])}

        case(label + "_similarity_compatibility", compare)
        queries = [
            ("similar", "找相似图片或视频", "search_similar"),
            ("answer", "这个画面主要展示了什么？", "answer"),
            ("compare", "找相似素材并说明区别", "search_and_answer"),
            ("scope", "找与这个画面相反颜色的图片", "unsupported"),
        ]
        for suffix, query, expected in queries:
            def check_intent(query=query, expected=expected):
                result = media(path, query)
                require(result.get("intent") == expected, f"真实模型意图不符，预期 {expected}")
                if expected == "unsupported":
                    require(not result["matches"] and bool(result.get("answer_markdown")), "超范围请求没有说明限制")
                else:
                    require(bool(baseline), "相似检索基线未通过")
                    require(result["matches"] == baseline["matches"], "query 改变了原视觉召回结果")
                    require(bool(result.get("answer_markdown", "").strip()) == (expected != "search_similar"),
                            "自动回答开关不符合意图")
                return {"intent": expected, "matches": len(result["matches"])}
            case(label + "_intent_" + suffix, check_intent)

        if label == "image" and baseline:
            def check_asset():
                match = next(item for item in baseline["matches"]
                             if item.get("match_type") == "exact" and item.get("source_type") == "image")
                url = match.get("asset_url", "")
                require(url.startswith("/visual_asset/") and not urlsplit(url).netloc,
                        "素材地址不是受控视觉素材路径")
                digest = hashlib.sha256()
                with client.stream("GET", api_base + url) as response:
                    require(response.status_code == 200, f"素材访问 HTTP {response.status_code}")
                    for chunk in response.iter_bytes():
                        digest.update(chunk)
                require(digest.hexdigest() == hashlib.sha256(path.read_bytes()).hexdigest(), "返回的相同图片字节不一致")
                return {"sha256_equal": True}
            case("image_asset_bytes", check_asset)

    if text_query:
        for mode in ["normal_query", "graph_query", "fusion_query"]:
            def check_text(mode=mode):
                response = client.post(api_base + "/" + mode, json={
                    "knowledge_name": knowledge, "query": text_query,
                    "retrieval_setting": {"top_k": 5, "score_threshold": 0.5, "subgraph_depth": 3},
                })
                require(response.status_code == 200, f"{mode} HTTP {response.status_code}")
                body = response.json()
                require(isinstance(body, dict), "原检索响应不是对象")
                answer = body.get("answer_markdown") or body.get("answer") or ""
                require(isinstance(answer, str), "原检索回答不是文字")
                require(isinstance(body.get("sources"), list) and bool(body["sources"]), "原检索没有可用来源")
                require(bool(re.sub(r"\[\d+\]", "", answer).strip()), "原检索没有有效回答或仅返回引用编号")
                return {"sources": len(body["sources"]), "answer_chars": len(answer)}
            case("text_" + mode, check_text)
    else:
        cases.append({"name": "text_queries", "status": "skipped", "reason": "未提供知识库可回答的文字问题"})
    status = "failed" if any(item["status"] == "failed" for item in cases) else (
        "incomplete" if any(item["status"] == "skipped" for item in cases) else "passed")
    return {"status": status, "cases": cases,
            "manual_checks": ["完整页面展示及素材加载", "命中视频的播放与片段时间", "回答事实准确性及引用依据"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--knowledge", required=True)
    parser.add_argument("--image", type=Path, required=True, help="已入库的原始 JPEG/PNG 图片")
    parser.add_argument("--video", type=Path, help="已入库且不超过 30 秒、100 MiB 的原始查询视频")
    parser.add_argument("--text-query", default="", help="该测试知识库有资料可回答的问题")
    parser.add_argument("--timeout", type=float, default=420)
    parser.add_argument("--report", type=Path, default=Path(".cache/multimodal-live-report.json"))
    args = parser.parse_args()
    parsed = urlsplit(args.api_base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        parser.error("API 地址必须是无内嵌凭证、查询参数和片段的 HTTP(S) 地址")
    if not 0 < args.timeout <= 7200:
        parser.error("timeout 须为 0～7200 秒之间的有限正数")
    for path, suffixes, limit in [(args.image, {".jpg", ".jpeg", ".png"}, 50 * 1024 * 1024),
                                  (args.video, {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}, 100 * 1024 * 1024)]:
        if path is not None and (not path.is_file() or path.suffix.lower() not in suffixes or not 0 < path.stat().st_size <= limit):
            parser.error("查询文件不存在、格式不支持、为空或超过原字节上限")
    token = os.environ.get("RAGSDK_TEST_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=httpx.Timeout(args.timeout, connect=10), headers=headers) as client:
        report = run_checks(client, api_base=args.api_base.rstrip("/"), knowledge=args.knowledge,
                            image=args.image, video=args.video, text_query=args.text_query)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["status"] == "failed" else (2 if report["status"] == "incomplete" else 0)


if __name__ == "__main__":
    raise SystemExit(main())
