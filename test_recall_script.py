#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检索召回评测脚本

批量调用 graph_query / normal_query / fusion_query 三个检索接口，
对 docs/ai_question.xlsx 中的问题进行批量问答测试，
将 answer、chunks、retrieval QA latency 写回 xlsx 的 C/D/E 列。

使用方式:
    python test_recall_script.py                          # 默认参数
    python test_recall_script.py --api http://x.x.x.x:8039 --knowledge test
    python test_recall_script.py --mode graph_query       # 仅测试 graph_query
    python test_recall_script.py --start 1 --end 10      # 只测第 1-10 题

依赖: pip install openpyxl requests
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from openpyxl import load_workbook


# ===== 默认配置 =====
DEFAULT_API_BASE = "http://localhost:8039"
DEFAULT_KNOWLEDGE = "test"
DEFAULT_TOP_K = 5
DEFAULT_SCORE_THRESHOLD = 0.5
DEFAULT_SUBGRAPH_DEPTH = 3
DEFAULT_TIMEOUT = 1800  # 单次查询超时秒数；fusion 首次构建 triple embedding 可能很慢
DEFAULT_MAX_CONSECUTIVE_FAILURES = 10

# 三个接口对应的 sheet 名
SHEET_TO_ENDPOINT = {
    "graph_query": "/graph_query",
    "normal_query": "/normal_query",
    "fusion_query": "/fusion_query",
}

# xlsx 列索引（1-based）
COL_TYPE = 1        # A
COL_QUESTION = 2    # B
COL_ANSWER = 3      # C
COL_CHUNKS = 4      # D
COL_LATENCY = 5     # E


def call_query(api_base: str, endpoint: str, query: str, knowledge_name: str,
               top_k: int, score_threshold: float, subgraph_depth: int,
               timeout: int) -> dict:
    """调用单个检索接口，返回 {answer, chunks, latency_sec, error}"""
    url = f"{api_base.rstrip('/')}{endpoint}"
    payload = {
        "query": query,
        "knowledge_name": knowledge_name,
        "retrieval_setting": {
            "top_k": top_k,
            "score_threshold": score_threshold,
            "subgraph_depth": subgraph_depth,
        },
    }
    start_ts = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        latency = time.perf_counter() - start_ts
        if resp.status_code != 200:
            return {"answer": "", "chunks": [], "latency_sec": latency,
                    "error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
        data = resp.json()
        return {
            "answer": data.get("answer", ""),
            "chunks": data.get("chunks", []),
            "latency_sec": latency,
            "error": None,
        }
    except requests.exceptions.Timeout:
        return {"answer": "", "chunks": [], "latency_sec": time.perf_counter() - start_ts,
                "error": "timeout"}
    except requests.exceptions.ConnectionError as e:
        return {"answer": "", "chunks": [], "latency_sec": time.perf_counter() - start_ts,
                "error": f"connection_error: {e}"}
    except Exception as e:
        return {"answer": "", "chunks": [], "latency_sec": time.perf_counter() - start_ts,
                "error": str(e)}


def serialize_chunks(chunks) -> str:
    """将 chunks 序列化为可写入 xlsx 单元格的字符串。

    chunks 格式可能为 [[text, score], ...] 或 [{"text":..., "score":...}, ...]
    """
    if not chunks:
        return ""
    lines = []
    for i, item in enumerate(chunks, start=1):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text, score = item[0], item[1]
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content", "")
            score = item.get("score", 0)
        else:
            text, score = str(item), 0
        # 截断过长的 chunk 文本（避免单个单元格内容过长）
        text_str = str(text)
        if len(text_str) > 500:
            text_str = text_str[:500] + "..."
        try:
            score_str = f"{float(score):.4f}"
        except (TypeError, ValueError):
            score_str = str(score)
        lines.append(f"[{i}] (score={score_str}) {text_str}")
    return "\n".join(lines)


def test_sheet(wb, sheet_name: str, api_base: str, knowledge_name: str,
               top_k: int, score_threshold: float, subgraph_depth: int,
               timeout: int, start_row: int, end_row: int,
               max_consecutive_failures: int) -> dict:
    """测试单个 sheet（对应一个 query 接口）"""
    endpoint = SHEET_TO_ENDPOINT[sheet_name]
    ws = wb[sheet_name]
    total = ws.max_row
    # 限制测试范围
    actual_end = min(end_row if end_row > 0 else total, total)
    actual_start = max(start_row, 2)  # 跳过表头

    print(f"\n{'='*60}")
    print(f"开始测试 Sheet: {sheet_name}  接口: {endpoint}")
    print(f"问题行范围: {actual_start} - {actual_end}  (共 {actual_end - actual_start + 1} 题)")
    print(f"参数: top_k={top_k}, score_threshold={score_threshold}, subgraph_depth={subgraph_depth}")
    print(f"{'='*60}")

    success_count = 0
    fail_count = 0
    consecutive_failures = 0
    latencies = []

    for row_idx in range(actual_start, actual_end + 1):
        question = ws.cell(row_idx, COL_QUESTION).value
        if not question or not str(question).strip():
            print(f"  [{row_idx-1}/{actual_end-actual_start+1}] 跳过空问题")
            continue

        question = str(question).strip()
        question_preview = question[:50] + "..." if len(question) > 50 else question
        print(f"  [{row_idx-1}/{actual_end-actual_start+1}] Q: {question_preview}")

        result = call_query(api_base, endpoint, question, knowledge_name,
                            top_k, score_threshold, subgraph_depth, timeout)

        # 写入 xlsx
        ws.cell(row_idx, COL_ANSWER).value = result["answer"]
        ws.cell(row_idx, COL_CHUNKS).value = serialize_chunks(result["chunks"])
        ws.cell(row_idx, COL_LATENCY).value = round(result["latency_sec"], 3)

        if result["error"]:
            fail_count += 1
            consecutive_failures += 1
            print(f"      ❌ 失败: {result['error'][:100]}  ({result['latency_sec']:.2f}s)")
            if 0 < max_consecutive_failures <= consecutive_failures:
                print(f"      连续失败 {consecutive_failures} 次，跳过 {sheet_name} 剩余问题。")
                break
        else:
            success_count += 1
            consecutive_failures = 0
            latencies.append(result["latency_sec"])
            chunk_count = len(result["chunks"])
            print(f"      ✅ 成功  chunks={chunk_count}  latency={result['latency_sec']:.2f}s")

    stats = {
        "total": actual_end - actual_start + 1,
        "success": success_count,
        "fail": fail_count,
        "avg_latency": sum(latencies) / len(latencies) if latencies else 0,
        "max_latency": max(latencies) if latencies else 0,
        "min_latency": min(latencies) if latencies else 0,
    }
    print(f"\n  Sheet {sheet_name} 统计: 成功 {success_count}/{stats['total']}, "
          f"平均 {stats['avg_latency']:.2f}s, 最长 {stats['max_latency']:.2f}s, 最短 {stats['min_latency']:.2f}s")
    return stats


def main():
    parser = argparse.ArgumentParser(description="检索召回评测脚本")
    parser.add_argument("--api", default=DEFAULT_API_BASE,
                        help=f"后端 API 地址 (默认: {DEFAULT_API_BASE})")
    parser.add_argument("--knowledge", default=DEFAULT_KNOWLEDGE,
                        help=f"知识库名称 (默认: {DEFAULT_KNOWLEDGE})")
    parser.add_argument("--xlsx", default="docs/ai_question.xlsx",
                        help="xlsx 文件路径 (默认: docs/ai_question.xlsx)")
    parser.add_argument("--mode", choices=["graph_query", "normal_query", "fusion_query", "all"],
                        default="all", help="测试模式: 单个接口或全部 (默认: all)")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K,
                        help=f"top_k 召回数量 (默认: {DEFAULT_TOP_K})")
    parser.add_argument("--score_threshold", type=float, default=DEFAULT_SCORE_THRESHOLD,
                        help=f"score_threshold 分数阈值 (默认: {DEFAULT_SCORE_THRESHOLD})")
    parser.add_argument("--subgraph_depth", type=int, default=DEFAULT_SUBGRAPH_DEPTH,
                        help=f"subgraph_depth 子图深度 (默认: {DEFAULT_SUBGRAPH_DEPTH})")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"单次查询超时秒数 (默认: {DEFAULT_TIMEOUT})")
    parser.add_argument("--max_consecutive_failures", type=int, default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
                        help=("连续失败多少次后跳过当前 sheet；<=0 表示不跳过 "
                              f"(默认: {DEFAULT_MAX_CONSECUTIVE_FAILURES})"))
    parser.add_argument("--start", type=int, default=2,
                        help="起始行号 (1-based, 默认: 2, 即第一个问题)")
    parser.add_argument("--end", type=int, default=0,
                        help="结束行号 (1-based, 0=最后, 默认: 0)")
    args = parser.parse_args()

    xlsx_path = Path(args.xlsx)
    if not xlsx_path.exists():
        print(f"错误: xlsx 文件不存在: {xlsx_path}")
        sys.exit(1)

    print(f"配置:")
    print(f"  API: {args.api}")
    print(f"  知识库: {args.knowledge}")
    print(f"  xlsx: {xlsx_path.absolute()}")
    print(f"  模式: {args.mode}")
    print(f"  top_k={args.top_k}, score_threshold={args.score_threshold}, subgraph_depth={args.subgraph_depth}")
    print(f"  timeout={args.timeout}, max_consecutive_failures={args.max_consecutive_failures}")
    print(f"  行范围: {args.start} - {'最后' if args.end == 0 else args.end}")

    # 测试后端连通性
    try:
        r = requests.get(f"{args.api.rstrip('/')}/list_knowledge_bases",
                         json={"user_id": "test"}, timeout=10)
        if r.status_code != 200:
            print(f"警告: 后端连通性测试返回 HTTP {r.status_code}")
        else:
            print(f"后端连通性: OK")
    except Exception as e:
        print(f"错误: 无法连接后端 {args.api}: {e}")
        sys.exit(1)

    # 加载 xlsx
    wb = load_workbook(xlsx_path)
    print(f"xlsx Sheets: {wb.sheetnames}")

    # 确定要测试的 sheets
    if args.mode == "all":
        sheets_to_test = [s for s in wb.sheetnames if s in SHEET_TO_ENDPOINT]
    else:
        sheets_to_test = [args.mode] if args.mode in wb.sheetnames else []
        if not sheets_to_test:
            print(f"错误: xlsx 中不存在 sheet '{args.mode}'")
            sys.exit(1)

    # 逐 sheet 测试
    all_stats = {}
    for sheet_name in sheets_to_test:
        stats = test_sheet(
            wb, sheet_name, args.api, args.knowledge,
            args.top_k, args.score_threshold, args.subgraph_depth,
            args.timeout, args.start, args.end, args.max_consecutive_failures,
        )
        all_stats[sheet_name] = stats
        # 每个 sheet 测试完立即保存，避免中途崩溃丢失数据
        wb.save(xlsx_path)
        print(f"  ✅ 已保存 {sheet_name} 结果到 {xlsx_path}")

    # 最终保存
    wb.save(xlsx_path)

    # 汇总
    print(f"\n{'='*60}")
    print(f"测试完成汇总")
    print(f"{'='*60}")
    print(f"{'Sheet':<20} {'成功/总数':<15} {'平均(s)':<10} {'最长(s)':<10} {'最短(s)':<10}")
    print("-" * 65)
    for name, s in all_stats.items():
        print(f"{name:<20} {s['success']}/{s['total']:<15} {s['avg_latency']:<10.2f} "
              f"{s['max_latency']:<10.2f} {s['min_latency']:<10.2f}")
    print(f"\n结果已写入: {xlsx_path.absolute()}")


if __name__ == "__main__":
    main()
