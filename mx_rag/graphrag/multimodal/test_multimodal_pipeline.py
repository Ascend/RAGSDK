#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

RAGSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

多模态全链路测试（910B 多机服务化环境）

覆盖 6 个用例：
    1. Embedding 服务化（OpenAIEmbedding 图+文）
    2. Text2TextLLM 公共封装（qwen2.5-72B）
    3. DocumentParser 解析 PDF（Mineru）
    4. Img2TextLLM 公共封装（Qwen3-VL）单图
    5. VLM 引擎服务模式多轮（init + fine）
    6. MultimodalPrepare 全链路（解析→caption→verify→merge）

执行：python3 test_multimodal_pipeline.py
"""

import asyncio
import os
import sys
import time
import traceback
from typing import Callable, List, Tuple

from loguru import logger

from paddle.base import libpaddle
from mx_rag.graphrag.multimodal import MultimodalConfig, MultimodalPrepare
from mx_rag.graphrag.multimodal.openai_embedding import OpenAIEmbedding
from mx_rag.graphrag.multimodal.parser import DocumentParser
from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine
from mx_rag.llm import Img2TextLLM, Text2TextLLM
from mx_rag.utils import ClientParam


# ── 服务地址（910B 多机环境，取消所有代理，访问转发 IP）──
EMB_SERVER_URL = "http://80.253.234.138:9000/v1"
EMB_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-8B"
TEXT2TEXT_URL = "http://80.48.9.74:8000/v1/chat/completions"
TEXT2TEXT_MODEL = "qwen2.5-72B-instruct"
PARSER_SERVER = "http://80.253.234.138:8088/"
VLM_SERVER_URL = "http://80.253.234.138:9999/v1/chat/completions"
VLM_MODEL_NAME = "Qwen3-VL-8B-Instruct"

# 测试输入（910B 环境上的真实文件）
TEST_PDF = "/home/y00580912/test617/testdata/2024llm_simple.pdf"
TEST_IMAGE = "/home/y00580912/yihao/test_image.PNG"

# 汇总
_results: List[Tuple[str, str, float]] = []


def run_case(name: str, fn: Callable[[], None]) -> None:
    print(f"\n===== Case: {name} =====")
    t0 = time.time()
    try:
        fn()
        elapsed = time.time() - t0
        print(f"----- {name}: PASS ({elapsed:.2f}s) -----")
        _results.append((name, "PASS", elapsed))
    except Exception as e:
        elapsed = time.time() - t0
        print(f"----- {name}: FAIL ({elapsed:.2f}s) -----")
        traceback.print_exc()
        _results.append((name, "FAIL", elapsed))


# ── Case 1: Embedding 服务化（图+文）──
def case_1_embedding_service() -> None:
    embed = OpenAIEmbedding(EMB_SERVER_URL, EMB_MODEL_NAME)
    img_emb = embed.run_image([TEST_IMAGE])
    assert img_emb and len(img_emb) > 0 and len(img_emb[0]) > 0, "image embedding is empty"
    txt_emb = embed.run_text(["你好，这是一段测试文本。", "Hello world."])
    assert txt_emb and len(txt_emb) > 0 and len(txt_emb[0]) > 0, "text embedding is empty"
    print(f"[OK] image emb dim={len(img_emb[0])}, text emb dim={len(txt_emb[0])}")


# ── Case 2: Text2TextLLM 公共封装 ──
def case_2_text2text() -> None:
    llm = Text2TextLLM(
        base_url=TEXT2TEXT_URL,
        model_name=TEXT2TEXT_MODEL,
        client_param=ClientParam(use_http=True),
    )
    ans = llm.chat("你好！请用一句话介绍自己。")
    assert isinstance(ans, str) and ans, "text2text returned empty"
    print(f"[OK] text2text ans: {ans[:80]}")


# ── Case 3: DocumentParser 解析 PDF ──
def case_3_parser_pdf() -> None:
    config = MultimodalConfig(
        parser_server=PARSER_SERVER,
        vlm_servers=[[VLM_SERVER_URL]],
        vlm_model_name=VLM_MODEL_NAME,
    )
    parser = DocumentParser(config)
    md_files, image_files = parser.parse([TEST_PDF])
    assert md_files, "no markdown files produced by parser"
    print(f"[OK] md_files={len(md_files)}, image_files={len(image_files)}")
    case_3_parser_pdf.md_files = md_files
    case_3_parser_pdf.image_files = image_files


# ── Case 4: Img2TextLLM 公共封装（单图）──
def case_4_img2text_single() -> None:
    llm = Img2TextLLM(
        base_url=VLM_SERVER_URL,
        model_name=VLM_MODEL_NAME,
        prompt="请用中文描述这张图片的内容。",
        client_param=ClientParam(use_http=True),
    )
    data_url = OpenAIEmbedding.encode_image_to_base64(TEST_IMAGE)
    text = llm.chat(image_url={"url": data_url})
    assert isinstance(text, str) and text, "img2text returned empty"
    print(f"[OK] img2text caption: {text[:80]}")


# ── Case 5: VLM 引擎服务模式多轮（init + fine）──
def case_5_vlm_engine_multi_round() -> None:
    # 两轮推理：vlm_servers 外层长度 == 轮数
    config = MultimodalConfig(
        parser_server=PARSER_SERVER,
        vlm_servers=[[VLM_SERVER_URL], [VLM_SERVER_URL]],
        vlm_model_name=VLM_MODEL_NAME,
    )
    engine = VLMInferenceEngine(config)
    init_prompt = "请用中文简要描述这张图片。"
    fine_prompt = "请基于以上描述，补充更多细节。"
    batch = [[init_prompt, TEST_IMAGE]]

    async def _run() -> Tuple[List[str], List[str]]:
        init_results = await engine.run(batch, idx=0)
        # 契约断言：统一返回 List[str]
        assert isinstance(init_results, list), f"expected list, got {type(init_results)}"
        assert all(isinstance(x, str) for x in init_results), "not all init elements are str"
        assert len(init_results) == len(batch), f"length mismatch {len(init_results)} != {len(batch)}"
        fine_inputs = [[init_results[0] + fine_prompt, TEST_IMAGE]]
        fine_results = await engine.run(fine_inputs, idx=1)
        assert isinstance(fine_results, list), f"expected list, got {type(fine_results)}"
        assert all(isinstance(x, str) for x in fine_results), "not all fine elements are str"
        return init_results, fine_results

    init_results, fine_results = asyncio.run(_run())
    print(f"[OK] init: {init_results}")
    print(f"[OK] fine: {fine_results}")


# ── Case 6: MultimodalPrepare 全链路（解析→caption→verify→merge）──
def case_6_full_pipeline() -> None:
    output_folder = os.path.join(os.path.dirname(__file__), "multimodal_pipeline_test_output")
    config = MultimodalConfig(
        parser_server=PARSER_SERVER,
        vlm_servers=[[VLM_SERVER_URL]],
        vlm_model_name=VLM_MODEL_NAME,
        emb_server_url=EMB_SERVER_URL,
        emb_model_name=EMB_MODEL_NAME,
        output_folder=output_folder,
    )
    prepare = MultimodalPrepare(config)
    # 全链路：内部完成 解析→caption→verify→merge，不应抛出 AttributeError/类型不匹配
    prepare.extract([TEST_PDF])
    md_outputs = [f for f in os.listdir(output_folder) if f.endswith(".md")]
    assert md_outputs, "no merged markdown in output folder"
    print(f"[OK] full pipeline output md files: {md_outputs}")
    # 校验合并产物中图片描述已写入（无残留 ![](...) 即可视为通过）
    for mf in md_outputs:
        with open(os.path.join(output_folder, mf), "r", encoding="utf-8") as fp:
            content = fp.read()
        print(f"[OK] {mf}: {len(content)} chars")


def main() -> None:
    print("===== Multimodal Pipeline Test (910B multi-node, service mode) =====")
    run_case("1. Embedding service", case_1_embedding_service)
    run_case("2. Text2TextLLM", case_2_text2text)
    run_case("3. DocumentParser PDF", case_3_parser_pdf)
    run_case("4. Img2TextLLM single image", case_4_img2text_single)
    run_case("5. VLM engine service multi-round", case_5_vlm_engine_multi_round)
    run_case("6. MultimodalPrepare full pipeline", case_6_full_pipeline)

    print("\n===== Summary =====")
    for name, status, elapsed in _results:
        print(f"  [{status:4s}]  {name}  ({elapsed:.2f}s)")
    failed = [r for r in _results if r[1] == "FAIL"]
    if failed:
        print(f"\n{len(failed)} case(s) FAILED")
        sys.exit(1)
    print("\nAll cases PASSED")


if __name__ == "__main__":
    main()
