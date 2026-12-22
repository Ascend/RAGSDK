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
"""

import asyncio
from typing import Callable, List, Optional

from loguru import logger
from tqdm import tqdm

from mx_rag.graphrag.multimodal.multimodal_config import MultimodalConfig
from mx_rag.graphrag.multimodal.openai_embedding import OpenAIEmbedding
from mx_rag.llm import Img2TextLLM
from mx_rag.utils import ClientParam


class VLMInferenceEngine:
    """VLM 推理引擎：服务化（Img2TextLLM）与本地加载双模式，统一返回 ``List[str]``。"""

    def __init__(self, config: MultimodalConfig,
                 on_item_complete: Optional[Callable[[], None]] = None):
        self._config = config
        self._on_item_complete = on_item_complete
        self._K = min(config.num_workers_per_server, 64)
        self._timeout = config.timeout
        self._device = config.device
        self._use_service = False
        self._model = None
        self._processor = None
        # _SERVERS[round] = 该轮可用服务地址（按 _K 复制以做轮询负载均衡）
        self._SERVERS: List[List[str]] = []
        # _llm_pool[round] = 与 _SERVERS[round] 一一对应的 Img2TextLLM 客户端
        self._llm_pool: List[List[Img2TextLLM]] = []
        # 与网页配置保持一致，输出预算需为图片和提示词保留上下文空间。
        self._max_tokens = config.vlm_max_tokens
        self._temperature = config.vlm_temperature
        if config.vlm_servers:
            self._use_service = True
            self._init_service(config)
        elif config.vlm_model_path:
            self._load_model(config.vlm_model_path)

    # ── 服务模式初始化 ──
    def _init_service(self, config: MultimodalConfig):
        for idx, round_servers in enumerate(config.vlm_servers):
            replicated = list(round_servers) * self._K
            self._SERVERS.append(replicated)
            self._llm_pool.append([
                Img2TextLLM(
                    base_url=srv,
                    model_name=config.vlm_model_name,
                    client_param=ClientParam(use_http=True, timeout=self._timeout),
                    token=config.vlm_token,
                )
                for srv in replicated
            ])
        logger.info("VLM SERVERS: {}", str(self._SERVERS))

    # ── 本地模式加载（与 verifier._load_model 同构）──
    def _load_model(self, model_path: str):
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
            import torch
            logger.info("Loading VLM model from {} on device {}", model_path, self._device)
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path, trust_remote_code=True, torch_dtype=torch.float16
            )
            self._model.to(self._device)
            self._processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            logger.info("VLM model loaded successfully")
        except ImportError as e:
            raise RuntimeError(
                "transformers and torch are required for VLMInferenceEngine. "
                "Install them with: pip install transformers torch"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to load VLM model from {model_path}: {e}") from e

    def _notify_item(self) -> None:
        """每张图片完成后上报；回调异常不得影响图片描述结果。"""
        if self._on_item_complete is None:
            return
        try:
            self._on_item_complete()
        except Exception as exc:
            logger.warning("VLM progress callback failed: {}", exc)

    # ── 统一入口：双模式分发，返回 List[str] ──
    async def run(self, batch: list, idx: int = 0) -> List[str]:
        if self._use_service:
            return await self._infer_service(batch, idx)
        return await self._infer_local(batch, idx)

    # ── 服务分支：并发调用 Img2TextLLM.chat ──
    async def _infer_service(self, batch: list, idx: int) -> List[str]:
        if idx >= len(self._SERVERS) or not self._SERVERS[idx]:
            logger.error("No available VLM servers for round {}", idx)
            return [""] * len(batch)
        llm_list = self._llm_pool[idx]
        if not batch:
            return []

        # Probe one image first.  A text-only endpoint rejects image_url with
        # HTTP 400; probing prevents the same configuration error from being
        # multiplied across every image in the batch.
        first = await asyncio.to_thread(self._call_service, llm_list[0], batch[0][0], batch[0][1])
        if not isinstance(first, str) or not first.strip():
            logger.error(
                "VLM probe failed for round {}. Stop this batch; verify that the configured "
                "model is vision-capable and the endpoint accepts image_url content.", idx
            )
            return [""] * len(batch)
        self._notify_item()

        # 复制客户端仅用于轮询，并不会限制 asyncio.to_thread 的实际并发。
        # 等待配额不计入 HTTP 超时，避免大文档的图片在模型队列里超时。
        limit = asyncio.Semaphore(len(llm_list))
        async def infer_one(i, sample):
            async with limit:
                text = await asyncio.to_thread(
                    self._call_service, llm_list[i % len(llm_list)], sample[0], sample[1])
                self._notify_item()
                return text
        tasks = [infer_one(i, sample) for i, sample in enumerate(batch[1:], start=1)]
        responses = await asyncio.gather(*tasks) if tasks else []
        return [first] + [r if isinstance(r, str) else "" for r in responses]

    def _call_service(self, llm: Img2TextLLM, prompt: str, image_path: str) -> str:
        try:
            image_url = {"url": OpenAIEmbedding.encode_image_to_base64(image_path)}
            # 传入自定义 llm_config：提升 max_tokens 避免表格被截断，低温提高识别稳定性
            from mx_rag.llm.llm_parameter import LLMParameterConfig
            llm_config = LLMParameterConfig(
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
            return llm.chat(image_url=image_url, prompt=prompt, llm_config=llm_config)
        except Exception as e:
            logger.error("VLM service call failed for {}: {}", image_path, e)
            return ""

    # ── 本地分支：Qwen-VL 标准推理范式 ──
    async def _infer_local(self, batch: list, idx: int) -> List[str]:
        if self._model is None or self._processor is None:
            logger.error("VLM local model not loaded")
            return [""] * len(batch)
        results: List[str] = []
        for sample in tqdm(batch, desc=f"VLM local inference round {idx}"):
            text = await asyncio.to_thread(self._infer_one_local, sample[0], sample[1])
            results.append(text)
            self._notify_item()
        return results

    def _infer_one_local(self, prompt: str, image_path: str) -> str:
        try:
            import torch
            from PIL import Image
            image = Image.open(image_path).convert("RGB")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text], images=[image], return_tensors="pt"
            ).to(self._device)
            with torch.no_grad():
                output_ids = self._model.generate(**inputs, max_new_tokens=self._max_tokens)
            generated = output_ids[:, inputs.input_ids.shape[1]:]
            return self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        except Exception as e:
            logger.error("VLM local inference failed for {}: {}", image_path, e)
            return ""
