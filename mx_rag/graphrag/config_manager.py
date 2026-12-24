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
import json
import os
import threading
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger


# ======================== 默认配置 (Default Configurations) ========================

# —— 应用基础配置 ——
DEFAULT_APP_CONFIG: Dict[str, Any] = {
    "token": "12345678",
    "opengauss": {
        "username": "",
        "password": "",
        "host": "",
        "port": "",
        "database": "",
    },
    "milvus": {
        "url": "./data/milvus.db",
    },
}

# —— LLM 模型默认配置（List[Dict]，支持多实例） ——
# token 留空时后端使用 app.token（与 query_llm 语义一致）
DEFAULT_LLM_CONFIGS: List[Dict[str, Any]] = [
]

# —— Reranker 默认配置 ——
# token 留空时后端使用 app.token
DEFAULT_RERANKER_CONFIG: Dict[str, Any] = {
    "url": "",
    "urls": [],
    "model_name": "",
    "token": "",
    "instances": [],
}

# —— Embedding 默认配置 ——
# token 留空时后端使用 app.token
DEFAULT_EMBEDDING_CONFIG: Dict[str, Any] = {
    "url": "",
    "urls": [],
    "model_name": "",
    "token": "",
    "instances": [],
    # 超长 chunk 的二次拆分上限（字符）；默认 0 表示关闭。
    # 仅在 embedding 输入上下文受限时主动配置，例如 450。
    "max_input_chars": 0,
}

# —— 多模态解析默认配置 ——
DEFAULT_MULTIMODAL_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "parser_server": "",
    "parser_servers": [],
    # vlm_servers: List[List[str]] — 外层=推理轮次，内层=该轮负载均衡地址
    "vlm_servers": [],
    "vlm_model_name": "",
    "vlm_max_tokens": 1024,
    "vlm_temperature": 0.1,
    "vlm_timeout": 300,
    "image_parser": "mineru",  # 内部配置：独立图片文件的解析引擎（mineru/vlm），仅后端使用，前端不暴露
    "output_folder": "./multimodal_output",
    "save_mineru_zip": True,
    "mineru_zip_dir": "./mineru_results",
    # MinerU 任务级总超时（秒）：单次 timeout 只约束一次 HTTP 请求，
    # 任务停在 running 时需要该上限兜底。默认值与 long_video.max_wait_sec 一致。
    "max_wait": 1800,
    "vlm_token": "",  # VLM 服务 token（留空不使用 Authorization 头；适配第三方 API 鉴权）
    # 独立视觉向量服务；不复用文本 Embedding，也不参与现有多模态解析。
    "visual_embedding_url": "",
    "visual_embedding_model_id": "",
    "visual_embedding_token": "",
    "visual_embedding_timeout": 60,
    "visual_embedding_protocol": "auto",
}

# —— 视频处理服务默认配置（List[Dict]，支持多实例并发） ——
# path_mapping 说明：ragsdk 侧上传目录 /home/data/files 与视频服务侧 /home/yym 必须是
# 同一共享存储，否则文件不会出现在视频服务侧，path_mapping 仅改写路径字符串无法搬运文件；
# 若两端路径一致，local_prefix 与 remote_prefix 设为相同值即可。
DEFAULT_VIDEO_CONFIGS: List[Dict[str, Any]] = [
]

# —— 长视频理解服务默认配置（KTS 语义分段，LV-Service 外部服务） ——
# 路由规则（集成 RFC v0.9 §4.1/§12.1-4）：仅当 service_url 已配置时长视频分支接管
# 全部视频格式处理；未配置时回退旧视频分支（废弃保留），不单设 enabled 开关。
# shared_root 为 RAG 与 LV-Service 的共享根目录（同机部署为本地目录，跨机为 NFS
# 挂载点），接口路径一律为相对其的相对路径；NAS 非硬依赖（模型服务 base64 传输）。
DEFAULT_LONG_VIDEO_CONFIG: Dict[str, Any] = {
    "service_url": "",
    "shared_root": "",
    "target_segment_duration": 25.0,
    "dedup_diff_threshold": 0.05,
    "max_frames_per_segment": 8,
    "poll_interval_sec": 5,
    "max_wait_sec": 1800,
    "describe_concurrency": 8,
    "graph_build_async": True,
    "fallback_to_legacy_video_service": False,
    "token": "",
}

# —— 音频解析服务默认配置（ASR 语音转写，OpenAI 兼容接口） ——
# 音频文件经 AudioLoader 切分为重叠片段后，批量调用 AudioTextLLM 转写，
# 转写结果落盘为 .md 后复用文档加载/切分/入库/图谱构建全流程。
# 注意：max_tokens 不可过大 —— Qwen3-ASR 服务的 max_model_len=8192，
# 请求校验「输入音频 tokens + max_tokens > 8192」会直接返回 400（vLLM BadRequestError）。
# 单批默认 5×10s 音频输入约 700 tokens，转写输出取 1024 足够（超出会被截断）。
DEFAULT_AUDIO_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "service_url": "",
    "model_name": "",
    "token": "",  # 留空时后端使用 app.token
    # 单次请求转写的音频片段数（每个片段默认 10s）
    "batch_size": 1,
    "segment_duration": 10.0,
    "overlap_duration": 2.0,
    # 单个音频允许切出的最大片段数；覆盖 24h 音频按 1s 切片产生的 86400 片
    "max_audio_chunks": 100000,
    "max_tokens": 1024,
    "temperature": 0.1,
    "timeout": 300,
}

# —— 文档切分默认配置 ——
# 通用文档组同时控制：txt/docx/pdf/pptx（未转 md 时）以及多模态转换生成的 md
# （pdf/pptx/docx/图片/音频转写稿）的切分参数；默认 chunk_size 200（原 50 过碎）
DEFAULT_CHUNK_CONFIG: Dict[str, Dict[str, Any]] = {
    "通用文档": {  # .docx / .txt / .pdf / .pptx / 多模态转换 md
        "chunk_size": 600,
        "chunk_overlap": 0,
        "separator": r"(?<=[.?!。！？])\s*",
        "is_separator_regex": True,
    },
    "Markdown": {  # .md
        "chunk_size": 600,
        "chunk_overlap": 50,
    },
    "CSV": {  # .csv / local Excel fallback
        "chunk_size": 500,
        "chunk_overlap": 0,
        "separator": "\n",
        "is_separator_regex": False,
    },
}

# —— 自定义 Prompt 默认值 ——
# extraction prompts 从 SDK 内置值读取（运行时动态加载）
# retrieval prompts 从 dify_graph_jianghuai.py 硬编码值读取（运行时动态加载）
# 此处定义为 None，由 ConfigManager 构造时注入实际默认值

QUERY_ENTITY_EXACT_PROMPT_DEFAULT = (
    "## 目标\n"
    "请从以下文本中提取所有重要实体信息，并严格遵守以下规则：\n\n"
    "## 要求\n"
    "1. 实体必须为名词，不能使用代词，尽量简洁，通常为中文词语，包含两个及以上中文字符；\n"
    "2. 如果存在多个实体，实体与实体之间用逗号隔开；\n"
    "## 待分析文本\n{query_text}\n"
)

TEXT_RAG_TEMPLATE_DEFAULT = (
    "You are an assistant for question-answering tasks.\n"
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know.\n"
    "Use three sentences maximum and keep the answer as concise and accurate as possible.\n"
    "Do NOT repeat the question or output any other words.\n"
    "Context: {context}\n"
    "Question: {question}\n"
    "Answer:"
)

DEFAULT_PROMPTS: Dict[str, Dict[str, str]] = {
    "extraction": {
        # 实际默认值在 _init_default_prompts() 中从 SDK 模块动态加载
        "entity_relation": "",
        "event_entity": "",
        "event_relation": "",
    },
    "retrieval": {
        "rag_template": TEXT_RAG_TEMPLATE_DEFAULT,
    },
}

_ALLOWED_PROMPT_FIELDS: Dict[str, set] = {
    "extraction": {"entity_relation", "event_entity", "event_relation"},
    "retrieval": {"rag_template"},
}

# —— 检索问答专用模型配置（可选，默认关闭） ——
# 启用并配置后，检索问答（graph_query/normal_query/fusion_query）的回答生成
# 使用该模型；未启用或参数不完整时回退到默认 LLM（pipeline.primary_llm），
# 完全不影响原有流程。token 为空时后端使用 app.token。
DEFAULT_QUERY_LLM_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "service_url": "",
    "model_name": "",
    "token": "",
    "max_tokens": 1024,
    "temperature": 0.01,
    "timeout": 180,
}

# ======================== 校验规则 ========================

_VALIDATORS: Dict[str, Any] = {
    "max_tokens": lambda v: isinstance(v, int) and 1 <= v <= 131072,
    "max_input_chars": lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 1000000,
    "temperature": lambda v: isinstance(v, (int, float)) and 0.0 <= v <= 2.0,
    "top_p": lambda v: isinstance(v, (int, float)) and 0.0 <= v <= 1.0,
    "timeout": lambda v: isinstance(v, (int, float)) and 1 <= v <= 7200,
    "base_url": lambda v: isinstance(v, str) and (v.startswith("http://") or v.startswith("https://")),
    "service_url": lambda v: isinstance(v, str) and (v.startswith("http://") or v.startswith("https://")),
    "model_name": lambda v: isinstance(v, str) and len(v.strip()) > 0,
    "chunk_size": lambda v: isinstance(v, int) and 1 <= v <= 100000,
    "chunk_overlap": lambda v: isinstance(v, int) and 0 <= v <= 100000,
    "base_timeout": lambda v: isinstance(v, (int, float)) and 1 <= v <= 7200,
    "segment_interval": lambda v: isinstance(v, (int, float)) and 1.0 <= v <= 600.0,
    "sample_fps": lambda v: isinstance(v, (int, float)) and 0.1 <= v <= 30.0,
    "max_retries": lambda v: isinstance(v, int) and 0 <= v <= 10,
    "merge_type": lambda v: v in ("replace", "append"),
    "batch_size": lambda v: isinstance(v, int) and 1 <= v <= 32,
    "max_audio_chunks": lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 1000000,
    "segment_duration": lambda v: isinstance(v, (int, float)) and 1.0 <= v <= 600.0,
    "overlap_duration": lambda v: isinstance(v, (int, float)) and 0.0 <= v <= 300.0,
    # token 允许为空串（留空使用全局 token），非空时仅限制长度
    "token": lambda v: isinstance(v, str) and len(v) <= 128,
}

# ======================== 服务 URL 规范化 ========================

# 各 section 的 URL 字段与默认补全路径（用户可只填 ip:port，剩余由代码拼接）
# default_path 为空表示该服务地址不含路径（如 MinerU / 视频服务，仅 host:port）
_NORMALIZE_RULES: Dict[str, Dict[str, str]] = {
    "llm": {"base_url": "/v1/chat/completions"},
    "query_llm": {"service_url": "/v1/chat/completions"},
    "audio": {"service_url": "/v1/chat/completions"},
    "reranker": {"url": "/v1/rerank", "urls": "/v1/rerank", "instances": "/v1/rerank"},
    "embedding": {"url": "/v1/embeddings", "urls": "/v1/embeddings", "instances": "/v1/embeddings"},
    "multimodal": {"parser_server": "", "parser_servers": "", "vlm_servers": "/v1/chat/completions"},
    "video": {"service_url": ""},
    "long_video": {"service_url": ""},
}


def normalize_service_url(raw: str, default_path: str = "") -> str:
    """将用户输入的 ip:port 形式补全为完整服务 URL。

    规则：
      - 未带 http(s):// 前缀时自动补 http://（如 "10.0.0.10:2025"）
      - 去除尾部斜杠
      - 仅 host:port（无路径部分）时追加 default_path（如 /v1/chat/completions）；
        已含路径的输入原样保留（兼容存量完整 URL 及自定义 /v1 端点配置）

    Examples:
      normalize_service_url("10.0.0.10:2025", "/v1/chat/completions")
        -> "http://10.0.0.10:2025/v1/chat/completions"
      normalize_service_url("http://10.0.0.10:9124/v1/rerank") -> 原样
      normalize_service_url("10.0.0.10:8382") -> "http://10.0.0.10:8382"
    """
    url = (raw or "").strip()
    if not url:
        return url
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "http://" + url
    url = url.rstrip("/")
    rest = url.split("://", 1)[1] if "://" in url else url
    if "/" not in rest and default_path:
        url = url + default_path
    return url


def _normalize_section_urls(section: str, data: Any) -> Any:
    """按 section 规则规范化 URL 字段（原地修改 data 并返回）。

    - llm/video 为 list：逐实例规范化；其余为 dict
    - multimodal.vlm_servers 为 List[List[str]]：逐地址规范化
    """
    rules = _NORMALIZE_RULES.get(section)
    if not rules:
        return data
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                for field, default_path in rules.items():
                    if field in item:
                        item[field] = normalize_service_url(item[field], default_path)
        return data
    if isinstance(data, dict):
        for field, default_path in rules.items():
            if field not in data:
                continue
            if field == "vlm_servers":
                data[field] = [
                    [normalize_service_url(addr, default_path) for addr in round_servers]
                    for round_servers in data[field]
                ]
            elif field in ("parser_servers", "urls"):
                if isinstance(data[field], list):
                    data[field] = [
                        normalize_service_url(addr, default_path)
                        for addr in data[field]
                    ]
            elif field == "instances":
                if isinstance(data[field], list):
                    for item in data[field]:
                        if isinstance(item, dict) and "url" in item:
                            item["url"] = normalize_service_url(item["url"], default_path)
            else:
                data[field] = normalize_service_url(data[field], default_path)
    return data

# ======================== ConfigManager 主类 ========================


class ConfigManager:
    """运行时配置持久化管理器。

    支持分 section 的 JSON 文件读写、默认值回退、多实例字段校验。
    所有配置修改通过 save() 持久化到磁盘，重启后自动加载。
    """

    def __init__(self, work_dir: str = "./data"):
        """初始化配置管理器。

        Args:
            work_dir: 工作目录（配置文件存储于 {work_dir}/ 下）
        """
        self._work_dir = os.path.abspath(work_dir)
        os.makedirs(self._work_dir, exist_ok=True)
        self._config_file = os.path.join(self._work_dir, "runtime_config.json")
        self._chunk_config_file = os.path.join(self._work_dir, "chunk_config.json")
        self._prompts_config_file = os.path.join(self._work_dir, "prompts_config.json")
        self._lock = threading.Lock()

        # 内存缓存
        self._runtime_cache: Optional[Dict[str, Any]] = None
        self._chunk_cache: Optional[Dict[str, Any]] = None
        self._prompts_cache: Optional[Dict[str, Any]] = None

        # 初始化 extraction prompt 默认值（从 SDK 延迟加载避免循环导入）
        self._init_default_prompts()

    # ======================== 初始化 ========================

    def _init_default_prompts(self):
        """从 SDK prompts 模块加载 extraction prompt 默认值。"""
        try:
            from mx_rag.graphrag.prompts.extract_graph import TRIPLE_INSTRUCTIONS_CN
            DEFAULT_PROMPTS["extraction"]["entity_relation"] = TRIPLE_INSTRUCTIONS_CN["entity_relation"]
            DEFAULT_PROMPTS["extraction"]["event_entity"] = TRIPLE_INSTRUCTIONS_CN["event_entity"]
            DEFAULT_PROMPTS["extraction"]["event_relation"] = TRIPLE_INSTRUCTIONS_CN["event_relation"]
        except ImportError:
            logger.warning("Cannot load extraction prompts from SDK, using empty defaults")
        except Exception as e:
            logger.warning(f"Failed to load extraction prompts: {e}")

    # ======================== 运行时配置 (LLM / Reranker / Embedding / Multimodal / Video) ========================

    def load_runtime_config(self) -> Dict[str, Any]:
        """加载运行时服务配置（LLM/Reranker/Embedding/Multimodal/Video）。

        读取 {work_dir}/runtime_config.json，缺失 section 自动回退默认值。
        结果会被缓存，直到下次 save 或 reset 刷新。
        """
        if self._runtime_cache is not None:
            return deepcopy(self._runtime_cache)

        config: Dict[str, Any] = {
            "app": deepcopy(DEFAULT_APP_CONFIG),
            "llm": deepcopy(DEFAULT_LLM_CONFIGS),
            "reranker": deepcopy(DEFAULT_RERANKER_CONFIG),
            "embedding": deepcopy(DEFAULT_EMBEDDING_CONFIG),
            "multimodal": deepcopy(DEFAULT_MULTIMODAL_CONFIG),
            "video": deepcopy(DEFAULT_VIDEO_CONFIGS),
            "audio": deepcopy(DEFAULT_AUDIO_CONFIG),
            "query_llm": deepcopy(DEFAULT_QUERY_LLM_CONFIG),
            "long_video": deepcopy(DEFAULT_LONG_VIDEO_CONFIG),
        }

        if os.path.exists(self._config_file):
            try:
                with open(self._config_file, "r", encoding="utf-8") as f:
                    user_config = json.load(f)
                self._deep_merge(config, user_config)
                logger.info(f"Loaded runtime config from {self._config_file}")
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to load runtime config, using defaults: {e}")

        mm = config.get("multimodal", {})
        if isinstance(mm, dict):
            # 多模态解析默认开启。旧配置中若持久化了 enabled=false，也不再继续关闭入口；
            # 服务未配置或解析失败时由上传流程 fallback 到普通解析。
            mm["enabled"] = True
            parser_servers = mm.get("parser_servers")
            if not parser_servers:
                parser_server = mm.get("parser_server")
                mm["parser_servers"] = [parser_server] if parser_server else []
            elif not mm.get("parser_server"):
                mm["parser_server"] = parser_servers[0]
        for section in ("embedding", "reranker"):
            service_cfg = config.get(section, {})
            if isinstance(service_cfg, dict):
                instances = service_cfg.get("instances")
                if not instances:
                    urls = service_cfg.get("urls") or ([service_cfg.get("url")] if service_cfg.get("url") else [])
                    service_cfg["instances"] = [
                        {
                            "url": url,
                            "model_name": service_cfg.get("model_name", ""),
                            "token": service_cfg.get("token", ""),
                        }
                        for url in urls
                        if url
                    ]
                urls = service_cfg.get("urls")
                if not urls:
                    service_cfg["urls"] = [
                        item.get("url")
                        for item in service_cfg.get("instances", [])
                        if isinstance(item, dict) and item.get("url")
                    ]
                elif not service_cfg.get("url"):
                    service_cfg["url"] = urls[0]
                if service_cfg.get("instances"):
                    first = service_cfg["instances"][0]
                    service_cfg["url"] = service_cfg.get("url") or first.get("url", "")
                    service_cfg["model_name"] = service_cfg.get("model_name") or first.get("model_name", "")
                    service_cfg["token"] = service_cfg.get("token", first.get("token", ""))

        self._runtime_cache = config
        return deepcopy(config)

    def save_runtime_config(self, section: str, data: Any) -> Dict[str, Any]:
        """保存运行时配置的指定 section，校验后写入磁盘。

        Args:
            section: 配置 section 名称（"llm" | "reranker" | "embedding" | "multimodal" | "video"）
            data: 该 section 的新配置数据

        Returns:
            更新后的完整运行时配置

        Raises:
            ValueError: 校验失败时抛出
        """
        with self._lock:
            current = self.load_runtime_config()
            current[section] = data
            if section == "multimodal" and isinstance(current[section], dict):
                current[section]["enabled"] = True

            # 服务 URL 规范化：用户只填 ip:port 时补全协议与路径（如 /v1/chat/completions）
            _normalize_section_urls(section, current[section])

            # 校验
            self._validate_runtime(current, section)

            # 写入磁盘
            with open(self._config_file, "w", encoding="utf-8") as f:
                json.dump(current, f, ensure_ascii=False, indent=2)

            self._runtime_cache = current
            logger.info(f"Runtime config section '{section}' saved to {self._config_file}")
            return deepcopy(current)

    def import_runtime_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """原子导入多段运行时配置：全量校验通过后才一次性落盘。

        与逐段调用 save_runtime_config 的区别：后者每存一段就写一次盘，
        中途某段校验失败时，前面的段已经生效，会留下「部分生效」的混合态。
        本方法先在内存副本上合并并校验全部段，任一失败则抛 ValueError，
        磁盘一个字节都不改 —— 用户看到的语义是「这次导入完全没生效」。

        Args:
            data: {section: section_config} 形式的待导入配置

        Returns:
            更新后的完整运行时配置

        Raises:
            ValueError: 任一段校验失败时抛出，消息带 section 名
        """
        with self._lock:
            candidate = self.load_runtime_config()

            # ① 在内存副本上合并全部待导入段（不碰磁盘、不碰 cache）
            merged_sections: List[str] = []
            for section, section_data in data.items():
                candidate[section] = deepcopy(section_data)
                if section == "multimodal" and isinstance(candidate[section], dict):
                    candidate[section]["enabled"] = True
                _normalize_section_urls(section, candidate[section])
                merged_sections.append(section)

            # ② 逐段校验；任一段失败直接抛出，磁盘保持原样
            for section in merged_sections:
                try:
                    self._validate_runtime(candidate, section)
                except ValueError as e:
                    raise ValueError(f"[{section}] {e}") from e

            # ③ 全部通过，一次性写盘
            with open(self._config_file, "w", encoding="utf-8") as f:
                json.dump(candidate, f, ensure_ascii=False, indent=2)

            self._runtime_cache = candidate
            logger.info(
                f"Runtime config atomically imported: sections={merged_sections}"
            )
            return deepcopy(candidate)

    def validate_runtime_config(self, data: Dict[str, Any]) -> List[str]:
        """预校验多段运行时配置（不落盘、不改 cache）。

        Returns:
            通过校验的 section 名列表

        Raises:
            ValueError: 任一段校验失败时抛出
        """
        with self._lock:
            candidate = self.load_runtime_config()
            merged: List[str] = []
            for section, section_data in data.items():
                candidate[section] = deepcopy(section_data)
                if section == "multimodal" and isinstance(candidate[section], dict):
                    candidate[section]["enabled"] = True
                _normalize_section_urls(section, candidate[section])
                merged.append(section)
            for section in merged:
                try:
                    self._validate_runtime(candidate, section)
                except ValueError as e:
                    raise ValueError(f"[{section}] {e}") from e
            return merged

    def reset_runtime_config(self, section: Optional[str] = None) -> Dict[str, Any]:
        """恢复运行时配置默认值。

        Args:
            section: 指定 section 恢复，None 表示全部恢复
        """
        with self._lock:
            defaults: Dict[str, Any] = {
                "app": deepcopy(DEFAULT_APP_CONFIG),
                "llm": deepcopy(DEFAULT_LLM_CONFIGS),
                "reranker": deepcopy(DEFAULT_RERANKER_CONFIG),
                "embedding": deepcopy(DEFAULT_EMBEDDING_CONFIG),
                "multimodal": deepcopy(DEFAULT_MULTIMODAL_CONFIG),
                "video": deepcopy(DEFAULT_VIDEO_CONFIGS),
                "audio": deepcopy(DEFAULT_AUDIO_CONFIG),
                "query_llm": deepcopy(DEFAULT_QUERY_LLM_CONFIG),
                "long_video": deepcopy(DEFAULT_LONG_VIDEO_CONFIG),
            }

            if section:
                if section not in defaults:
                    raise ValueError(f"Unknown config section: {section}")
                current = self.load_runtime_config()
                current[section] = defaults[section]
            else:
                current = defaults
                # 全部恢复：删除持久化文件
                if os.path.exists(self._config_file):
                    os.remove(self._config_file)

            if section and os.path.exists(self._config_file):
                with open(self._config_file, "w", encoding="utf-8") as f:
                    json.dump(current, f, ensure_ascii=False, indent=2)

            self._runtime_cache = current
            logger.info(f"Runtime config reset: section={section or 'all'}")
            return deepcopy(current)

    def _validate_runtime(self, config: Dict[str, Any], section: str):
        """校验运行时配置的指定 section。

        Raises:
            ValueError: 配置不合法时抛出，消息带索引位置
        """
        if section == "app":
            cfg = config.get("app", {})
            if not isinstance(cfg, dict):
                raise ValueError("app 必须为字典")
            if "token" in cfg and not _VALIDATORS["token"](cfg["token"]):
                raise ValueError("app.token 值不合法（长度≤128）")
            opengauss = cfg.get("opengauss", {})
            if not isinstance(opengauss, dict):
                raise ValueError("app.opengauss 必须为字典")
            opengauss_fields = ["username", "password", "host", "port", "database"]
            if any(opengauss.get(field) for field in opengauss_fields):
                for field in opengauss_fields:
                    if not isinstance(opengauss.get(field), str) or not opengauss.get(field):
                        raise ValueError(f"app.opengauss.{field} 值不合法: {opengauss.get(field)}")
            milvus = cfg.get("milvus", {})
            if not isinstance(milvus, dict) or not isinstance(milvus.get("url"), str) or not milvus.get("url"):
                raise ValueError(f"app.milvus.url 值不合法: {milvus.get('url') if isinstance(milvus, dict) else milvus}")

        elif section == "llm":
            llm_list = config.get("llm", [])
            if not isinstance(llm_list, list) or len(llm_list) < 1:
                raise ValueError("至少需要配置 1 个 LLM 服务实例")
            for idx, llm_cfg in enumerate(llm_list):
                if not isinstance(llm_cfg, dict):
                    raise ValueError(f"llm[{idx}] 格式不合法: 必须为字典")
                for field in ["base_url", "model_name", "max_tokens", "temperature", "top_p", "timeout"]:
                    if field not in llm_cfg:
                        raise ValueError(f"llm[{idx}] 缺少必要字段: {field}")
                    validator = _VALIDATORS.get(field)
                    if validator and not validator(llm_cfg[field]):
                        raise ValueError(f"llm[{idx}].{field} 值不合法: {llm_cfg[field]}")
                # token 为可选字段（存量配置可能缺失），存在时校验
                if "token" in llm_cfg and not _VALIDATORS["token"](llm_cfg["token"]):
                    raise ValueError(f"llm[{idx}].token 值不合法（长度≤128）")

        elif section == "reranker":
            cfg = config.get("reranker", {})
            for field in ["url", "model_name", "token"]:
                validator = _VALIDATORS.get(field, _VALIDATORS.get("base_url"))
                if validator and not validator(cfg.get(field, "")):
                    raise ValueError(f"reranker.{field} 值不合法: {cfg.get(field)}")
            instances = cfg.get("instances") or []
            if instances:
                if not isinstance(instances, list):
                    raise ValueError("reranker.instances 必须为列表")
                for idx, item in enumerate(instances):
                    if not isinstance(item, dict):
                        raise ValueError(f"reranker.instances[{idx}] 必须为字典")
                    if not _VALIDATORS["base_url"](item.get("url", "")):
                        raise ValueError(f"reranker.instances[{idx}].url 格式不合法: {item.get('url')}")
                    if not _VALIDATORS["model_name"](item.get("model_name", "")):
                        raise ValueError(f"reranker.instances[{idx}].model_name 值不合法: {item.get('model_name')}")
                    if "token" in item and not _VALIDATORS["token"](item.get("token", "")):
                        raise ValueError(f"reranker.instances[{idx}].token 值不合法（长度≤128）")
            urls = cfg.get("urls") or []
            if urls:
                if not isinstance(urls, list):
                    raise ValueError("reranker.urls 必须为列表")
                for addr_idx, addr in enumerate(urls):
                    if not _VALIDATORS["base_url"](addr):
                        raise ValueError(f"reranker.urls[{addr_idx}] 格式不合法: {addr}")
                if not cfg.get("url"):
                    cfg["url"] = urls[0]

        elif section == "embedding":
            cfg = config.get("embedding", {})
            for field in ["url", "model_name", "token"]:
                validator = _VALIDATORS.get(field, _VALIDATORS.get("base_url"))
                if validator and not validator(cfg.get(field, "")):
                    raise ValueError(f"embedding.{field} 值不合法: {cfg.get(field)}")
            if "max_input_chars" in cfg and not _VALIDATORS["max_input_chars"](cfg["max_input_chars"]):
                raise ValueError(f"embedding.max_input_chars 值不合法: {cfg['max_input_chars']}")
            instances = cfg.get("instances") or []
            if instances:
                if not isinstance(instances, list):
                    raise ValueError("embedding.instances 必须为列表")
                for idx, item in enumerate(instances):
                    if not isinstance(item, dict):
                        raise ValueError(f"embedding.instances[{idx}] 必须为字典")
                    if not _VALIDATORS["base_url"](item.get("url", "")):
                        raise ValueError(f"embedding.instances[{idx}].url 格式不合法: {item.get('url')}")
                    if not _VALIDATORS["model_name"](item.get("model_name", "")):
                        raise ValueError(f"embedding.instances[{idx}].model_name 值不合法: {item.get('model_name')}")
                    if "token" in item and not _VALIDATORS["token"](item.get("token", "")):
                        raise ValueError(f"embedding.instances[{idx}].token 值不合法（长度≤128）")
            urls = cfg.get("urls") or []
            if urls:
                if not isinstance(urls, list):
                    raise ValueError("embedding.urls 必须为列表")
                for addr_idx, addr in enumerate(urls):
                    if not _VALIDATORS["base_url"](addr):
                        raise ValueError(f"embedding.urls[{addr_idx}] 格式不合法: {addr}")
                if not cfg.get("url"):
                    cfg["url"] = urls[0]

        elif section == "multimodal":
            mm = config.get("multimodal", {})
            mm["enabled"] = True
            if not isinstance(mm.get("save_mineru_zip", True), bool):
                raise ValueError("multimodal.save_mineru_zip 必须为布尔值")
            zip_dir = mm.get("mineru_zip_dir", "./mineru_results")
            if not isinstance(zip_dir, str) or not zip_dir.strip() or "\x00" in zip_dir:
                raise ValueError("multimodal.mineru_zip_dir 必须为非空目录路径")
            parser_servers = mm.get("parser_servers") or []
            if parser_servers:
                if not isinstance(parser_servers, list):
                    raise ValueError("multimodal.parser_servers 必须为列表")
                for addr_idx, addr in enumerate(parser_servers):
                    if not _VALIDATORS["base_url"](addr):
                        raise ValueError(f"multimodal.parser_servers[{addr_idx}] 格式不合法: {addr}")
                if not mm.get("parser_server"):
                    mm["parser_server"] = parser_servers[0]
            if mm.get("parser_server") and not _VALIDATORS["base_url"](mm.get("parser_server", "")):
                raise ValueError(f"multimodal.parser_server 格式不合法: {mm.get('parser_server')}")
            # 校验 VLM servers
            vlm_servers = mm.get("vlm_servers", [])
            if vlm_servers:
                if not isinstance(vlm_servers, list):
                    raise ValueError("multimodal.vlm_servers 必须为列表")
                for round_idx, round_servers in enumerate(vlm_servers):
                    if not isinstance(round_servers, list) or len(round_servers) < 1:
                        raise ValueError(f"vlm_servers[{round_idx}] 每轮至少需要 1 个服务地址")
                    for addr_idx, addr in enumerate(round_servers):
                        if not isinstance(addr, str) or not (addr.startswith("http://") or addr.startswith("https://")):
                            raise ValueError(f"vlm_servers[{round_idx}][{addr_idx}] 格式不合法: {addr}")
            # 校验 VLM 参数
            for field, limit in [("vlm_max_tokens", 131072), ("vlm_temperature", 2.0), ("vlm_timeout", 7200)]:
                if field in mm:
                    val = mm[field]
                    vname = field.replace("vlm_", "")
                    validator = _VALIDATORS.get(vname)
                    if validator and not validator(val):
                        raise ValueError(f"multimodal.{field} 值不合法: {val}")
            # vlm_token 为可选字段，存在时校验（留空表示不使用 Authorization 头）
            if "vlm_token" in mm and not _VALIDATORS["token"](mm["vlm_token"]):
                raise ValueError("multimodal.vlm_token 值不合法（长度≤128）")
            visual_url = mm.get("visual_embedding_url", "")
            if visual_url and not _VALIDATORS["base_url"](visual_url):
                raise ValueError("multimodal.visual_embedding_url 格式不合法")
            visual_model = mm.get("visual_embedding_model_id", "")
            if (not isinstance(visual_model, str) or len(visual_model) > 256
                    or (visual_model and not visual_model.strip())):
                raise ValueError("multimodal.visual_embedding_model_id 值不合法")
            if not _VALIDATORS["token"](mm.get("visual_embedding_token", "")):
                raise ValueError("multimodal.visual_embedding_token 值不合法（长度≤128）")
            visual_timeout = mm.get("visual_embedding_timeout", 60)
            if isinstance(visual_timeout, bool) or not isinstance(visual_timeout, (int, float)) or not 1 <= visual_timeout <= 300:
                raise ValueError("multimodal.visual_embedding_timeout 须为 1～300 秒")
            visual_protocol = mm.get("visual_embedding_protocol", "auto")
            if visual_protocol not in ("auto", "vllm", "clip"):
                raise ValueError("multimodal.visual_embedding_protocol 值不合法（可选 auto/vllm/clip）")
            # MinerU 任务级总超时（秒）；只校验存在时的取值范围
            if "max_wait" in mm:
                max_wait = mm["max_wait"]
                if isinstance(max_wait, bool) or not isinstance(max_wait, int) or not 1 <= max_wait <= 86400:
                    raise ValueError("multimodal.max_wait 须为 1～86400 秒的整数")

        elif section == "video":
            video_list = config.get("video", [])
            if not isinstance(video_list, list):
                raise ValueError("video 必须为列表")
            for idx, vc in enumerate(video_list):
                if not isinstance(vc, dict):
                    raise ValueError(f"video[{idx}] 格式不合法: 必须为字典")
                validator = _VALIDATORS.get("service_url")
                if validator and not validator(vc.get("service_url", "")):
                    raise ValueError(f"video[{idx}].service_url 格式不合法: {vc.get('service_url')}")
                for field in ["base_timeout", "segment_interval", "sample_fps", "max_retries"]:
                    if field in vc:
                        v = _VALIDATORS.get(field)
                        if v and not v(vc[field]):
                            raise ValueError(f"video[{idx}].{field} 值不合法: {vc[field]}")

        elif section == "long_video":
            lv = config.get("long_video", {})
            if not isinstance(lv, dict):
                raise ValueError("long_video 必须为字典")
            service_url = lv.get("service_url", "")
            if service_url and not _VALIDATORS["service_url"](service_url):
                raise ValueError(f"long_video.service_url 格式不合法: {service_url}")
            if service_url:
                shared_root = lv.get("shared_root", "")
                if not isinstance(shared_root, str) or not shared_root:
                    raise ValueError("启用长视频链路时 long_video.shared_root 不能为空")
                if not os.path.isabs(shared_root):
                    raise ValueError(f"long_video.shared_root 须为绝对路径: {shared_root}")
            if not isinstance(lv.get("target_segment_duration", 25.0), (int, float)) or not (
                0 < lv.get("target_segment_duration", 25.0) <= 86400
            ):
                raise ValueError(f"long_video.target_segment_duration 值不合法: {lv.get('target_segment_duration')}")
            threshold = lv.get("dedup_diff_threshold", 0.05)
            if not isinstance(threshold, (int, float)) or not (0 <= threshold < 1.0):
                raise ValueError(f"long_video.dedup_diff_threshold 值不合法: {threshold}")
            max_frames = lv.get("max_frames_per_segment", 8)
            if not isinstance(max_frames, int) or not (1 <= max_frames <= 24):
                raise ValueError(f"long_video.max_frames_per_segment 值不合法: {max_frames}")
            for field, hi in [("poll_interval_sec", 3600), ("max_wait_sec", 86400)]:
                val = lv.get(field, 5)
                if not isinstance(val, (int, float)) or not (0 < val <= hi):
                    raise ValueError(f"long_video.{field} 值不合法: {val}")
            concurrency = lv.get("describe_concurrency", 8)
            if not isinstance(concurrency, int) or not (1 <= concurrency <= 64):
                raise ValueError(f"long_video.describe_concurrency 值不合法: {concurrency}")
            for field in ("graph_build_async", "fallback_to_legacy_video_service"):
                if not isinstance(lv.get(field, False), bool):
                    raise ValueError(f"long_video.{field} 必须为布尔值")
            if "token" in lv and not _VALIDATORS["token"](lv["token"]):
                raise ValueError("long_video.token 值不合法（长度≤128）")

        elif section == "audio":
            ac = config.get("audio", {})
            if not isinstance(ac, dict):
                raise ValueError("audio 必须为字典")
            if ac.get("enabled", False):
                for field in ["service_url", "model_name"]:
                    validator = _VALIDATORS.get(field, _VALIDATORS.get("base_url"))
                    if validator and not validator(ac.get(field, "")):
                        raise ValueError(f"audio.{field} 格式不合法: {ac.get(field)}")
            if "token" in ac and not _VALIDATORS["token"](ac.get("token", "")):
                raise ValueError(f"audio.token 格式不合法: {ac.get('token')}")
            for field in ["batch_size", "max_audio_chunks", "segment_duration", "overlap_duration", "max_tokens", "temperature", "timeout"]:
                if field in ac:
                    v = _VALIDATORS.get(field)
                    if v and not v(ac[field]):
                        raise ValueError(f"audio.{field} 值不合法: {ac[field]}")
            segment_duration = ac.get("segment_duration", DEFAULT_AUDIO_CONFIG["segment_duration"])
            overlap_duration = ac.get("overlap_duration", DEFAULT_AUDIO_CONFIG["overlap_duration"])
            if segment_duration <= 0:
                raise ValueError("audio.segment_duration 必须大于 0")
            if overlap_duration < 0 or overlap_duration >= segment_duration:
                raise ValueError("audio.overlap_duration 必须在 [0, segment_duration) 内")

        elif section == "query_llm":
            qc = config.get("query_llm", {})
            if not isinstance(qc, dict):
                raise ValueError("query_llm 必须为字典")
            # 未启用时允许空配置（走默认 LLM 流程）；启用后 service_url/model_name 必须合法
            if qc.get("enabled", False):
                for field in ["service_url", "model_name"]:
                    validator = _VALIDATORS.get(field, _VALIDATORS.get("base_url"))
                    if validator and not validator(qc.get(field, "")):
                        raise ValueError(f"query_llm.{field} 格式不合法: {qc.get(field)}")
            for field in ["max_tokens", "temperature", "timeout"]:
                if field in qc:
                    v = _VALIDATORS.get(field)
                    if v and not v(qc[field]):
                        raise ValueError(f"query_llm.{field} 值不合法: {qc[field]}")

    # ======================== 切分配置 ========================

    def load_chunk_config(self) -> Dict[str, Dict[str, Any]]:
        """加载文档切分参数配置。"""
        if self._chunk_cache is not None:
            return deepcopy(self._chunk_cache)

        config = deepcopy(DEFAULT_CHUNK_CONFIG)
        if os.path.exists(self._chunk_config_file):
            try:
                with open(self._chunk_config_file, "r", encoding="utf-8") as f:
                    user_config = json.load(f)
                self._deep_merge(config, user_config)
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to load chunk config: {e}")

        self._chunk_cache = config
        return deepcopy(config)

    def save_chunk_config(self, data: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """保存文档切分配置，校验后写入磁盘。"""
        with self._lock:
            self.validate_chunk_config(data)

            current = self.load_chunk_config()
            self._deep_merge(current, data)

            with open(self._chunk_config_file, "w", encoding="utf-8") as f:
                json.dump(current, f, ensure_ascii=False, indent=2)

            self._chunk_cache = current
            logger.info(f"Chunk config saved to {self._chunk_config_file}")
            return deepcopy(current)

    def validate_chunk_config(self, data: Dict[str, Dict[str, Any]]) -> None:
        """校验文档切分配置（不落盘）。

        Raises:
            ValueError: 校验失败时抛出
        """
        for group_name, params in data.items():
            if not isinstance(params, dict):
                raise ValueError(f"chunk_config.{group_name} 必须为字典")
            for field in ["chunk_size", "chunk_overlap"]:
                if field in params:
                    validator = _VALIDATORS.get(field)
                    if validator and not validator(params[field]):
                        raise ValueError(f"chunk_config.{group_name}.{field} 值不合法: {params[field]}")

        current = self.load_chunk_config()
        merged = deepcopy(current)
        self._deep_merge(merged, data)
        for group_name, params in merged.items():
            if params.get("chunk_overlap", 0) >= params.get("chunk_size", 1):
                raise ValueError(f"chunk_config.{group_name}: chunk_overlap 必须小于 chunk_size")

    def reset_chunk_config(self) -> Dict[str, Dict[str, Any]]:
        """恢复切分配置默认值。"""
        with self._lock:
            if os.path.exists(self._chunk_config_file):
                os.remove(self._chunk_config_file)
            self._chunk_cache = None
            logger.info("Chunk config reset to defaults")
            return self.load_chunk_config()

    # ======================== Prompt 配置 ========================

    def load_prompts(self) -> Dict[str, Dict[str, str]]:
        """加载自定义 Prompt 配置。"""
        if self._prompts_cache is not None:
            return deepcopy(self._prompts_cache)

        config = deepcopy(DEFAULT_PROMPTS)
        # 确保 extraction 默认值已加载
        if not config["extraction"].get("entity_relation"):
            self._init_default_prompts()
            config = deepcopy(DEFAULT_PROMPTS)

        if os.path.exists(self._prompts_config_file):
            try:
                with open(self._prompts_config_file, "r", encoding="utf-8") as f:
                    user_config = json.load(f)
                user_config = self._filter_prompts(user_config)
                self._deep_merge(config, user_config)
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to load prompts config: {e}")

        self._prompts_cache = config
        return deepcopy(config)

    def save_prompts(self, data: Dict[str, Dict[str, str]]) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
        """保存自定义 Prompt 配置，校验必要变量占位符。

        Returns:
            (更新后的配置, 警告列表): 警告列表列出缺失必要变量的字段
        """
        with self._lock:
            data = self._filter_prompts(data)
            warnings = self._validate_prompts(data)

            current = self.load_prompts()
            self._deep_merge(current, data)

            with open(self._prompts_config_file, "w", encoding="utf-8") as f:
                json.dump(current, f, ensure_ascii=False, indent=2)

            self._prompts_cache = current
            logger.info(f"Prompts config saved to {self._prompts_config_file}, warnings: {warnings}")
            return deepcopy(current), warnings

    def reset_prompts(self) -> Dict[str, Dict[str, str]]:
        """恢复 Prompt 默认值。"""
        with self._lock:
            if os.path.exists(self._prompts_config_file):
                os.remove(self._prompts_config_file)
            self._prompts_cache = None
            logger.info("Prompts config reset to defaults")
            return self.load_prompts()

    def validate_prompts(self, data: Dict[str, Dict[str, str]]) -> List[str]:
        """预校验自定义 Prompt（不落盘、不改 cache）。

        Returns:
            警告列表（缺少必要变量的项）
        """
        return self._validate_prompts(self._filter_prompts(data))

    def _validate_prompts(self, data: Dict[str, Dict[str, str]]) -> List[str]:
        """校验自定义 Prompt 包含必要变量占位符。

        Returns:
            警告列表（缺少必要变量的项）
        """
        required_vars = {
            "extraction.entity_relation": ["{text}"],
            "extraction.event_entity": ["{text}"],
            "extraction.event_relation": ["{text}"],
            "retrieval.rag_template": ["{context}", "{question}"],
        }

        warnings: List[str] = []
        for key, required in required_vars.items():
            section, field = key.split(".", 1)
            prompt_text = data.get(section, {}).get(field, "")
            if not prompt_text:
                continue  # 未提供该字段，使用默认值，不告警
            for var in required:
                if var not in prompt_text:
                    warnings.append(f"{key} 缺少必要变量 {var}，可能导致运行异常")
        return warnings

    @staticmethod
    def _filter_prompts(data: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
        """仅保留允许用户配置的 Prompt 字段，丢弃历史配置中的内部字段。"""
        if not isinstance(data, dict):
            return {}
        filtered: Dict[str, Dict[str, str]] = {}
        for section, allowed_fields in _ALLOWED_PROMPT_FIELDS.items():
            section_data = data.get(section, {})
            if not isinstance(section_data, dict):
                continue
            kept = {
                field: value
                for field, value in section_data.items()
                if field in allowed_fields and isinstance(value, str)
            }
            if kept:
                filtered[section] = kept
        return filtered

    # ======================== 便捷读取方法 ========================

    def get_llm_configs(self) -> List[Dict[str, Any]]:
        """获取 LLM 配置列表。"""
        return self.load_runtime_config()["llm"]

    def get_app_config(self) -> Dict[str, Any]:
        """获取应用基础配置。"""
        return self.load_runtime_config()["app"]

    def get_reranker_config(self) -> Dict[str, Any]:
        """获取 Reranker 配置。"""
        return self.load_runtime_config()["reranker"]

    def get_embedding_config(self) -> Dict[str, Any]:
        """获取 Embedding 配置。"""
        return self.load_runtime_config()["embedding"]

    def get_multimodal_config(self) -> Dict[str, Any]:
        """获取多模态解析配置。"""
        return self.load_runtime_config()["multimodal"]

    def get_video_configs(self) -> List[Dict[str, Any]]:
        """获取视频处理服务配置列表。"""
        return self.load_runtime_config()["video"]

    def get_long_video_config(self) -> Dict[str, Any]:
        """获取长视频理解服务配置（KTS 语义分段；service_url 未配置时长视频分支不接管）。"""
        return self.load_runtime_config()["long_video"]

    def get_audio_config(self) -> Dict[str, Any]:
        """获取音频解析服务配置（ASR 语音转写）。"""
        return self.load_runtime_config()["audio"]

    def get_query_llm_config(self) -> Dict[str, Any]:
        """获取检索问答专用模型配置（未启用时检索问答走默认 LLM）。"""
        return self.load_runtime_config()["query_llm"]

    # ======================== 通用工具方法 ========================

    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> None:
        """递归深度合并 override 到 base（原地修改 base）。"""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                ConfigManager._deep_merge(base[key], value)
            else:
                base[key] = value

    def clear_cache(self):
        """清空所有内存缓存，强制下次 load 从磁盘重新读取。"""
        self._runtime_cache = None
        self._chunk_cache = None
        self._prompts_cache = None
        logger.info("ConfigManager cache cleared")
