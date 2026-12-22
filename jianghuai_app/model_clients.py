"""模型客户端的配置解析、创建与多实例负载均衡。"""

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from langchain_core.embeddings import Embeddings
from loguru import logger

from mx_rag.embedding.service import TEIEmbedding
from mx_rag.llm import LLMParameterConfig, Text2TextLLM
from mx_rag.reranker.service import TEIReranker
from mx_rag.utils import ClientParam
from mx_rag.utils.common import MB

from .runtime import _config_manager, _get_global_token, _log_config_if_changed


def _resolve_tei_instances(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """按现有优先级解析并筛选 TEI 服务实例配置。"""
    # 优先使用非空实例列表，否则依次使用地址列表或单个地址。
    instances = config.get("instances") or [{
        "url": url,
        "model_name": config.get("model_name", ""),
        "token": config.get("token", ""),
    } for url in (config.get("urls") or ([config.get("url")] if config.get("url") else []))]
    # 仅筛选，不补写实例模型名；筛选为空时也不再回退到其他地址配置。
    return [
        item for item in instances
        if item.get("url") and (item.get("model_name") or config.get("model_name"))
    ]


class MultiTEIEmbedding(Embeddings):
    """多个 TEI embedding 服务的轻量负载均衡包装，保持 Embeddings 常用接口。"""

    def __init__(self, instances: List[Dict[str, str]], default_token: str):
        self.instances = [
            {
                "url": item["url"].rstrip("/"),
                "model_name": item.get("model_name", ""),
                "token": item.get("token") or default_token,
            }
            for item in instances
            if item.get("url")
        ]
        self._clients = [
            TEIEmbedding(
                url=item["url"],
                client_param=ClientParam(use_http=True, response_limit_size=10 * MB),
                token=item["token"],
                model_name=item["model_name"],
            )
            for item in self.instances
        ]
        self._rr_index = 0
        self._rr_lock = threading.Lock()

    def _next_client(self):
        with self._rr_lock:
            client = self._clients[self._rr_index % len(self._clients)]
            self._rr_index += 1
            return client

    def embed_query(self, text: str) -> List[float]:
        return self._next_client().embed_query(text)

    def embed_documents(self, texts: List[str], batch_size: int = 32,
                        on_batch_complete: Optional[Callable[[int, int, int], None]] = None,
                        ) -> List[List[float]]:
        """并发嵌入文本，并按实际完成的批次上报进度。

        on_batch_complete 的参数依次为 start_index（批次起始下标）、batch_len
        （本批次新增完成量，非累计值）和 total（文本总数）。多个 worker 会并发调用
        回调，调用方必须保证线程安全；回调异常只记录日志，不影响嵌入主流程。
        """
        if not texts:
            return []
        batches = [
            (start, texts[start:start + batch_size])
            for start in range(0, len(texts), batch_size)
        ]
        result = [None] * len(texts)
        task_queue = queue.Queue()
        for batch_info in batches:
            task_queue.put(batch_info)

        def _run_client(client_idx: int):
            client = self._clients[client_idx]
            while True:
                try:
                    start, batch = task_queue.get_nowait()
                except queue.Empty:
                    return
                logger.info(
                    "Embedding batch submitted: server={}, model={}, start={}, size={}",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                )
                batch_start = time.time()
                vectors = client.embed_documents(batch, batch_size=batch_size)
                if len(vectors) != len(batch):
                    raise ValueError(
                        f"embedding server {self.instances[client_idx]['url']} returned {len(vectors)} "
                        f"vectors for {len(batch)} texts"
                    )
                result[start:start + len(batch)] = vectors
                if on_batch_complete is not None:
                    try:
                        on_batch_complete(start, len(batch), len(texts))
                    except Exception as exc:
                        logger.warning("Embedding progress callback failed, embedding continues: {}", exc)
                logger.info(
                    "Embedding batch completed: server={}, model={}, start={}, size={}, elapsed={:.2f}s",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                    time.time() - batch_start,
                )
                task_queue.task_done()

        workers = min(len(self._clients), len(batches))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_client, idx) for idx in range(workers)]
            for future in futures:
                future.result()
        return result


class MultiTEIReranker:
    """多个 TEI reranker 服务的轻量负载均衡包装，失败时沿用空分数降级语义。"""

    def __init__(self, instances: List[Dict[str, str]], default_token: str):
        self.instances = [
            {
                "url": item["url"].rstrip("/"),
                "model_name": item.get("model_name", ""),
                "token": item.get("token") or default_token,
            }
            for item in instances
            if item.get("url")
        ]
        self._clients = [
            TEIReranker(
                url=item["url"],
                client_param=ClientParam(timeout=10, retries=0, use_http=True),
                token=item["token"],
                model_name=item["model_name"],
            )
            for item in self.instances
        ]
        self._rr_index = 0
        self._rr_lock = threading.Lock()

    def _next_client(self):
        with self._rr_lock:
            client = self._clients[self._rr_index % len(self._clients)]
            self._rr_index += 1
            return client

    def rerank(self, query: str, texts: List[str], batch_size: int = 32):
        if not texts:
            return []
        batches = [
            (start, texts[start:start + batch_size])
            for start in range(0, len(texts), batch_size)
        ]
        result = [0.0] * len(texts)
        task_queue = queue.Queue()
        for batch_info in batches:
            task_queue.put(batch_info)

        def _run_client(client_idx: int):
            client = self._clients[client_idx]
            while True:
                try:
                    start, batch = task_queue.get_nowait()
                except queue.Empty:
                    return
                logger.info(
                    "Reranker batch submitted: server={}, model={}, start={}, size={}",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                )
                batch_start = time.time()
                scores = client.rerank(query, batch, batch_size=batch_size)
                if len(scores) != len(batch):
                    raise ValueError(
                        f"reranker server {self.instances[client_idx]['url']} returned {len(scores)} "
                        f"scores for {len(batch)} texts"
                    )
                result[start:start + len(batch)] = [float(score) for score in scores]
                logger.info(
                    "Reranker batch completed: server={}, model={}, start={}, size={}, elapsed={:.2f}s",
                    self.instances[client_idx]["url"],
                    self.instances[client_idx]["model_name"],
                    start,
                    len(batch),
                    time.time() - batch_start,
                )
                task_queue.task_done()

        workers = min(len(self._clients), len(batches))
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_run_client, idx) for idx in range(workers)]
                for future in futures:
                    future.result()
        except Exception as e:
            logger.error(f"multi reranker failed, fallback to empty scores: {e}")
            return []
        return result


# 获取向量模型对象
def get_embedding():
    # 初始化embedding客户端对象
    emb_cfg = _config_manager.get_embedding_config()
    instances = _resolve_tei_instances(emb_cfg)
    _log_config_if_changed("Embedding 配置生效",
                           {"instances": [
                               {"url": item.get("url"), "model_name": item.get("model_name")}
                               for item in instances
                           ]})
    if not instances:
        raise ValueError("Embedding 服务未配置，请先在服务配置中填写 Embedding 服务URL和模型名称并保存")
    # response_limit_size 放大到上限 10MB：TEIEmbedding.embed_documents 默认 32 文本/批，
    # 高维 embedding 模型（如 Qwen3-VL-Embedding-2B，2048+ 维）单批响应 JSON 可达 1MB+，
    # 超过 ClientParam 默认 1MB 会触发 RequestUtils.post "content length exceed limit"，
    # 导致入库 embedding 失败（tei get response failed）。
    # 实测 32×2048 维 ≈ 1.3MB、32×8192 维 ≈ 5.2MB，10MB 上限可覆盖主流模型；
    # 检索场景 embed_query 单文本不受影响。
    default_token = emb_cfg.get("token") or _get_global_token()
    if len(instances) > 1:
        return MultiTEIEmbedding(instances=instances, default_token=default_token)
    instance = instances[0]
    return TEIEmbedding(url=instance["url"],
                        client_param=ClientParam(use_http=True, response_limit_size=10 * MB),
                        token=instance.get("token") or default_token,
                        model_name=instance.get("model_name") or emb_cfg["model_name"])


# 获取向量模型对象
def get_embedding_dim():
    # 初始化embedding客户端对象
    emb = get_embedding()
    return len(emb.embed_query("The capital of China is Beijing."))


# 获取排序模型对象
def get_reranker():
    # 初始化embedding客户端对象
    rerank_cfg = _config_manager.get_reranker_config()
    instances = _resolve_tei_instances(rerank_cfg)
    _log_config_if_changed("Reranker 配置生效",
                           {"instances": [
                               {"url": item.get("url"), "model_name": item.get("model_name")}
                               for item in instances
                           ]})
    default_token = rerank_cfg.get("token") or _get_global_token()
    if not instances:
        raise ValueError("Reranker 服务未配置，请先在服务配置中填写 Reranker 服务URL和模型名称并保存")
    if len(instances) > 1:
        return MultiTEIReranker(instances=instances, default_token=default_token)
    instance = instances[0]
    return TEIReranker(url=instance["url"], client_param=ClientParam(timeout=10, retries=0, use_http=True),
                        token=instance.get("token") or default_token,
                        model_name=instance.get("model_name") or rerank_cfg["model_name"])


def get_llms():
    """从配置管理器动态构建 LLM 实例列表，支持用户自定义多实例"""
    llms = []
    llm_configs = [
        cfg for cfg in _config_manager.get_llm_configs()
        if cfg.get("base_url") and cfg.get("model_name")
    ]
    # 打印实际生效的 LLM 配置，便于测试时确认「LLM 模型配置」面板已生效
    _log_config_if_changed("LLM 配置生效", [
        {"base_url": c.get("base_url"), "model_name": c.get("model_name"),
         "max_tokens": c.get("max_tokens"), "temperature": c.get("temperature"),
         "top_p": c.get("top_p"), "timeout": c.get("timeout")} for c in llm_configs
    ])
    if not llm_configs:
        raise ValueError("LLM 服务未配置，请先在服务配置中填写 LLM 服务URL和模型名称并保存")
    for llm_config in llm_configs:
        llm = Text2TextLLM(
            base_url=llm_config["base_url"],
            model_name=llm_config["model_name"],
            llm_config=LLMParameterConfig(
                max_tokens=llm_config["max_tokens"],
                temperature=llm_config["temperature"],
                top_p=llm_config["top_p"]
            ),
            client_param=ClientParam(timeout=llm_config["timeout"], use_http=True),
            token=llm_config.get("token") or _get_global_token()
        )
        llms.append(llm)
    return llms


def _get_query_llm() -> Optional[Text2TextLLM]:
    """获取检索问答专用 LLM（graph_query/normal_query/fusion_query 的回答生成）。

    配置了检索问答模型（query_llm.enabled=True 且 service_url/model_name 完整）时返回
    对应实例；未配置/参数不完整时返回 None，调用方回退到 pipeline.primary_llm，
    完全不影响原有流程。
    """
    qcfg = _config_manager.get_query_llm_config()
    # 打印实际生效的检索问答模型配置（变化时打印一次），便于测试时确认面板已生效
    _log_config_if_changed("检索问答模型配置生效", qcfg)
    if not qcfg.get("enabled", False):
        return None
    service_url = qcfg.get("service_url", "")
    model_name = qcfg.get("model_name", "")
    if not service_url or not model_name:
        logger.warning("检索问答模型已启用但 service_url/model_name 不完整，回退到默认 LLM")
        return None
    return Text2TextLLM(
        base_url=service_url,
        model_name=model_name,
        token=qcfg.get("token", "") or _get_global_token(),
        llm_config=LLMParameterConfig(
            max_tokens=int(qcfg.get("max_tokens", 1024)),
            temperature=float(qcfg.get("temperature", 0.01)),
        ),
        client_param=ClientParam(timeout=int(qcfg.get("timeout", 180)), use_http=True),
    )


def _query_llm_answer(prompt: str, fallback_llm: Text2TextLLM, max_retries: int = 3) -> str:
    """使用检索问答专用 LLM 生成回答；未配置时回退到默认 LLM（原流程）。

    两个 LLM 均可能返回空串（服务失败），按原逻辑重试。
    """
    query_llm = _get_query_llm()
    response = ""
    for attempt in range(1, max_retries + 1):
        if query_llm is not None:
            response = query_llm.chat(prompt)
        else:
            response = fallback_llm.chat(prompt)
        if response.strip():
            break
        logger.warning(f"Failed to get response, retry {attempt}")
    if response == "":
        logger.warning(f'No response from LLM after {max_retries} attempts.')
    return response
