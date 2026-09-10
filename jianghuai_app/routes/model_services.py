"""模型列表获取及各类模型服务连通性测试接口。"""

import asyncio
from http import HTTPStatus
from typing import Optional

import httpx
from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from mx_rag.embedding.service import TEIEmbedding
from mx_rag.graphrag.config_manager import normalize_service_url
from mx_rag.reranker.service import TEIReranker
from mx_rag.utils import ClientParam
from mx_rag.utils.common import MB

from ..model_checks import _test_llm_connection, _test_response
from ..runtime import _get_global_token


router = APIRouter()


class TestQueryLLMParam(BaseModel):
    """检索问答模型连通性测试参数（前端传当前输入框值，未保存也可测试）。"""
    service_url: str
    model_name: str
    token: Optional[str] = ""


class FetchModelsParam(BaseModel):
    """模型列表拉取参数。通过后端代理请求，确保与后端真实网络路径一致。"""
    service_url: str
    token: Optional[str] = ""


def _resolve_models_url(service_url: str) -> str:
    """从 OpenAI 兼容推理地址推导 /v1/models 地址。"""
    url = normalize_service_url(service_url, "")
    if not url:
        return ""
    url = url.rstrip("/")
    if url.endswith("/v1/models"):
        return url
    for seg in ("/chat/completions", "/embeddings", "/rerank", "/completions"):
        idx = url.find(seg)
        if idx != -1 and url[:idx].endswith("/v1"):
            return url[:idx] + "/models"
    if url.endswith("/v1"):
        return url + "/models"
    if "/v1/" in url:
        return url.split("/v1/", 1)[0] + "/v1/models"
    return url + "/v1/models"


@router.post("/fetch_models")
async def fetch_models(param: FetchModelsParam):
    """从后端侧拉取 OpenAI 兼容服务模型列表，避免前端机器网络不可达造成误判。"""
    models_url = _resolve_models_url(param.service_url)
    if not models_url:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST,
                            content={"success": False, "message": "请先填写服务URL", "models": []})
    headers = {}
    if param.token:
        headers["Authorization"] = f"Bearer {param.token}"
    try:
        logger.info(f"[fetch_models] request models_url={models_url}")
        resp = await asyncio.to_thread(httpx.get, models_url, headers=headers, timeout=8)
        if resp.status_code >= 300:
            return JSONResponse(content={
                "success": False,
                "message": f"模型列表拉取失败（HTTP {resp.status_code}）：{resp.text[:200]}",
                "models": [],
                "models_url": models_url,
            })
        data = resp.json()
        items = data.get("data", []) if isinstance(data, dict) else data
        names = []
        for item in items:
            if isinstance(item, dict):
                name = item.get("id") or item.get("model") or item.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(item, str):
                names.append(item)
        return JSONResponse(content={
            "success": bool(names),
            "message": f"拉取成功，共 {len(names)} 个模型" if names else "服务可达但未返回模型名称",
            "models": names,
            "models_url": models_url,
        })
    except httpx.TimeoutException:
        return JSONResponse(content={"success": False, "message": f"连接超时：{models_url}",
                                     "models": [], "models_url": models_url})
    except Exception as e:
        logger.error(f"fetch models failed: {e}")
        return JSONResponse(content={"success": False, "message": f"模型列表拉取失败: {str(e)[:200]}",
                                     "models": [], "models_url": models_url})


@router.post("/test_query_llm")
async def test_query_llm(param: TestQueryLLMParam):
    """测试检索问答模型服务连通性：用提供的 URL/模型名/token 发一个最小 chat 请求。

    与「测试后端连接」按钮定位一致：仅供前端在配置面板即时验证服务可达性，
    不影响任何入库/检索流程。成功返回 {"success": true}，失败返回 {"success": false, message}。
    注意：前端传当前输入框值（可能只填 ip:port），必须先规范化再发起请求，
    否则 RequestUtils 的 URL 校验（is_url_valid 要求 http(s):// 前缀）会直接失败。
    """
    try:
        if not param.service_url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        service_url = normalize_service_url(param.service_url, "/v1/chat/completions")
        logger.info(f"[test_query_llm] request service_url={service_url}, model={param.model_name}")
        return _test_llm_connection(service_url, param.model_name, param.token)
    except Exception as e:
        logger.error(f"test query llm failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestLlmParam(BaseModel):
    """LLM 服务连通性测试参数（前端传当前输入框值，未保存也可测试）。"""
    base_url: str
    model_name: str
    token: Optional[str] = ""


@router.post("/test_llm")
async def test_llm(param: TestLlmParam):
    """测试 LLM 服务连通性：用提供的 URL/模型名/token 发一个最小 chat 请求（同 /test_query_llm 模式）。"""
    try:
        if not param.base_url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        base_url = normalize_service_url(param.base_url, "/v1/chat/completions")
        logger.info(f"[test_llm] request base_url={base_url}, model={param.model_name}")
        return _test_llm_connection(base_url, param.model_name, param.token)
    except Exception as e:
        logger.error(f"test llm failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestRerankerParam(BaseModel):
    """Reranker 服务连通性测试参数。"""
    url: str
    model_name: str
    token: Optional[str] = ""


@router.post("/test_reranker")
async def test_reranker(param: TestRerankerParam):
    """测试 Reranker 服务连通性：最小 rerank 调用验证。"""
    try:
        if not param.url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        url = normalize_service_url(param.url, "/v1/rerank")
        logger.info(f"[test_reranker] request url={url}, model={param.model_name}")
        reranker = TEIReranker(url=url, client_param=ClientParam(timeout=3, retries=0, use_http=True),
                               token=param.token or _get_global_token(), model_name=param.model_name,
                               allow_legacy_fallback=False)
        scores = reranker.rerank("ping", ["ping"], batch_size=1)
        if len(scores) > 0:
            return _test_response(True, "连接成功，Reranker 服务正常（已重排 1 个文本）")
        return _test_response(False, f"服务可达但返回为空，请检查模型名称、token 与接口路径（实际请求: {url}）")
    except Exception as e:
        logger.error(f"test reranker failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestEmbeddingParam(BaseModel):
    """Embedding 服务连通性测试参数。"""
    url: str
    model_name: str
    token: Optional[str] = ""


@router.post("/test_embedding")
async def test_embedding(param: TestEmbeddingParam):
    """测试 Embedding 服务连通性：最小 embed_query 调用验证。"""
    try:
        if not param.url or not param.model_name:
            return _test_response(False, "请先填写服务URL与模型名称")
        url = normalize_service_url(param.url, "/v1/embeddings")
        logger.info(f"[test_embedding] request url={url}, model={param.model_name}")
        emb = TEIEmbedding(url=url, client_param=ClientParam(timeout=15, use_http=True,
                                                             response_limit_size=10 * MB),
                           token=param.token or _get_global_token(), model_name=param.model_name)
        vec = emb.embed_query("ping")
        if vec:
            return _test_response(True, f"连接成功，Embedding 服务正常（向量维度 {len(vec)}）")
        return _test_response(False, f"服务可达但返回为空，请检查模型名称、token 与接口路径（实际请求: {url}）")
    except Exception as e:
        logger.error(f"test embedding failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


async def _probe_openai_compatible(base_url: str, token: str, service_name: str) -> JSONResponse:
    """探测 OpenAI 兼容服务（GET /v1/models）：VLM / 音频 ASR 共用。

    vLLM 等 OpenAI 兼容服务均支持 /v1/models；无法携带音频/图片内容做最小真实调用，
    因此以模型列表探测验证「服务可达 + 模型列表可返回」，失败时给出具体原因。
    """
    url = normalize_service_url(base_url, "/v1/chat/completions")
    base = url.rsplit("/v1", 1)[0] if "/v1" in url else url
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = await asyncio.to_thread(httpx.get, f"{base}/v1/models", headers=headers, timeout=15)
        if resp.status_code < 300:
            data = resp.json()
            items = data.get("data", []) if isinstance(data, dict) else []
            names = []
            for it in items:
                if isinstance(it, dict):
                    n = it.get("id") or it.get("model") or it.get("name")
                    if n:
                        names.append(str(n))
            names_str = ", ".join(names[:5]) if names else "未返回模型列表"
            return _test_response(True, f"连接成功，{service_name} 服务可用"
                                        f"（HTTP {resp.status_code}，模型：{names_str}）")
        return _test_response(False, f"服务可达但返回错误（HTTP {resp.status_code}）：{resp.text[:200]}")
    except httpx.ConnectError:
        return _test_response(False, "无法连接到服务，请检查服务URL（ip:port）与网络连通性")
    except httpx.TimeoutException:
        return _test_response(False, "连接超时，请检查服务URL（ip:port）与网络连通性")
    except Exception as e:
        logger.error(f"probe openai compatible service failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestVlmParam(BaseModel):
    """VLM 服务连通性测试参数。"""
    service_url: str
    model_name: str
    token: Optional[str] = ""


@router.post("/test_vlm")
async def test_vlm(param: TestVlmParam):
    """测试 VLM 服务连通性：GET /v1/models 探测（vLLM OpenAI 兼容服务）。"""
    if not param.service_url or not param.model_name:
        return _test_response(False, "请先填写服务URL与模型名称")
    return await _probe_openai_compatible(param.service_url, param.token, "VLM")


class TestAudioParam(BaseModel):
    """音频解析（ASR）服务连通性测试参数。"""
    service_url: str
    model_name: str
    token: Optional[str] = ""


@router.post("/test_audio")
async def test_audio(param: TestAudioParam):
    """测试音频解析（ASR）服务连通性：GET /v1/models 探测。"""
    if not param.service_url or not param.model_name:
        return _test_response(False, "请先填写服务URL与模型名称")
    return await _probe_openai_compatible(param.service_url, param.token, "音频解析")


class TestLongVideoParam(BaseModel):
    """长视频理解服务（LV-Service）连通性测试参数。"""
    service_url: str
    token: Optional[str] = ""


@router.post("/test_long_video")
async def test_long_video(param: TestLongVideoParam):
    """测试长视频理解服务（LV-Service）连通性：GET /v1/long_video/health 聚合探测。

    LV-Service 健康检查聚合「服务自身 + 共享根写读回环 + embedding 服务」三项探测；
    HTTP 200 表示全部正常，503 表示降级（响应体含逐项检查结果），均如实透传给前端。
    """
    if not param.service_url:
        return _test_response(False, "请先填写服务URL")
    url = normalize_service_url(param.service_url, "").rstrip("/")
    headers = {"Authorization": f"Bearer {param.token}"} if param.token else {}
    try:
        resp = await asyncio.to_thread(httpx.get, f"{url}/v1/long_video/health", headers=headers, timeout=15)
        payload = {}
        try:
            payload = resp.json()
        except ValueError:
            pass
        if resp.status_code == 200:
            checks = payload.get("checks", {})
            return _test_response(True, f"连接成功，长视频服务可用（HTTP 200，检查项：{checks}）")
        if resp.status_code == 503:
            return _test_response(False, f"服务可达但处于降级状态，检查项：{payload.get('checks', payload)}")
        return _test_response(False, f"服务返回错误（HTTP {resp.status_code}）：{resp.text[:200]}")
    except httpx.ConnectError:
        return _test_response(False, "无法连接到服务，请检查服务URL（ip:port）与网络连通性")
    except httpx.TimeoutException:
        return _test_response(False, "连接超时，请检查服务URL（ip:port）与网络连通性")
    except Exception as e:
        logger.error(f"test long video failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")


class TestMineruParam(BaseModel):
    """MinerU 解析服务连通性测试参数。"""
    service_url: str


@router.post("/test_mineru")
async def test_mineru(param: TestMineruParam):
    """测试 MinerU 服务连通性：优先探测 GET /openapi.json，失败降级 GET /tasks。

    MinerU 为 FastAPI 服务：/openapi.json 是 FastAPI 标准端点（默认挂载，返回 200），
    是最干净的存活判定；仅当服务显式关闭了 openapi（404）时降级探测 /tasks
    （任务接口仅支持 POST，GET 返回 405 也说明服务进程存活），响应码 <500 即判定可达。
    """
    try:
        if not param.service_url:
            return _test_response(False, "请先填写服务URL")
        url = normalize_service_url(param.service_url, "")
        base = url.rstrip("/")
        resp = await asyncio.to_thread(httpx.get, f"{base}/openapi.json", timeout=15)
        if resp.status_code == 200:
            return _test_response(True, "连接成功，MinerU 服务可用（HTTP 200）")
        # 降级：openapi 未暴露，探测任务接口（405 也说明 FastAPI 服务存活）
        resp2 = await asyncio.to_thread(httpx.get, f"{base}/tasks", timeout=15)
        if resp2.status_code < 500:
            return _test_response(True, f"连接成功，MinerU 服务可达（HTTP {resp2.status_code}）")
        return _test_response(False, f"服务返回错误（HTTP {resp2.status_code}）：{resp2.text[:200]}")
    except httpx.ConnectError:
        return _test_response(False, "无法连接到服务，请检查服务URL（ip:port）与网络连通性")
    except httpx.TimeoutException:
        return _test_response(False, "连接超时，请检查服务URL（ip:port）与网络连通性")
    except Exception as e:
        logger.error(f"test mineru failed: {e}")
        return _test_response(False, f"连接失败: {str(e)[:200]}")
