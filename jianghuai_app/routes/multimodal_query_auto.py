"""自动选择相似检索/问答的薄接口；旧多模态接口及三类检索保持原样。"""

from __future__ import annotations

import asyncio
import tempfile
from http import HTTPStatus

from fastapi import APIRouter, File, Form, UploadFile
from loguru import logger
from starlette.responses import JSONResponse

from ..multimodal_auto import (
    MAX_QUERY_LENGTH,
    MultimodalIntentServiceError,
    run_auto_multimodal_query,
)
from . import multimodal_query as legacy


router = APIRouter()


async def _run_query(knowledge_name, path, **kwargs):
    # 同步模型调用取消后仍可能继续读临时媒体；待工作线程结束再清理文件。
    worker = asyncio.create_task(asyncio.to_thread(run_auto_multimodal_query, knowledge_name, path, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            await worker
        except Exception:
            logger.exception("自动多模态请求取消后工作线程执行失败")
        raise


@router.post("/multimodal_query_auto")
async def multimodal_query_auto(
        file: UploadFile = File(...),
        knowledge_name: str = Form(...),
        query: str = Form(""),
        top_k: int = Form(5, ge=1, le=20),
        score_threshold: float = Form(0.5, ge=0.0, le=1.0)):
    try:
        if not isinstance(query, str) or len(query) > MAX_QUERY_LENGTH:
            return legacy._error(HTTPStatus.BAD_REQUEST, f"query 最长 {MAX_QUERY_LENGTH} 字")
        if not await asyncio.to_thread(legacy._knowledge_exists, knowledge_name):
            return legacy._error(HTTPStatus.NOT_FOUND, "知识库不存在")
        with tempfile.TemporaryDirectory(prefix="ragsdk_auto_query_") as temporary:
            path = await legacy._save_query_upload(file, temporary)
            result = await _run_query(
                knowledge_name, path, query=query, top_k=top_k, score_threshold=score_threshold,
            )
            public = legacy._public_response(result, knowledge_name)
            public["intent"] = result["intent"]
            return JSONResponse(content=public)
    except legacy.VisualQueryTooLargeError as exc:
        return legacy._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc))
    except legacy.MediaIndexError as exc:
        return legacy._error(HTTPStatus.CONFLICT, str(exc))
    except (MultimodalIntentServiceError, legacy.VisualEmbeddingConfigError,
            legacy.VisualEmbeddingServiceError, legacy.VisualAnswerConfigError,
            legacy.VisualAnswerServiceError) as exc:
        return legacy._error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
    except (legacy.VisualQueryInputError, legacy.VisualEmbeddingInputError, ValueError) as exc:
        return legacy._error(HTTPStatus.BAD_REQUEST, str(exc))
    except TimeoutError:
        return legacy._error(HTTPStatus.SERVICE_UNAVAILABLE, "多模态查询超时，请重试")
    except Exception:
        logger.exception("自动多模态查询失败")
        return legacy._error(HTTPStatus.INTERNAL_SERVER_ERROR, "多模态查询失败")
    finally:
        await file.close()
