"""视觉索引存量回填与显式重建接口。"""

from __future__ import annotations

import asyncio
from http import HTTPStatus

from fastapi import APIRouter
from pydantic import BaseModel
from starlette.responses import JSONResponse

from ..ingestion_service import _ingest_lock
from ..media_lifecycle import execute_backfill, preview_backfill


router = APIRouter()


class BackfillPreviewParam(BaseModel):
    knowledge_name: str
    rebuild: bool = False


class BackfillExecuteParam(BaseModel):
    knowledge_name: str
    file_names: list[str]
    rebuild: bool = False
    confirmation_token: str


def _validate_knowledge_name(value: str) -> None:
    if not isinstance(value, str) or not value.isidentifier() or len(value) > 1024:
        raise ValueError("knowledge_name 不合法")


@router.post("/visual_index/backfill/preview")
async def visual_backfill_preview(param: BackfillPreviewParam):
    try:
        _validate_knowledge_name(param.knowledge_name)
        result = await asyncio.to_thread(
            preview_backfill, param.knowledge_name, param.rebuild,
        )
        return JSONResponse(content=result)
    except ValueError as exc:
        return JSONResponse(status_code=HTTPStatus.BAD_REQUEST,
                            content={"error": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                            content={"error": f"视觉回填预览失败: {exc}"})


@router.post("/visual_index/backfill")
async def visual_backfill(param: BackfillExecuteParam):
    try:
        _validate_knowledge_name(param.knowledge_name)
        if (not param.file_names or len(param.file_names) > 1000
                or any(not isinstance(name, str) or not name or len(name) > 1024
                       or name != name.split("/")[-1] or "\\" in name
                       for name in param.file_names)):
            raise ValueError("file_names 不合法或为空")
        if (not isinstance(param.confirmation_token, str)
                or len(param.confirmation_token) != 64):
            raise ValueError("confirmation_token 不合法")
        # 与普通入库共用锁，避免维护任务删除尚未激活的新记录。
        async with _ingest_lock:
            result = await asyncio.to_thread(
                execute_backfill,
                param.knowledge_name,
                param.file_names,
                rebuild=param.rebuild,
                confirmation_token=param.confirmation_token,
            )
        status = HTTPStatus.OK if not result["failed"] else HTTPStatus.MULTI_STATUS
        return JSONResponse(status_code=status, content=result)
    except ValueError as exc:
        return JSONResponse(status_code=HTTPStatus.CONFLICT,
                            content={"error": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                            content={"error": f"视觉回填失败: {exc}"})
