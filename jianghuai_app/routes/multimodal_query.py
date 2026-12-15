"""图片/视频与问题一次提交的多模态问答接口。"""

from __future__ import annotations

import asyncio
import mimetypes
import tempfile
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, UploadFile
from loguru import logger
from starlette.responses import FileResponse, JSONResponse

from ..constants import DEFAULT_USER_ID
from ..media_index import MediaIndex, MediaIndexError
from ..media_store import MediaAssetStore, MediaStoreError
from ..resources import get_knowledge_store
from ..upload_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from ..visual_embedding import (
    VisualEmbeddingConfigError,
    VisualEmbeddingInputError,
    VisualEmbeddingServiceError,
)
from ..visual_qa import (
    MAX_QUERY_LENGTH,
    VisualAnswerConfigError,
    VisualAnswerServiceError,
    run_multimodal_query,
)
from ..visual_retrieval import (
    MAX_QUERY_IMAGE_BYTES,
    MAX_QUERY_VIDEO_BYTES,
    VisualQueryInputError,
    VisualQueryTooLargeError,
)


router = APIRouter()
_QUERY_UPLOAD_CHUNK = 1024 * 1024


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _knowledge_exists(knowledge_name: str) -> bool:
    if not isinstance(knowledge_name, str) or not knowledge_name or len(knowledge_name) > 1024:
        return False
    return get_knowledge_store().check_knowledge_exist(knowledge_name, DEFAULT_USER_ID)


async def _save_query_upload(upload: UploadFile, directory: str | Path) -> Path:
    filename = Path(upload.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        limit = MAX_QUERY_IMAGE_BYTES
    elif suffix in VIDEO_EXTENSIONS:
        limit = MAX_QUERY_VIDEO_BYTES
    else:
        raise VisualQueryInputError("查询媒体只支持 JPEG/PNG 图片或受支持的视频格式")
    destination = Path(directory) / f"query{suffix}"
    total = 0
    try:
        with destination.open("wb") as target:
            while True:
                chunk = await upload.read(_QUERY_UPLOAD_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    label = "图片" if suffix in IMAGE_EXTENSIONS else "视频"
                    size = "50 MiB" if suffix in IMAGE_EXTENSIONS else "100 MiB"
                    raise VisualQueryTooLargeError(f"查询{label}超过 {size}")
                target.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if total == 0:
        destination.unlink(missing_ok=True)
        raise VisualQueryInputError("查询媒体为空")
    return destination


def _display_source_file(match: dict) -> str:
    source = Path(match["source_file"]).name
    if match["source_type"] == "image" and Path(source).suffix.lower() == ".md":
        return f"{Path(source).stem}{Path(match['asset_key']).suffix.lower()}"
    return source


def _public_response(result: dict, knowledge_name: str) -> dict:
    public_matches = []
    encoded_knowledge = quote(knowledge_name, safe="")
    for item in result["matches"]:
        public_matches.append({
            "id": str(item["id"]),
            "match_type": item["match_type"],
            "score": item["score"],
            "source_type": item["source_type"],
            "source_file": _display_source_file(item),
            "asset_url": f"/visual_asset/{encoded_knowledge}/{item['id']}",
            "segment_index": item["segment_index"],
            "start_time": item["start_time"],
            "end_time": item["end_time"],
        })
    return {
        "retrieval_mode": "visual_only",
        "answer_markdown": result["answer_markdown"],
        "answer_basis": result["answer_basis"],
        "matches": public_matches,
    }


@router.post("/multimodal_query")
async def multimodal_query(
        file: UploadFile = File(...),
        knowledge_name: str = Form(...),
        query: str = Form(""),
        answer: bool = Form(True),
        top_k: int = Form(5),
        score_threshold: float = Form(0.5)):
    if not _knowledge_exists(knowledge_name):
        await file.close()
        return _error(HTTPStatus.NOT_FOUND, "知识库不存在")
    if not isinstance(query, str) or len(query) > MAX_QUERY_LENGTH:
        await file.close()
        return _error(HTTPStatus.BAD_REQUEST, f"query 最长 {MAX_QUERY_LENGTH} 字")
    try:
        with tempfile.TemporaryDirectory(prefix="ragsdk_visual_query_") as temporary:
            path = await _save_query_upload(file, temporary)
            result = await asyncio.to_thread(
                run_multimodal_query,
                knowledge_name,
                path,
                query=query,
                answer=answer,
                top_k=top_k,
                score_threshold=score_threshold,
            )
            return JSONResponse(content=_public_response(result, knowledge_name))
    except VisualQueryTooLargeError as exc:
        return _error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc))
    except MediaIndexError as exc:
        return _error(HTTPStatus.CONFLICT, str(exc))
    except (VisualEmbeddingConfigError, VisualEmbeddingServiceError,
            VisualAnswerConfigError, VisualAnswerServiceError) as exc:
        return _error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
    except (VisualQueryInputError, VisualEmbeddingInputError, ValueError) as exc:
        return _error(HTTPStatus.BAD_REQUEST, str(exc))
    except Exception:
        logger.exception("多模态查询失败")
        return _error(HTTPStatus.INTERNAL_SERVER_ERROR, "多模态查询失败")
    finally:
        await file.close()


@router.get("/visual_asset/{knowledge_name}/{record_id}")
async def visual_asset(knowledge_name: str, record_id: int):
    if not _knowledge_exists(knowledge_name):
        return _error(HTTPStatus.NOT_FOUND, "知识库或媒体素材不存在")
    try:
        row = await asyncio.to_thread(MediaIndex(knowledge_name).get, record_id)
        if not row:
            return _error(HTTPStatus.NOT_FOUND, "知识库或媒体素材不存在")
        path = MediaAssetStore(knowledge_name).resolve(row["asset_key"])
        media_type, _ = mimetypes.guess_type(str(path))
        return FileResponse(
            path,
            media_type=media_type or "application/octet-stream",
            filename=_display_source_file(row),
        )
    except (MediaStoreError, OSError, ValueError):
        return _error(HTTPStatus.NOT_FOUND, "知识库或媒体素材不存在")
    except Exception:
        logger.exception("读取视觉媒体素材失败")
        return _error(HTTPStatus.INTERNAL_SERVER_ERROR, "读取视觉媒体素材失败")
