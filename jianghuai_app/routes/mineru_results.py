"""Browse and download persisted MinerU outputs, including failed parses."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from starlette.responses import FileResponse

from mx_rag.utils.mineru_results import MineruResultStore
from ..runtime import _config_manager

router = APIRouter()


def _store():
    config = _config_manager.get_multimodal_config()
    return MineruResultStore(config.get("mineru_zip_dir", "./mineru_results"))


@router.get("/mineru_results")
def list_mineru_results(query: str = "", offset: int = Query(0, ge=0),
                       limit: int = Query(20, ge=1, le=100)):
    return _store().list_records(query, offset, limit)


@router.delete("/mineru_results/{record_id}")
def delete_mineru_result(record_id: str):
    try:
        _store().delete(record_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="MinerU result not found")
    except OSError:
        raise HTTPException(status_code=500, detail="Failed to delete MinerU result")
    return {"record_id": record_id, "deleted": True}


@router.get("/mineru_results/{record_id}/download")
def download_mineru_result(record_id: str):
    try:
        metadata, path = _store().archive(record_id)
    except (OSError, ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=404, detail="MinerU result not found")
    filename = Path(metadata["file_name"].replace("\\", "/")).name
    filename = "".join(c for c in filename if ord(c) >= 32 and ord(c) != 127)
    filename = f"{filename or 'result'}.{record_id[:8]}.mineru.zip"
    return FileResponse(path, media_type="application/zip", filename=filename)
