"""上传任务进度、重复检查及待确认入库接口。"""

import os
import time
from copy import deepcopy
from http import HTTPStatus
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter
from loguru import logger
from pydantic import BaseModel
from starlette.responses import JSONResponse

from ..ingest import (
    _PENDING_INGEST,
    _PENDING_INGEST_LOCK,
    _TASK_PROGRESS,
    _TASK_PROGRESS_LOCK,
    _cleanup_stale_pending_ingest,
    _cleanup_stale_task_progress,
    _pending_snapshot,
    _partition_pending_files,
    _progress_finish,
    _progress_init,
)
from ..constants import DEFAULT_USER_ID
from ..ingestion_service import _ingest_file
from ..resources import get_knowledge_store
from ..upload_utils import (
    IMAGE_EXTENSIONS,
    MD_INGEST_EXTENSIONS,
    UploadError,
    _repair_filename_encoding,
    resolve_under,
    upload_file_dir,
)


# 分别在主程序原有位置注册，保持接口顺序不变。
progress_router = APIRouter()
pending_router = APIRouter()
action_router = APIRouter()
check_router = APIRouter()


class CheckFilesExistItem(BaseModel):
    filename: str
    size: int  # 字节数


class CheckFilesExistParam(BaseModel):
    knowledge_name: str = "test"
    files: List[CheckFilesExistItem]


@check_router.post("/check_files_exist")
async def check_files_exist(param: CheckFilesExistParam):
    """检查待上传文件在服务器侧的重复状态（以知识库入库记录为准）。

    供前端在上传前调用，用于展示重复文件提示并让用户确认是否重新处理。
    判定标准：
      - 知识库维度: 按入库文档名（可能为 {stem}.md 或原文件名）查 check_document_exist
      - is_duplicate = db_exists
      - 磁盘同名同大小仅作为信息字段返回（disk_exists/disk_size_match），不参与判定：
        两阶段上传流程中文件在解析阶段已写盘但尚未入库，若按磁盘判定会把
        「刚上传待确认」的文件误报为重复。
    """
    logger.info(f"[/check_files_exist] 收到请求: knowledge_name={param.knowledge_name}, "
                f"file_count={len(param.files)}, "
                f"files={[(f.filename, f.size) for f in param.files]}")
    # 重复性判定只依赖 SQLite 元数据，走 KnowledgeStore 轻量路径：
    # 不构造向量库/Embedding 客户端，未配置服务时也能完成预检，避免误报 500。
    knowledge_store = get_knowledge_store()
    if not knowledge_store.check_knowledge_exist(param.knowledge_name, DEFAULT_USER_ID):
        logger.warning(f"[/check_files_exist] 知识库不存在: {param.knowledge_name}")
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"知识库 '{param.knowledge_name}' 不存在，请先创建"},
        )
    upload_dir_abs = os.path.abspath(upload_file_dir)
    logger.info(f"[/check_files_exist] upload_file_dir={upload_file_dir}, "
                f"upload_dir_abs={upload_dir_abs}, "
                f"dir_exists={os.path.exists(upload_dir_abs)}")
    results = []
    for item in param.files:
        # 修复中文文件名编码错误（与 upload_file 一致）
        filename = _repair_filename_encoding(os.path.basename(item.filename))
        # 同 upload.py：归属判断用 resolve() + is_relative_to()，不用字符串前缀
        try:
            disk_path = str(resolve_under(upload_file_dir, filename))
        except UploadError:
            disk_path = ""

        disk_exists = False
        disk_size_match = False
        disk_size_actual = -1
        if disk_path and os.path.exists(disk_path):
            disk_exists = True
            disk_size_actual = os.path.getsize(disk_path)
            disk_size_match = (disk_size_actual == item.size)

        # 入库文档名可能与原始文件名不同：多模态解析后为 {stem}.md（pdf/pptx/docx/xls/xlsx/音频），
        # 图片和 Excel 兼容本地 Loader 入库的原文件名（含历史记录）；txt/md/csv/视频为原文件名。
        # 按类型推断候选名逐一查询知识库，避免 db 维度判定失效。
        ext = Path(filename).suffix.lower()
        if ext in MD_INGEST_EXTENSIONS:
            md_candidate = Path(filename).stem + ".md"
            if ext in IMAGE_EXTENSIONS or ext in {".xls", ".xlsx"}:
                ingest_candidates = [filename, md_candidate]
            else:
                ingest_candidates = [md_candidate]
        else:
            ingest_candidates = [filename]
        db_exists = any(
            knowledge_store.check_document_exist(param.knowledge_name, c, DEFAULT_USER_ID)
            for c in ingest_candidates
        )

        # 「相同文件」最终判定：以知识库入库记录为准（磁盘同名文件不视为重复）
        is_duplicate = db_exists

        logger.info(f"[/check_files_exist] file={filename}, "
                    f"upload_size={item.size}, "
                    f"disk_exists={disk_exists}, "
                    f"disk_size_actual={disk_size_actual}, "
                    f"disk_size_match={disk_size_match}, "
                    f"ingest_candidates={ingest_candidates}, "
                    f"db_exists={db_exists}, "
                    f"is_duplicate={is_duplicate}")

        results.append({
            "filename": filename,
            "size": item.size,
            "disk_exists": disk_exists,
            "disk_size_match": disk_size_match,
            "db_exists": db_exists,
            "is_duplicate": is_duplicate,
        })
    return JSONResponse(content={"files": results})


@progress_router.get("/task_progress/{progress_id}")
async def get_task_progress(progress_id: str):
    """查询长任务进度。"""
    _cleanup_stale_task_progress()
    with _TASK_PROGRESS_LOCK:
        rec = deepcopy(_TASK_PROGRESS.get(progress_id))
    if not rec:
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"progress not found: {progress_id}"},
        )
    return JSONResponse(content=rec)


@progress_router.delete("/task_progress/{progress_id}")
async def delete_task_progress(progress_id: str):
    """清理长任务进度。"""
    with _TASK_PROGRESS_LOCK:
        _TASK_PROGRESS.pop(progress_id, None)
    return JSONResponse(content={"message": "ok"})


@pending_router.get("/pending_ingest/{task_id}")
async def get_pending_ingest(task_id: str):
    """查询解析会话中已完成、可确认入库的文件。"""
    _cleanup_stale_pending_ingest()
    snapshot = _pending_snapshot(task_id)
    if not snapshot:
        return JSONResponse(
            status_code=HTTPStatus.NOT_FOUND,
            content={"error": f"任务不存在或已过期，请重新上传: {task_id}"},
        )
    return JSONResponse(content=snapshot)


class ConfirmIngestParam(BaseModel):
    task_id: str
    file_names: Optional[List[str]] = None


@action_router.post("/confirm_ingest")
async def confirm_ingest(param: ConfirmIngestParam, progress_id: Optional[str] = None):
    """确认入库：对 /upload_file?ingest_mode=manual 暂存的解析结果执行抽取+入库。

    file_names 可选：传了只入库指定的文件（逐文件确认场景），未入库的剩余文件
    继续保留在暂存中；不传则入库全部文件。与 auto 模式阶段2 一致：逐文件串行
    _ingest_file（_ingest_lock 保护）。返回 details 与 remaining_files（剩余待处理文件）。
    """
    task_id = param.task_id.strip()
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return JSONResponse(
                status_code=HTTPStatus.NOT_FOUND,
                content={"error": f"任务不存在或已过期，请重新上传: {task_id}"},
            )
        knowledge_name = record["knowledge_name"]
        all_results = list(record.get("results", []))
        all_files = list(record.get("files", []))
        is_running = record.get("status") == "running"

        if param.file_names:
            selected, remaining, remaining_files_preview = _partition_pending_files(
                all_results, all_files, param.file_names
            )
            logger.info(f"[/confirm_ingest] task={task_id}, 指定文件 {len(selected)} 个入库, "
                        f"剩余 {len(remaining)} 个保留待处理, running={is_running}")
        else:
            selected = all_results
            remaining = []
            remaining_files_preview = []

        record["results"] = remaining
        record["files"] = remaining_files_preview
        record["updated_at"] = time.time()
        if remaining or is_running:
            _PENDING_INGEST[task_id] = record
        else:
            _PENDING_INGEST.pop(task_id, None)

    _progress_init(
        progress_id,
        total_files=len(selected),
        message=f"准备入库 {len(selected)} 个文件",
    )
    logger.info(f"[/confirm_ingest] task={task_id}, knowledge={knowledge_name}, "
                f"files={len(selected)}")
    results = []
    for parse_result in selected:
        ingest_result = await _ingest_file(parse_result, knowledge_name, progress_id=progress_id)
        results.append(ingest_result)

    success_count = sum(1 for r in results if r.get("error_info") is None)
    logger.info(f"confirm ingest finished: {success_count}/{len(results)} succeeded (task={task_id})")
    _progress_finish(
        progress_id,
        success=success_count == len(results),
        message=f"入库完成：{success_count}/{len(results)} 个文件成功",
    )
    return JSONResponse(content={
        "info": f"batch ingest finished: {success_count}/{len(results)} succeeded",
        "details": results,
        "remaining_files": [os.path.basename(r.get("filename", "")) for r in remaining],
        "task_status": "running" if is_running else "complete",
    })


class CancelIngestParam(BaseModel):
    task_id: str
    file_names: Optional[List[str]] = None


@action_router.post("/cancel_ingest")
async def cancel_ingest(param: CancelIngestParam):
    """取消入库：丢弃 /upload_file?ingest_mode=manual 暂存的解析结果，不入库不抽取。

    file_names 可选：传了只丢弃指定的文件（逐文件取消场景），其余文件保留；
    不传则丢弃全部。原始上传文件保留在磁盘，可在控制台重新配置切分参数后重新上传。
    """
    task_id = param.task_id.strip()
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            logger.info(f"[/cancel_ingest] task={task_id} not found (already processed)")
            return JSONResponse(content={"message": "ok", "cancelled": False,
                                         "remaining_files": []})

        all_results = list(record.get("results", []))
        all_files = list(record.get("files", []))
        is_running = record.get("status") == "running"
        if param.file_names:
            dropped, remaining, remaining_files_preview = _partition_pending_files(
                all_results, all_files, param.file_names
            )
            logger.info(f"[/cancel_ingest] task={task_id}, 丢弃 {len(dropped)} 个文件, "
                        f"剩余 {len(remaining)} 个保留, running={is_running}")
        else:
            dropped = all_results
            remaining = []
            remaining_files_preview = []
            is_running = False
            logger.info(f"[/cancel_ingest] task={task_id} cancelled, dropped "
                        f"{len(dropped)} parsed file(s)")

        if param.file_names and (remaining or is_running):
            record["results"] = remaining
            record["files"] = remaining_files_preview
            record["updated_at"] = time.time()
            _PENDING_INGEST[task_id] = record
        else:
            _PENDING_INGEST.pop(task_id, None)

    return JSONResponse(content={"message": "ok", "cancelled": True,
                                 "remaining_files": [os.path.basename(r.get("filename", "")) for r in remaining],
                                 "task_status": "running" if is_running else "complete"})
