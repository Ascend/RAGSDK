"""两阶段上传的入库辅助逻辑。"""

import os
import threading
import time
from copy import deepcopy
from typing import Dict, List, Optional

from loguru import logger


# 两阶段上传解析结果暂存区：确认或取消后删除，超时任务自动清理。
_PENDING_INGEST: Dict[str, dict] = {}
_PENDING_INGEST_TTL_SECONDS = 3600
_PENDING_INGEST_LOCK = threading.RLock()

# 长任务进度暂存区：供前端在上传及入库期间轮询。
_TASK_PROGRESS: Dict[str, dict] = {}
_TASK_PROGRESS_TTL_SECONDS = 3600
_TASK_PROGRESS_LOCK = threading.RLock()


def _cleanup_stale_task_progress() -> None:
    """清理超过 TTL 的任务进度（防止异常断开后长期占用内存）。"""
    now = time.time()
    with _TASK_PROGRESS_LOCK:
        stale = [pid for pid, rec in _TASK_PROGRESS.items()
                 if now - rec.get("updated_at", rec.get("created_at", 0)) > _TASK_PROGRESS_TTL_SECONDS]
        for pid in stale:
            _TASK_PROGRESS.pop(pid, None)
            logger.info(f"[_TASK_PROGRESS] cleaned stale task progress: {pid}")


def _progress_init(progress_id: Optional[str], *, total_files: int, message: str) -> None:
    """初始化长任务进度；progress_id 为空时保持旧行为。"""
    if not progress_id:
        return
    _cleanup_stale_task_progress()
    now = time.time()
    with _TASK_PROGRESS_LOCK:
        _TASK_PROGRESS[progress_id] = {
            "progress_id": progress_id,
            "status": "running",
            "stage": "准备",
            "current_file": "",
            "total_files": max(int(total_files or 0), 0),
            "completed_files": 0,
            "failed_files": 0,
            "percent": 0.02,
            "message": message,
            "details": [],
            "created_at": now,
            "updated_at": now,
        }


def _progress_update(progress_id: Optional[str], **updates) -> None:
    """更新长任务进度；不存在时静默忽略，保证不影响主流程。"""
    if not progress_id:
        return
    with _TASK_PROGRESS_LOCK:
        rec = _TASK_PROGRESS.get(progress_id)
        if not rec:
            return
        rec.update(updates)
        rec["updated_at"] = time.time()


def _progress_step(progress_id: Optional[str], *, stage: str, current_file: str,
                   message: Optional[str] = None, percent: Optional[float] = None,
                   file_fraction: Optional[float] = None,
                   stage_completed: Optional[int] = None, stage_total: Optional[int] = None) -> None:
    """记录阶段与真实完成量；文件内进度在整个任务中保持单调。"""
    if not progress_id:
        return
    with _TASK_PROGRESS_LOCK:
        rec = _TASK_PROGRESS.get(progress_id)
        if not rec:
            return
        rec.update({
            "status": "running", "stage": stage, "current_file": current_file or "",
            "message": message or f"{stage}: {current_file}",
        })
        candidate = float(percent) if percent is not None else None
        total = int(rec.get("total_files", 0))
        if file_fraction is not None and total > 0:
            fraction = min(max(float(file_fraction), 0.0), 1.0)
            file_percent = (int(rec.get("completed_files", 0)) + fraction) / total
            candidate = file_percent if candidate is None else max(candidate, file_percent)
        if candidate is not None:
            rec["percent"] = min(0.98, max(float(rec.get("percent", 0.0)), candidate))
        if stage_completed is not None:
            rec["stage_completed"] = int(stage_completed)
        if stage_total is not None:
            rec["stage_total"] = int(stage_total)
        rec["updated_at"] = time.time()


def _progress_file_done(progress_id: Optional[str], *, filename: str, success: bool,
                        message: str) -> None:
    """记录单文件处理结束并推进文件级进度。"""
    if not progress_id:
        return
    with _TASK_PROGRESS_LOCK:
        rec = _TASK_PROGRESS.get(progress_id)
        if not rec:
            return
        rec["completed_files"] = int(rec.get("completed_files", 0)) + 1
        if not success:
            rec["failed_files"] = int(rec.get("failed_files", 0)) + 1
        total = max(int(rec.get("total_files", 0)), 1)
        rec["percent"] = min(0.98, max(float(rec.get("percent", 0.0)), rec["completed_files"] / total))
        rec["message"] = message
        rec["current_file"] = ""
        rec["stage_completed"] = 0
        rec["stage_total"] = 0
        rec["details"] = (rec.get("details") or []) + [{
            "file": filename,
            "success": success,
            "message": message,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }]
        rec["updated_at"] = time.time()


def _progress_finish(progress_id: Optional[str], *, success: bool, message: str) -> None:
    """标记长任务结束。"""
    if not progress_id:
        return
    _progress_update(
        progress_id,
        status="complete" if success else "error",
        stage="完成" if success else "失败",
        current_file="",
        percent=1.0,
        message=message,
    )


def _cleanup_stale_pending_ingest() -> None:
    """清理超过 TTL 的陈旧暂存（防止长期未确认导致内存泄漏）。"""
    now = time.time()
    with _PENDING_INGEST_LOCK:
        stale = [tid for tid, rec in _PENDING_INGEST.items()
                 if now - max(rec.get("updated_at", rec.get("created_at", 0)),
                              rec.get("last_accessed_at", 0)) > _PENDING_INGEST_TTL_SECONDS]
        for tid in stale:
            _PENDING_INGEST.pop(tid, None)
            logger.info(f"[_PENDING_INGEST] cleaned stale task: {tid}")


def _preview_parse_result(parse_result: dict) -> dict:
    """把内部 parse_result 转成前端可安全轮询展示的轻量结构。"""
    item = {
        "filename": parse_result.get("filename"),
        "info": parse_result.get("info"),
        "error_info": parse_result.get("error_info"),
        "skipped": parse_result.get("skipped", False),
    }
    metrics = parse_result.get("metrics") or {}
    fallback = metrics.get("multimodal_fallback") if isinstance(metrics, dict) else None
    if fallback:
        item["multimodal_fallback"] = str(fallback)
    if not item["error_info"] and not item["skipped"] and parse_result.get("docs"):
        item["chunks"] = [
            {"page_content": d.page_content, "metadata": d.metadata}
            for d in parse_result["docs"]
        ]
    return item


def _pending_snapshot(task_id: str) -> Optional[dict]:
    """返回 pending 任务快照，files 按上传顺序排序。"""
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return None
        record["last_accessed_at"] = time.time()
        snapshot = {
            "task_id": task_id,
            "knowledge_name": record.get("knowledge_name"),
            "status": record.get("status", "complete"),
            "total_files": int(record.get("total_files", len(record.get("files", []))) or 0),
            "parsed_files": int(record.get("parsed_files", len(record.get("files", []))) or 0),
            "failed_files": int(record.get("failed_files", 0) or 0),
            "message": record.get("message", ""),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at", record.get("created_at")),
        }
        files = deepcopy(record.get("files", []))
        files.sort(key=lambda item: item.get("_upload_index", 10 ** 9))
        for item in files:
            item.pop("_upload_index", None)
        snapshot["files"] = files
        snapshot["ready_files"] = [
            item.get("filename") for item in files
            if item.get("filename") and not item.get("error_info") and not item.get("skipped")
        ]
        return snapshot


def _pending_add_parse_result(task_id: str, parse_result: dict) -> None:
    """追加一个已解析文件到 pending 任务，供前端立即确认入库。"""
    preview = _preview_parse_result(parse_result)
    upload_index = parse_result.get("_upload_index", 10 ** 9)
    preview["_upload_index"] = upload_index
    now = time.time()
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return
        record.setdefault("results", []).append(parse_result)
        record.setdefault("files", []).append(preview)
        record["parsed_files"] = int(record.get("parsed_files", 0) or 0) + 1
        if parse_result.get("error_info"):
            record["failed_files"] = int(record.get("failed_files", 0) or 0) + 1
        record["updated_at"] = now
        record["message"] = parse_result.get("error_info") or f"解析完成：{parse_result.get('filename', '')}"


def _pending_finish(task_id: str, status: str, message: str) -> None:
    """标记 pending 解析任务结束。"""
    with _PENDING_INGEST_LOCK:
        record = _PENDING_INGEST.get(task_id)
        if not record:
            return
        record["status"] = status
        record["message"] = message
        record["updated_at"] = time.time()


def _partition_pending_files(
        all_results: List[dict],
        all_files: List[dict],
        file_names: List[str],
) -> tuple:
    """按文件名划分选中的解析结果、剩余结果和剩余文件预览。"""
    target_set = {
        os.path.basename(name.strip())
        for name in file_names
        if name.strip()
    }
    selected = [
        result for result in all_results
        if os.path.basename(result.get("filename", "")) in target_set
    ]
    remaining = [
        result for result in all_results
        if os.path.basename(result.get("filename", "")) not in target_set
    ]
    remaining_files_preview = [
        item for item in all_files
        if os.path.basename(item.get("filename", "")) not in target_set
    ]
    return selected, remaining, remaining_files_preview
