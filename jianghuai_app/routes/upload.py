"""普通上传与后台会话上传接口。"""

import asyncio
import os
import time
from copy import deepcopy
from http import HTTPStatus
from typing import Dict, List, Optional

from fastapi import APIRouter, File, UploadFile, Request
from loguru import logger
from starlette.responses import JSONResponse

from ..archive_processing import _is_archive_file
from ..ingest import (
    _PENDING_INGEST,
    _PENDING_INGEST_LOCK,
    _cleanup_stale_pending_ingest,
    _pending_add_parse_result,
    _pending_finish,
    _pending_snapshot,
    _preview_parse_result,
    _progress_file_done,
    _progress_finish,
    _progress_init,
    _progress_step,
)
from ..ingestion_service import _ingest_file
from ..multimodal_processing import (
    _is_mineru_batch_candidate,
    _process_mineru_batch_to_markdown_stream,
)
from ..parse_progress import PARSE_HIGH_AUTO, PARSE_HIGH_SESSION, ParseProgressTracker
from ..runtime import _config_manager
from ..upload_service import (
    _expand_archive_to_candidates,
    _extract_archive,
    _parse_file_from_disk,
    _parse_semaphore,
    _save_upload_file_to_disk,
)
from ..upload_utils import (
    UploadError,
    _repair_filename_encoding,
    _validate_upload_extension,
    resolve_under,
    upload_file_dir,
)


router = APIRouter()


@router.post("/upload_file")
async def upload_file(files: List[UploadFile]= File(...),
                      knowledge_name: str = "test",
                      force_reprocess: Optional[str] = None,
                      ingest_mode: str = "auto",
                      progress_id: Optional[str] = None,
                      strict_mineru: bool = False,
                      request: Request = None):
    """批量上传文件解析并入库构建图谱。

    采用分阶段并行策略提升解析效率：
      阶段1（并行）：所有文件并行解析（VLM/MinerU/切分），受 _parse_semaphore 限流
      阶段2（串行）：解析成功的文件顺序入库（build_graph 共享 pipeline，需 _ingest_lock 保护）

    单个文件失败不影响其余文件；压缩包自动解压后对包内文件同样并行解析。
    返回每个文件的处理结果。

    Args:
        force_reprocess: 可选，逗号分隔的文件名列表。对这些文件跳过
            check_document_exist 检查，强制重新执行 add_file + build_graph。
            用于前端检测到重复文件后用户确认重新处理的场景。
        ingest_mode: "auto"=解析后直接入库（原行为，保持兼容）；
            "manual"=两阶段上传：仅解析+切分，结果暂存并返回 task_id 与切分片段，
            由前端展示后调用 /confirm_ingest 确认入库或 /cancel_ingest 取消。
        strict_mineru: True 时，适合 MinerU 批处理的文件如果 MinerU 失败则直接返回失败，
            不再 fallback 到普通解析。主要用于性能压测，避免服务异常被误判为提速。
    """
    # 参数来源兼容（优先级 query > form > 默认）：File 端点中的裸标量参数按 FastAPI
    # 规则是 query 参数，但 API 客户端常以 multipart form-data 发送同名参数（requests/
    # httpx 的 data= 字段），后端收不到会静默落入默认值——曾致 24 个评测视频全部误入
    # 默认知识库 test。query 未显式传入时读 form 字段兜底。
    _form = await request.form() if request is not None else None
    if _form:
        knowledge_name = _form.get("knowledge_name") or knowledge_name
        ingest_mode = _form.get("ingest_mode") or ingest_mode
        force_reprocess = _form.get("force_reprocess") or force_reprocess
    logger.info(f"[/upload_file] 收到请求: file_count={len(files)}, "
                f"knowledge_name={knowledge_name}, "
                f"force_reprocess_raw={force_reprocess!r}, "
                f"ingest_mode={ingest_mode}, "
                f"strict_mineru={strict_mineru}")
    logger.info(f"[/upload_file] 上传文件清单: {[(f.filename, f.size) for f in files]}")

    if not files:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": "No files provided"},
        )
    _progress_init(
        progress_id,
        total_files=len(files),
        message=f"准备处理 {len(files)} 个文件",
    )
    tracker = ParseProgressTracker(
        progress_id,
        parse_high=PARSE_HIGH_AUTO if ingest_mode == "auto" else PARSE_HIGH_SESSION,
    ) if progress_id else None

    # 解析 force_reprocess（逗号分隔的文件名 → set，规范化为 basename）
    force_reprocess_set = set()
    if force_reprocess:
        force_reprocess_set = {
            os.path.basename(name.strip())
            for name in force_reprocess.split(",")
            if name.strip()
        }
    logger.info(f"[/upload_file] force_reprocess_set={force_reprocess_set}")

    total = len(files)
    results = []

    # ===== 分类：压缩包 vs 普通文件 =====
    archive_files = []
    normal_files = []
    for file in files:
        # 修复 multipart 上传时中文文件名编码错误
        # requests 库将中文文件名编码为 GBK 字节，python-multipart 按 latin-1/CP437 解码导致乱码
        file.filename = _repair_filename_encoding(file.filename)
        logger.info(f"[DIAG] processing file: filename='{file.filename}', "
                    f"content_type='{file.content_type}'")
        if _is_archive_file(file.filename):
            archive_files.append(file)
        else:
            normal_files.append(file)

    # ===== 阶段1A：普通文件并行保存 + MinerU 文档批量解析 =====
    async def _save_upload_candidate(file: UploadFile) -> dict:
        """保存文件到磁盘，返回后续解析需要的候选信息。

        磁盘复用：若 /home/data/files/{filename} 已存在且大小一致，跳过写盘直接复用。
        """
        try:
            file_ext = _validate_upload_extension(file.filename)
            filename = file.filename
            _progress_step(
                progress_id,
                stage="保存文件",
                current_file=filename,
                message=f"正在保存文件：{filename}",
            )

            # ===== 磁盘复用判断：避免重复文件重复写盘 =====
            # 归属判断必须用 resolve() + is_relative_to()，字符串前缀比较会把
            # /data/files_evil 误判为 /data/files 下的合法上传件。
            try:
                disk_path = str(resolve_under(upload_file_dir, filename))
            except UploadError:
                disk_path = ""
            disk_exists = bool(disk_path) and os.path.exists(disk_path)
            disk_size_match = (disk_exists and os.path.getsize(disk_path) == file.size)
            reuse_disk = disk_exists and disk_size_match

            logger.info(f"[_save_and_parse] file={filename}, upload_size={file.size}, "
                        f"disk_exists={disk_exists}, "
                        f"disk_size_actual={os.path.getsize(disk_path) if disk_exists else -1}, "
                        f"disk_size_match={disk_size_match}, reuse_disk={reuse_disk}")

            if reuse_disk:
                # 磁盘已存在相同文件（同名同大小），跳过写盘直接复用
                logger.info(f"[_save_and_parse] reuse existing disk file, skip write: {disk_path}")
                file_path, file_size = disk_path, os.path.getsize(disk_path)
                file.file.close()
            else:
                try:
                    file_path, file_size = await _save_upload_file_to_disk(file, file_ext)
                except UploadError:
                    raise
                except Exception as e:
                    logger.error(f"write file {filename} failed: {e}")
                    raise UploadError(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong when upload file")
                finally:
                    file.file.close()

            return {
                "filename": filename,
                "file_path": file_path,
                "file_size": file_size,
                "error_info": None,
            }
        except UploadError as e:
            if ingest_mode == "manual":
                _progress_file_done(
                    progress_id,
                    filename=file.filename,
                    success=False,
                    message=f"解析失败: {e.error_info}",
                )
            if tracker is not None:
                tracker.file_done(f"failed:{file.filename}")
            return {"filename": file.filename, "error_info": f"解析失败: {e.error_info}"}
        except Exception as e:
            logger.exception(f"save upload candidate failed for {file.filename}: {e}")
            if ingest_mode == "manual":
                _progress_file_done(
                    progress_id,
                    filename=file.filename,
                    success=False,
                    message=f"解析失败: {e}",
                )
            if tracker is not None:
                tracker.file_done(f"failed:{file.filename}")
            return {"filename": file.filename, "error_info": f"解析失败: {e}"}

    async def _parse_saved_candidate(candidate: dict, preprocessed_md_map: Dict[str, str]) -> dict:
        """解析已保存文件；MinerU batch 成功的文件直接使用预处理 md。"""
        if candidate.get("error_info"):
            candidate["_upload_index"] = candidate.get("index", 10 ** 9)
            if tracker is not None:
                tracker.file_done(f"failed:{candidate.get('filename', '')}")
            return candidate

        filename = candidate["filename"]
        file_path = candidate["file_path"]
        file_size = candidate["file_size"]
        try:
            async with _parse_semaphore:
                force = os.path.basename(filename) in force_reprocess_set
                preprocessed_md = preprocessed_md_map.get(file_path)
                logger.info(f"[_save_and_parse] enter parse stage: file={filename}, "
                            f"force_reprocess={force}, "
                            f"in_force_set={os.path.basename(filename) in force_reprocess_set}, "
                            f"preprocessed_md={preprocessed_md}")
                result = await _parse_file_from_disk(
                    file_path, file_size, knowledge_name, filename,
                    force_reprocess=force,
                    progress_id=progress_id,
                    preprocessed_md=preprocessed_md,
                )
                result["_upload_index"] = candidate.get("index", 10 ** 9)
                return result
        except UploadError as e:
            return {
                "filename": filename,
                "_upload_index": candidate.get("index", 10 ** 9),
                "error_info": f"解析失败: {e.error_info}",
            }
        except Exception as e:
            logger.exception(f"parse stage failed for {filename}: {e}")
            return {
                "filename": filename,
                "_upload_index": candidate.get("index", 10 ** 9),
                "error_info": f"解析失败: {e}",
            }
        finally:
            if tracker is not None:
                tracker.file_done(candidate.get("file_path") or f"failed:{filename}")

    normal_parse_results = []
    if normal_files:
        logger.info(f"parallel saving {len(normal_files)} normal file(s)...")
        saved_candidates = await asyncio.gather(*[_save_upload_candidate(f) for f in normal_files])
        for idx, item in enumerate(saved_candidates):
            item["index"] = idx

        mm_cfg = _config_manager.get_multimodal_config()
        mineru_enabled = bool(mm_cfg.get("enabled", False))
        mineru_candidates = [
            item for item in saved_candidates
            if mineru_enabled and not item.get("error_info") and _is_mineru_batch_candidate(item["file_path"])
        ]
        mineru_candidate_paths = {item["file_path"] for item in mineru_candidates}

        parse_tasks = []
        immediate_parse_results = []
        for item in saved_candidates:
            if item.get("error_info") or item["file_path"] not in mineru_candidate_paths:
                parse_tasks.append(asyncio.create_task(_parse_saved_candidate(item, {})))

        mineru_stream = (
            _process_mineru_batch_to_markdown_stream(mineru_candidates, on_event=tracker.on_event)
            if tracker is not None
            else _process_mineru_batch_to_markdown_stream(mineru_candidates)
        )
        async for mineru_item in mineru_stream:
            candidate = mineru_item["candidate"]
            md_path = mineru_item.get("md_path")
            preprocessed_md_map = {candidate["file_path"]: md_path} if md_path else {}
            logger.info(
                f"pipeline scheduling parse after MinerU: file={candidate['filename']}, "
                f"md={md_path}, server={mineru_item.get('server')}, error={mineru_item.get('error')}"
            )
            if strict_mineru and not md_path:
                error = mineru_item.get("error") or "MinerU produced no markdown"
                logger.error(
                    f"strict MinerU enabled, mark file failed instead of fallback: "
                    f"file={candidate['filename']}, server={mineru_item.get('server')}, error={error}"
                )
                immediate_parse_results.append({
                    "filename": candidate["filename"],
                    "_upload_index": candidate.get("index", 10 ** 9),
                    "error_info": f"MinerU解析失败: {error}",
                })
                continue
            parse_tasks.append(asyncio.create_task(_parse_saved_candidate(candidate, preprocessed_md_map)))

        normal_parse_results = list(immediate_parse_results)
        if parse_tasks:
            normal_parse_results.extend(await asyncio.gather(*parse_tasks))
        normal_parse_results.sort(key=lambda item: item.get("_upload_index", 10 ** 9))

    # ===== 阶段1B：压缩包解压 + 包内文件并行解析 =====
    archive_results = []
    archive_pending_results = []
    for file in archive_files:
        logger.info(f"extracting archive: {file.filename}")
        _progress_step(
            progress_id,
            stage="解压压缩包",
            current_file=file.filename,
            message=f"正在解压压缩包：{file.filename}",
        )
        sub_results, sub_pending = await _extract_archive(file, knowledge_name, ingest_mode, progress_id)
        archive_results.extend(sub_results)
        archive_pending_results.extend(sub_pending)

    # ===== 两阶段上传（manual）：仅解析，暂存供前端确认入库 =====
    if ingest_mode == "manual":
        _cleanup_stale_pending_ingest()
        import uuid as _uuid
        task_id = _uuid.uuid4().hex
        all_parse_results = list(normal_parse_results) + list(archive_pending_results)
        # 组装前端预览：每文件的切分片段（docs 已切分）
        files_info = []
        for pr in all_parse_results:
            files_info.append(_preview_parse_result(pr))
        with _PENDING_INGEST_LOCK:
            _PENDING_INGEST[task_id] = {
                "knowledge_name": knowledge_name,
                "status": "complete",
                "total_files": len(all_parse_results),
                "parsed_files": len(all_parse_results),
                "failed_files": sum(1 for pr in all_parse_results if pr.get("error_info")),
                "results": all_parse_results,
                "files": deepcopy(files_info),
                "message": f"解析完成：{len(all_parse_results)} 个文件待确认",
                "created_at": time.time(),
                "updated_at": time.time(),
            }
        # 压缩包展示信息：头部/汇总条目键名为 "file"（非 "filename"），直接追加进
        # files_info 会导致前端取 filename 为空、渲染出"（0 个片段）"假条目，
        # 因此仅把压缩包摘要并入 info 文本，不追加进逐文件预览列表
        archive_summary = next((r.get("info") for r in archive_results if r.get("archive_details")), "")
        info_suffix = f"｜{archive_summary}" if archive_summary else ""
        success_count = sum(1 for f in files_info if not f.get("error_info"))
        logger.info(f"manual upload parsed: {success_count}/{len(files_info)} file(s) ready, "
                    f"task_id={task_id}")
        _progress_finish(
            progress_id,
            success=success_count == len(files_info),
            message=f"解析完成：{success_count}/{len(files_info)} 个文件可入库（待确认）{info_suffix}",
        )
        return JSONResponse(content={
            "task_id": task_id,
            "info": f"解析完成：{success_count}/{len(files_info)} 个文件可入库（待确认）{info_suffix}",
            "files": files_info,
        })

    # ===== 阶段2：串行入库（_ingest_lock 保护） =====
    logger.info(f"sequential ingesting {len(normal_parse_results)} parsed file(s)...")
    for parse_result in normal_parse_results:
        ingest_result = await _ingest_file(parse_result, knowledge_name, progress_id=progress_id)
        results.append(ingest_result)

    # 压缩包结果（已在 _extract_archive 内完成入库）
    results.extend(archive_results)

    success_count = sum(1 for r in results if r.get("error_info") is None)
    logger.info(f"batch upload finished: {success_count}/{total} succeeded")
    _progress_finish(
        progress_id,
        success=success_count == len(results),
        message=f"批量入库完成：{success_count}/{len(results)} 个文件成功",
    )
    return JSONResponse(content={
        "info": f"batch upload finished: {success_count}/{total} succeeded",
        "details": results,
    })


async def _run_upload_file_session(task_id: str, candidates: List[dict],
                                   knowledge_name: str, force_reprocess_set: set,
                                   progress_id: Optional[str] = None,
                                   tracker: Optional[ParseProgressTracker] = None) -> None:
    """后台解析会话：每完成一个文件就放入 pending，供前端确认入库。"""
    result_queue = asyncio.Queue()
    parse_tasks = []
    # 压缩包内候选的解析完成情况：按 from_archive 汇总，待包内全部候选
    # 解析结束后再触发压缩包本身的进度完成，避免「解压成功即完成」的
    # 进度与真实解析结果不符。
    archive_pending = {}
    for candidate in candidates:
        archive_name = candidate.get("from_archive")
        if archive_name:
            archive_pending.setdefault(archive_name, {"total": 0, "done": 0, "failed": 0})
            archive_pending[archive_name]["total"] += 1

    def _record_archive_item_done(candidate: dict, success: bool) -> None:
        archive_name = candidate.get("from_archive")
        if not archive_name or archive_name not in archive_pending:
            return
        stat = archive_pending[archive_name]
        stat["done"] += 1
        if not success:
            stat["failed"] += 1
        if stat["done"] < stat["total"]:
            return
        # 包内候选全部解析结束，此时才标记压缩包完成/失败
        archive_pending.pop(archive_name, None)
        _progress_file_done(
            progress_id,
            filename=archive_name,
            success=stat["failed"] == 0,
            message=(
                f"压缩包解析完成：{stat['total']} 个文件"
                if stat["failed"] == 0
                else f"压缩包解析完成：{stat['total']} 个文件，{stat['failed']} 个失败"
            ),
        )

    async def _parse_candidate(candidate: dict, preprocessed_md: Optional[str] = None) -> dict:
        filename = candidate["filename"]
        try:
            async with _parse_semaphore:
                force = os.path.basename(filename) in force_reprocess_set
                logger.info(
                    f"[/upload_file_session] enter parse stage: file={filename}, "
                    f"force_reprocess={force}, preprocessed_md={preprocessed_md}"
                )
                result = await _parse_file_from_disk(
                    candidate["file_path"], candidate["file_size"], knowledge_name, filename,
                    force_reprocess=force, progress_id=progress_id,
                    preprocessed_md=preprocessed_md,
                )
                result["_upload_index"] = candidate.get("index", 10 ** 9)
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=result.get("error_info") is None,
                    message=result.get("error_info") or f"解析完成：{filename}",
                )
                _record_archive_item_done(candidate, result.get("error_info") is None)
                return result
        except Exception as e:
            logger.exception(f"pipeline parse stage failed for {filename}: {e}")
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=f"解析失败: {e}",
            )
            _record_archive_item_done(candidate, False)
            return {
                "filename": filename,
                "_upload_index": candidate.get("index", 10 ** 9),
                "error_info": f"解析失败: {e}",
            }
        finally:
            if tracker is not None:
                tracker.file_done(candidate.get("file_path") or f"failed:{filename}")

    async def _run_and_queue(candidate: dict, preprocessed_md: Optional[str] = None) -> None:
        await result_queue.put(await _parse_candidate(candidate, preprocessed_md))

    async def _scheduler() -> None:
        scheduled_paths = set()
        try:
            mm_cfg = _config_manager.get_multimodal_config()
            mineru_enabled = bool(mm_cfg.get("enabled", False))
            mineru_candidates = [
                item for item in candidates
                if mineru_enabled and _is_mineru_batch_candidate(item["file_path"])
            ]
            mineru_candidate_paths = {item["file_path"] for item in mineru_candidates}

            for item in candidates:
                if item["file_path"] not in mineru_candidate_paths:
                    task = asyncio.create_task(_run_and_queue(item))
                    parse_tasks.append(task)
                    scheduled_paths.add(item["file_path"])

            mineru_stream = (
                _process_mineru_batch_to_markdown_stream(mineru_candidates, on_event=tracker.on_event)
                if tracker is not None
                else _process_mineru_batch_to_markdown_stream(mineru_candidates)
            )
            async for mineru_item in mineru_stream:
                candidate = mineru_item["candidate"]
                md_path = mineru_item.get("md_path")
                logger.info(
                    f"pipeline scheduling parse after MinerU: file={candidate['filename']}, "
                    f"md={md_path}, server={mineru_item.get('server')}, error={mineru_item.get('error')}"
                )
                task = asyncio.create_task(_run_and_queue(candidate, md_path if md_path else None))
                parse_tasks.append(task)
                scheduled_paths.add(candidate["file_path"])

        except Exception as e:
            logger.exception(f"[/upload_file_session] scheduler failed: {e}")
            for candidate in candidates:
                if candidate["file_path"] in scheduled_paths:
                    continue
                await result_queue.put({
                    "filename": candidate["filename"],
                    "_upload_index": candidate.get("index", 10 ** 9),
                    "error_info": f"解析失败: {e}",
                })
        finally:
            if parse_tasks:
                await asyncio.gather(*parse_tasks, return_exceptions=True)
            await result_queue.put(None)

    scheduler_task = asyncio.create_task(_scheduler())
    try:
        while True:
            parse_result = await result_queue.get()
            if parse_result is None:
                break
            _pending_add_parse_result(task_id, parse_result)
        await scheduler_task
        snapshot = _pending_snapshot(task_id) or {}
        parsed = snapshot.get("parsed_files", 0)
        failed = snapshot.get("failed_files", 0)
        status = "error" if failed and failed == parsed else "complete"
        message = f"解析完成：{parsed - failed}/{parsed} 个文件可入库"
        _pending_finish(task_id, status, message)
        _progress_finish(progress_id, success=status == "complete", message=message)
        logger.info(f"[/upload_file_session] finished task={task_id}, {message}")
    except Exception as e:
        logger.exception(f"[/upload_file_session] task failed: task={task_id}, error={e}")
        _pending_finish(task_id, "error", f"解析任务失败: {e}")
        _progress_finish(progress_id, success=False, message=f"解析任务失败: {e}")


@router.post("/upload_file_session")
async def upload_file_session(files: List[UploadFile] = File(...),
                              knowledge_name: str = "test",
                              force_reprocess: Optional[str] = None,
                              progress_id: Optional[str] = None,
                              request: Request = None):
    """启动批量解析会话，立即返回 task_id；文件解析完成后可逐个确认入库。"""
    # 参数来源兼容（query > form > 默认）：原因与 upload_file 相同，form 字段兜底
    _form = await request.form() if request is not None else None
    if _form:
        knowledge_name = _form.get("knowledge_name") or knowledge_name
        force_reprocess = _form.get("force_reprocess") or force_reprocess
    if not files:
        return JSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"error_info": "No files provided"},
        )

    _cleanup_stale_pending_ingest()
    import uuid as _uuid
    task_id = _uuid.uuid4().hex
    force_reprocess_set = {
        os.path.basename(name.strip())
        for name in (force_reprocess or "").split(",")
        if name.strip()
    }
    _progress_init(
        progress_id,
        total_files=len(files),
        message=f"准备流水线解析 {len(files)} 个文件",
    )
    tracker = ParseProgressTracker(progress_id, parse_high=PARSE_HIGH_SESSION) if progress_id else None

    now = time.time()
    with _PENDING_INGEST_LOCK:
        _PENDING_INGEST[task_id] = {
            "knowledge_name": knowledge_name,
            "status": "running",
            "total_files": len(files),
            "parsed_files": 0,
            "failed_files": 0,
            "results": [],
            "files": [],
            "message": f"已创建解析任务：{len(files)} 个文件",
            "created_at": now,
            "updated_at": now,
        }

    candidates = []
    archive_skipped = []
    # 已占用的目标文件名（小写）：普通文件与压缩包展开共用，避免同批同名覆盖
    reserved_names = set()
    for idx, file in enumerate(files):
        file.filename = _repair_filename_encoding(file.filename)
        filename = file.filename
        # 压缩包分支：解压后把包内「受支持类型」的文件展开为独立候选，
        # 与普通文件一同进入并行解析 → 逐文件确认入库流程；
        # 包内不受支持的类型（如 .json/.tsv）直接忽略，仅记录提示。
        if _is_archive_file(filename):
            _progress_step(
                progress_id,
                stage="解压压缩包",
                current_file=filename,
                message=f"正在解压压缩包：{filename}",
            )
            # base_index 用「已收集候选数」而非外层文件序号 idx：
            # 压缩包会展开出多个候选，若用 idx，包内第 2 个文件会与下一个
            # 普通文件撞号，前端按 index 排序/定位时会出现错位。
            try:
                archive_candidates, skipped_items, archive_error = await _expand_archive_to_candidates(
                    file, base_index=len(candidates), progress_id=progress_id,
                    reserved_names=reserved_names,
                )
            except Exception as e:
                # 兜底：_expand_archive_to_candidates 内部已捕获 UploadError 与
                # 一般异常，但解压库可能抛出未预期异常（如磁盘满、权限错误）。
                # 不兜底会让整个 /upload_file_session 请求 500，同批其他文件
                # 也无法提交，用户只看到「服务器内部错误」。
                logger.exception(f"expand archive failed: {filename}, {e}")
                archive_candidates, skipped_items, archive_error = [], [], f"解压失败: {e}"
            archive_skipped.extend(skipped_items)
            if archive_error:
                parse_result = {
                    "filename": filename,
                    "_upload_index": idx,
                    "error_info": f"解析失败: {archive_error}",
                }
                _pending_add_parse_result(task_id, parse_result)
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=False,
                    message=parse_result["error_info"],
                )
            elif not archive_candidates:
                # 解压成功但包内没有受支持的文件：给出明确提示而非静默成功
                parse_result = {
                    "filename": filename,
                    "_upload_index": idx,
                    "error_info": f"解析失败: 压缩包内无可支持的文件"
                                  f"（已忽略 {len(skipped_items)} 个不支持的文件）",
                }
                _pending_add_parse_result(task_id, parse_result)
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=False,
                    message=parse_result["error_info"],
                )
            else:
                candidates.extend(archive_candidates)
                # 登记展开出的文件名，供后续压缩包/普通文件避让重名
                for item in archive_candidates:
                    reserved_names.add(os.path.basename(item["filename"]).lower())
                # 不在此处标记压缩包完成：包内候选的实际解析尚未开始，
                # 由 _run_upload_file_session 在包内候选全部解析结束后汇总触发，
                # 避免「解压成功即完成」的进度与真实解析结果不符。
                _progress_step(
                    progress_id,
                    stage="解压压缩包",
                    current_file=filename,
                    message=f"压缩包解压完成：{len(archive_candidates)} 个文件待解析"
                            + (f"，已忽略 {len(skipped_items)} 个不支持的文件" if skipped_items else ""),
                )
            continue
        try:
            file_ext = _validate_upload_extension(filename)
            _progress_step(
                progress_id,
                stage="保存文件",
                current_file=filename,
                message=f"正在保存文件：{filename}",
            )
            # 归属判断用 resolve() + is_relative_to()，避免字符串前缀绕过
            try:
                disk_path = str(resolve_under(upload_file_dir, filename))
            except UploadError:
                disk_path = ""
            disk_exists = bool(disk_path) and os.path.exists(disk_path)
            disk_size_match = (disk_exists and os.path.getsize(disk_path) == file.size)
            if disk_exists and disk_size_match:
                logger.info(f"[/upload_file_session] reuse existing disk file: {disk_path}")
                file_path, file_size = disk_path, os.path.getsize(disk_path)
                file.file.close()
            else:
                try:
                    file_path, file_size = await _save_upload_file_to_disk(file, file_ext)
                finally:
                    file.file.close()
            candidates.append({
                # 与压缩包分支保持一致：index 取「已收集候选数」，
                # 保证展开后的候选序号全局唯一且连续
                "index": len(candidates),
                "_upload_index": len(candidates),
                "filename": filename,
                "file_path": file_path,
                "file_size": file_size,
            })
            reserved_names.add(os.path.basename(filename).lower())
        except UploadError as e:
            parse_result = {
                "filename": filename,
                "_upload_index": idx,
                "error_info": f"解析失败: {e.error_info}",
            }
            _pending_add_parse_result(task_id, parse_result)
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=parse_result["error_info"],
            )
            if tracker is not None:
                tracker.file_done(f"failed:{filename}")
        except Exception as e:
            logger.exception(f"[/upload_file_session] save failed for {filename}: {e}")
            parse_result = {
                "filename": filename,
                "_upload_index": idx,
                "error_info": f"解析失败: {e}",
            }
            _pending_add_parse_result(task_id, parse_result)
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=parse_result["error_info"],
            )
            if tracker is not None:
                tracker.file_done(f"failed:{filename}")

    if candidates:
        asyncio.create_task(_run_upload_file_session(
            task_id, candidates, knowledge_name, force_reprocess_set, progress_id, tracker
        ))
    else:
        snapshot = _pending_snapshot(task_id) or {}
        failed = snapshot.get("failed_files", 0)
        _pending_finish(task_id, "error", f"解析任务失败：{failed} 个文件保存失败")
        _progress_finish(progress_id, success=False, message=f"解析任务失败：{failed} 个文件保存失败")

    return JSONResponse(content={
        "task_id": task_id,
        "message": "解析任务已启动",
        # 压缩包内被忽略的不支持文件，供前端提示，不影响任务本身
        "archive_skipped": archive_skipped,
    })
