"""上传文件写盘、多模态分流与解析服务。"""

import asyncio
import os
import shutil
import time
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import List, Optional

from fastapi import UploadFile
from loguru import logger
from mx_rag.graphrag.multimodal import MultimodalPrepare

from .archive_processing import (
    MAX_ARCHIVE_TOTAL_SIZE,
    _plan_archive_parse,
    _recursive_extract,
)
from .audio_processing import _process_audio_to_documents
from .documents import _load_and_split_documents, _log_split_chunks, _prepare_texts_and_metadata, _annotate_media_documents
from .ingest import (
    _TASK_PROGRESS,
    _TASK_PROGRESS_LOCK,
    _progress_file_done,
    _progress_step,
)
from .ingestion_service import (
    _ingest_file,
    _ingest_state,
    _split_long_documents,
    get_embedding_long_split_limit,
)
from .multimodal_processing import (
    _check_multimodal_needed,
    _get_multimodal_config,
    _process_image_to_md,
    _process_image_via_mineru,
)
from .resources import get_knowledge_db
from .runtime import _config_manager
from .upload_utils import (
    UploadError,
    VIDEO_EXTENSIONS,
    _UPLOAD_MAX_FILE_SIZE,
    _archive_temp_path,
    _is_audio_file,
    _is_image_file,
    _is_video_file,
    _validate_upload_extension,
    resolve_under,
    upload_file_dir,
)
from .long_video import get_long_video_client
from .video_processing import (
    VideoServiceTimeoutError,
    _process_long_video_to_documents,
    _process_video_to_documents,
    _save_upload_file_stream,
)


# 视频上传并发控制（可通过环境变量 VIDEO_UPLOAD_CONCURRENCY 调整）
VIDEO_UPLOAD_CONCURRENCY = int(os.environ.get("VIDEO_UPLOAD_CONCURRENCY", "3"))
_video_upload_semaphore = asyncio.Semaphore(VIDEO_UPLOAD_CONCURRENCY)

# 长视频端到端观测锚点：file_path -> 进入 LV-Service 的时刻（time.time()）。
# 解析阶段写入 → parse_result 携带（lv_e2e_start_ts / lv_parse_done_ts）→
# 入库完成时结算 [LV-E2E-INGEST] 总耗时（含解析、人工确认等待、入库三个分项）。
_LV_PARSE_START_TS: dict = {}

# ── 批量上传并行控制 ──
# 解析阶段并行度：限制同时解析（VLM/MinerU/切分）的文件数，防止内存/VLM服务过载
# 可通过环境变量 PARSE_CONCURRENCY 调整
PARSE_CONCURRENCY = int(os.environ.get("PARSE_CONCURRENCY", "4"))
_parse_semaphore = asyncio.Semaphore(PARSE_CONCURRENCY)


def _allocate_unique_name(dest_fn: str, used_names: set) -> str:
    """为目标文件名分配唯一名称（小写不敏感），并登记到 used_names。

    同名（内容不同）时追加序号：a.pdf → a_1.pdf → a_2.pdf。
    用于跨压缩包 / 与同批普通文件避让重名，避免后写入覆盖先写入的内容。
    """
    candidate = dest_fn
    if candidate.lower() in used_names:
        stem, suffix = os.path.splitext(dest_fn)
        seq = 1
        while f"{stem}_{seq}{suffix}".lower() in used_names:
            seq += 1
        candidate = f"{stem}_{seq}{suffix}"
    used_names.add(candidate.lower())
    return candidate


def _should_skip_existing_ingest(knowledge_name: str, doc_name: str,
                                 force_reprocess: bool = False) -> bool:
    """Skip only healthy/legacy docs; partial ingest must be retried."""
    if force_reprocess:
        return False
    return _ingest_state(knowledge_name, doc_name) != "partial"


# ── 分阶段并行：解析阶段（可并行）与入库阶段（需串行） ──
async def _parse_file_from_disk(file_path: str, file_size: int, knowledge_name: str,
                                 original_name: str = None,
                                 force_reprocess: bool = False,
                                 progress_id: Optional[str] = None,
                                 preprocessed_md: str = None) -> dict:
    """解析阶段：从磁盘文件执行多模态预处理、加载切分、准备文本元数据、检查重复。

    纯解析操作，无共享资源竞争，可并行调用（受 _parse_semaphore 限流）。
    返回 dict：
        - 成功: {filename, file_obj, texts, meta_data, docs, skipped, error_info=None}
        - 跳过(已入库): {filename, ..., skipped=True, error_info=None}
        - 失败: {filename, error_info="解析失败: ..."}

    Args:
        force_reprocess: True 时跳过 check_document_exist 检查，强制重新处理。
            用于用户在前端确认对重复文件重新执行构建流程的场景。
    """
    filename = original_name or os.path.basename(file_path)
    result = {
        "filename": filename,
        "error_info": None,
        "skipped": False,
        "force_reprocess": force_reprocess,
    }
    parse_started = time.perf_counter()
    parse_metrics = {}
    try:
        _progress_step(
            progress_id,
            stage="多模态预处理",
            current_file=filename,
            message=f"正在预处理文件：{filename}",
        )
        # 3. 多模态预处理（视频直接生成 docs；图片/文档更新 file_path）
        original_path = file_path
        result["original_path"] = original_path
        stage_started = time.perf_counter()
        if preprocessed_md:
            logger.info(f"[_parse_file_from_disk] use preprocessed markdown: "
                        f"original={file_path}, md={preprocessed_md}")
            file_path, docs = preprocessed_md, None
        else:
            multimodal_fallback = {}
            file_path, docs = await _process_multimodal_upload(
                file_path, file_size, fallback_info=multimodal_fallback
            )
            fallback_reason = multimodal_fallback.get("reason")
            if fallback_reason:
                parse_metrics["multimodal_fallback"] = fallback_reason
                logger.warning(f"[{filename}] 多模态解析已降级为普通解析: {fallback_reason}")
            # 长视频端到端锚点接取：进入 LV-Service 的时刻（视频分支才有；文档/图片分支为 None）
            _lv_start_ts = _LV_PARSE_START_TS.pop(original_path, None) or _LV_PARSE_START_TS.pop(file_path, None)
            if _lv_start_ts is not None:
                result["lv_e2e_start_ts"] = _lv_start_ts
                result["lv_parse_done_ts"] = time.time()  # 解析阶段（含LV分段+VLM描述）完成时刻
        parse_metrics["multimodal_preprocess_seconds"] = round(
            time.perf_counter() - stage_started, 3,
        )
        file_obj = Path(file_path)
        # 判断是否为多模态转换生成的 md（pdf/pptx/docx/xls/xlsx/图片/音频 → {stem}.md）：
        # 是则切分参数使用「通用文档」组（与界面默认分组对齐），直接上传的 .md 仍用 Markdown 组
        converted_md = (
            Path(file_path).suffix.lower() == ".md"
            and Path(original_path).suffix.lower() != ".md"
        )

        # 4. 加载并切分文档（视频分支跳过，docs 已就绪）
        #    _load_and_split_documents 是同步阻塞操作，用 to_thread 避免阻塞事件循环
        if docs is None:
            stage_started = time.perf_counter()
            _progress_step(
                progress_id,
                stage="解析切分",
                current_file=filename,
                message=f"正在加载并切分文档：{filename}",
            )
            docs = await asyncio.to_thread(_load_and_split_documents, file_obj, converted_md)
            parse_metrics["load_and_split_seconds"] = round(
                time.perf_counter() - stage_started, 3,
            )

        _annotate_media_documents(docs, original_path)

        # 超长片段必须在准备 texts/meta_data 前拆分，保证 docs、texts、meta_data
        # 和图谱 raw_text 使用同一批片段；否则只拆嵌入文本会造成图谱与向量不一致。
        docs_before_long_split = len(docs)
        split_limit = get_embedding_long_split_limit()
        parse_metrics["long_chunk_split_limit_chars"] = split_limit
        docs, split_doc_count = _split_long_documents(docs, split_limit)
        if split_doc_count:
            logger.warning(
                "[超长片段拆分] file={}, {} 段中 {} 段超长，拆分后共 {} 段",
                filename, docs_before_long_split, split_doc_count, len(docs),
            )
            parse_metrics["long_chunk_split_doc_count"] = split_doc_count
            parse_metrics["chunk_count_before_long_split"] = docs_before_long_split

        # 5. 验证埋点
        _log_split_chunks(docs)

        # 6. 准备文本与元数据
        _progress_step(
            progress_id,
            stage="准备入库数据",
            current_file=filename,
            message=f"正在整理文本片段：{filename}",
        )
        stage_started = time.perf_counter()
        texts, meta_data = _prepare_texts_and_metadata(docs)
        parse_metrics["prepare_ingest_data_seconds"] = round(
            time.perf_counter() - stage_started, 3,
        )
        parse_metrics["chunk_count"] = len(docs)
        parse_metrics["text_character_count"] = sum(len(text) for text in texts)
        if not texts:
            result["error_info"] = "解析失败: 文件未产生有效文本片段，请检查文件内容"
            return result

        # 7. 检查文件是否已入库（force_reprocess=True 时跳过检查，强制重处理）
        if not force_reprocess:
            knowledge_db = get_knowledge_db(knowledge_name)
            db_exists = knowledge_db.check_document_exist(os.path.basename(file_path))
            logger.info(f"[_parse_file_from_disk] check_document_exist: "
                        f"file={os.path.basename(file_path)}, "
                        f"db_exists={db_exists}, "
                        f"force_reprocess={force_reprocess}")
            if db_exists:
                doc_name = os.path.basename(file_path)
                if _should_skip_existing_ingest(knowledge_name, doc_name, force_reprocess):
                    logger.warning(f"[_parse_file_from_disk] file {doc_name} "
                                   f"exists in knowledge db, skip ingest")
                    result["skipped"] = True
                    result["info"] = "文件已在知识库中存在，已跳过处理（如需重新处理，请在上传时勾选确认）"
                    return result
                logger.warning(
                    f"[_parse_file_from_disk] partial ingest detected for {doc_name}; "
                    "will clean residue and retry instead of skipping"
                )
                force_reprocess = True
                result["force_reprocess"] = True
            logger.info(f"[_parse_file_from_disk] file {os.path.basename(file_path)} "
                        f"not in knowledge db, proceed to ingest")
        else:
            logger.info(f"[_parse_file_from_disk] force_reprocess=True, "
                        f"skip check_document_exist for {os.path.basename(file_path)}")

        result["file_obj"] = file_obj
        result["texts"] = texts
        result["meta_data"] = meta_data
        result["docs"] = docs
        return result
    except UploadError as e:
        result["error_info"] = f"解析失败: {e.error_info}"
        return result
    except Exception as e:
        logger.exception(f"parse stage failed for {filename}: {e}")
        result["error_info"] = f"解析失败: {e}"
        return result
    finally:
        parse_metrics["parse_total_seconds"] = round(time.perf_counter() - parse_started, 3)
        result["metrics"] = parse_metrics
        logger.info("[PERF] parse file={} metrics={}", filename, parse_metrics)


async def _save_upload_file_to_disk(file: UploadFile, file_ext: str):
    """将上传文件保存到磁盘，返回 (file_path, file_size)。
    视频走流式写入，非视频走内存校验后写盘。
    支持文件夹上传：file.filename 可能含相对路径（如 subdir/file.txt），自动创建子目录。
    """
    # 校验路径归属：resolve() + is_relative_to()，能正确处理 ..、绝对路径
    # 与符号链接；不能用字符串前缀比较（`/data/files_evil` 会误通过）。
    target_path = resolve_under(upload_file_dir, file.filename)
    file_path = str(target_path)
    file_dir = os.path.dirname(file_path)
    if file_dir and not os.path.exists(file_dir):
        os.makedirs(file_dir, exist_ok=True)
    elif not os.path.exists(upload_file_dir):
        os.makedirs(upload_file_dir)
    if file_ext in VIDEO_EXTENSIONS:
        # 视频文件：流式分块写入，上限 2GB
        try:
            file_size = await _save_upload_file_stream(file, file_path)
        except ValueError as e:
            raise UploadError(HTTPStatus.BAD_REQUEST, str(e))
    else:
        # 非视频文件：先读入内存→校验大小→写盘，避免超限文件写盘残留
        contents = file.file.read()
        file_size = len(contents)
        if file_size > _UPLOAD_MAX_FILE_SIZE:
            raise UploadError(HTTPStatus.BAD_REQUEST, "File size exceeds limit (max 50MB)")
        with open(file_path, "wb") as f:
            f.write(contents)
    return file_path, file_size


async def _process_multimodal_upload(file_path: str, file_size: int,
                                     fallback_info: Optional[dict] = None):
    """多模态预处理：视频直接返回 Document 列表；图片/文档返回更新后的 file_path。

    返回 (file_path, docs)，docs 非 None 表示已直接生成（视频分支），跳过后续 Loader。
    ``fallback_info`` 非 None 时，若多模态解析失败并降级为普通 Loader，会写入
    ``{"reason": "..."}`` 供上层记录 multimodal_fallback 指标。
    """
    def _record_fallback(reason: str) -> None:
        if fallback_info is not None:
            fallback_info["reason"] = str(reason)
    if not _check_multimodal_needed(file_path):
        return file_path, None

    if _is_video_file(file_path):
        # 长视频新链路（KTS 语义分段，集成 RFC v0.9 §4.1）：service_url 已配置时
        # 接管全部视频格式；未配置时走旧视频分支（废弃保留），无 enabled 开关
        if get_long_video_client() is not None:
            if _video_upload_semaphore.locked():
                raise UploadError(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    f"Video upload concurrency limit reached (max {VIDEO_UPLOAD_CONCURRENCY}), please retry later",
                )
            async with _video_upload_semaphore:
                _t_lv0 = time.time()
                # 端到端锚点：记录进入 LV-Service 的时刻，供入库完成时结算总耗时
                # （[LV-E2E-INGEST] 行；跨"解析"与"确认入库"两阶段经 parse_result 传递）
                _LV_PARSE_START_TS[file_path] = _t_lv0
                try:
                    docs = await _process_long_video_to_documents(file_path, file_size)
                except Exception:
                    _LV_PARSE_START_TS.pop(file_path, None)  # 失败清锚点，避免残留误导
                    raise
                logger.info(
                    f"long-video-to-documents completed, {len(docs)} segments from: {file_path}, "
                    f"[LV-PIPELINE] stage_elapsed_sec(长视频分支编排总耗时:LV-Service分段+VLM段描述)={time.time() - _t_lv0:.1f}"
                )
                return file_path, docs
        # 旧视频分支（废弃保留）：并发控制：信号量已占满时直接拒绝
        if _video_upload_semaphore.locked():
            raise UploadError(
                HTTPStatus.TOO_MANY_REQUESTS,
                f"Video upload concurrency limit reached (max {VIDEO_UPLOAD_CONCURRENCY}), please retry later",
            )
        try:
            async with _video_upload_semaphore:
                docs = await _process_video_to_documents(file_path, file_size)
        except VideoServiceTimeoutError:
            raise UploadError(HTTPStatus.GATEWAY_TIMEOUT, "Video processing service timeout, please retry later")
        if docs is None:
            raise UploadError(HTTPStatus.BAD_GATEWAY, "Video processing service failed, please retry later")
        if not docs:
            raise UploadError(HTTPStatus.BAD_REQUEST, "Video processing produced no valid content")
        logger.info(f"video-to-documents completed, {len(docs)} segments from: {file_path}")
        return file_path, docs

    if _is_audio_file(file_path):
        # 音频分支：ASR 语音转写 → 返回 .md 转写稿路径（docs=None），
        # 后续由 _parse_file_from_disk 走常规 Loader/Splitter 切分 → 预览 → 入库 → 图谱
        transcript_path = await _process_audio_to_documents(file_path, file_size)
        return transcript_path, None

    if _is_image_file(file_path):
        # 图片分支：根据 image_parser 配置分流（默认 mineru，可回滚为 vlm）
        # 注：image_parser 为内部配置，前端不暴露，仅后端控制独立图片文件的解析引擎选择
        mm_cfg = _config_manager.get_multimodal_config()
        image_parser = mm_cfg.get("image_parser", "vlm")
        md_path = None
        if image_parser == "mineru":
            # 新链路：MinerU 解析（复用 8382 服务）
            md_path = await _process_image_via_mineru(file_path)
            if md_path:
                logger.info(f"image-to-markdown (MinerU) completed, using: {md_path}")
                return md_path, None
            # MinerU 失败 → 降级到 VLM 兜底
            logger.warning("MinerU image parsing failed, fallback to VLM")
            md_path = await _process_image_to_md(file_path)
            if md_path:
                logger.info(f"image-to-markdown (VLM fallback) completed, using: {md_path}")
                return md_path, None
        else:
            # 原链路：VLM 多轮推理（保持现有行为）
            md_path = await _process_image_to_md(file_path)
            if md_path:
                logger.info(f"image-to-markdown completed, using: {md_path}")
                return md_path, None
        # 终极兜底：ImageLoader base64 入库
        logger.warning("image-to-markdown failed, fallback to ImageLoader (base64)")
        _record_fallback("图片多模态解析失败，已降级为 ImageLoader base64")
        return file_path, None

    # 文档分支：Mineru 解析 + VLM caption
    #    multimodal_prepare.extract 是同步阻塞操作，用 to_thread 避免阻塞事件循环
    try:
        # 每次解析使用独立子目录；MultimodalConfig 只扫描该新目录，历史残留不会污染本次解析
        multimodal_config = _get_multimodal_config(run_subfolder_prefix="parse")
        per_file_output = multimodal_config.output_folder
        try:
            multimodal_prepare = MultimodalPrepare(multimodal_config)
            await asyncio.to_thread(multimodal_prepare.extract, [file_path])
            output_folder = per_file_output
            md_files = [str(p) for p in Path(output_folder).rglob("*.md")]
            if md_files:
                # 按 basename 精确匹配本次上传文件对应的 .md，避免取到 output_folder 中
                # 上一次解析遗留的历史 .md 文件（output_folder 为共享目录，不会自动清理）
                expected_md_name = Path(file_path).stem + ".md"
                matched = [m for m in md_files if Path(m).name == expected_md_name]
                if matched:
                    selected_md = matched[0]
                    logger.info(f"multimodal parsing completed, using markdown: {selected_md} "
                                f"(matched by filename, total candidates: {len(md_files)})")
                else:
                    # 兜底：MinerU 偶发将 md 命名为 full_dump/model_output 等通用名时，
                    # 取 output_folder 下最新修改的 .md（按 mtime 排序）
                    md_files_by_mtime = sorted(md_files, key=lambda p: os.path.getmtime(p), reverse=True)
                    selected_md = md_files_by_mtime[0]
                    logger.warning(
                        f"multimodal parsing completed but no md matched '{expected_md_name}', "
                        f"using latest by mtime: {selected_md}, all candidates: {md_files}"
                    )
                # 复制解析结果到持久化目录，避免临时目录清理后丢失
                target_md = os.path.splitext(file_path)[0] + ".md"
                shutil.copy2(selected_md, target_md)
                # Markdown 中的图片引用仍使用 images/<name>。解析临时目录会在
                # finally 中删除，因此把图片资产复制到上传目录下的持久化资产区，
                # 供 _infer_image_metadata 在入库和后续检索时恢复 asset_path。
                asset_root = os.path.join(upload_file_dir, "_multimodal_assets", Path(per_file_output).name)
                copied_assets = 0
                for asset in Path(per_file_output).rglob("*"):
                    if not asset.is_file() or asset.suffix.lower() not in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
                        continue
                    relative_asset = asset.relative_to(per_file_output)
                    destination = Path(asset_root) / relative_asset
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(asset, destination)
                    copied_assets += 1
                logger.info(
                    f"multimodal assets persisted: root={asset_root}, count={copied_assets}"
                )
                logger.info(f"multimodal markdown copied to: {target_md}")
                return target_md, None
            logger.warning("multimodal parsing produced no markdown, fallback to normal parsing")
            _record_fallback("多模态解析未产生 Markdown，已降级为普通 Loader")
        finally:
            # 清理 per-file 临时目录，防止长期累积触发 SecDirCheck 限制
            shutil.rmtree(per_file_output, ignore_errors=True)
    except Exception as e:
        logger.error(f"multimodal parsing failed, fallback to normal parsing: {e}")
        _record_fallback(f"多模态解析失败，已降级为普通 Loader: {e}")
    return file_path, None


async def _extract_archive(file: UploadFile, knowledge_name: str, ingest_mode: str = "auto",
                           progress_id: Optional[str] = None) -> tuple:
    """解压压缩包并对包内合规文件执行解析，返回每个解压文件的解析结果列表。

    Args:
        ingest_mode: "auto"=解析后直接入库（原行为）；"manual"=仅解析不入库，
            返回 (results, pending_parse_results)，由 upload_file 暂存供前端确认。

    Returns:
        (results, pending_parse_results)：results 为展示用结果列表（含压缩包头部信息）；
        pending_parse_results 为待入库的 parse_result 列表（manual 模式非空，auto 模式为空）。
    """
    results = []
    pending_parse_results = []
    temp_dir = None
    try:
        temp_dir, archive_path = _archive_temp_path(file.filename)
        content = await file.read()
        with open(archive_path, "wb") as f:
            f.write(content)
        file.file.close()

        # 安全校验 + 递归解压（支持嵌套压缩包与目录结构，安全限制跨层累计）
        _recursive_extract(archive_path, temp_dir, 0)

        # 遍历解压后的文件（排除压缩包本身；嵌套压缩包已被递归解压并删除）
        extracted_files = []
        for root, dirs, files in os.walk(temp_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                if os.path.abspath(fpath) == os.path.abspath(archive_path):
                    continue
                extracted_files.append(fpath)

        if not extracted_files:
            results.append({
                "file": file.filename,
                "info": None,
                "error_info": "压缩包内无可支持的文件",
            })
            return results, pending_parse_results

        # 解析规划：内容去重（跨嵌套层）+ 目标文件名预分配（防并行重名竞态）
        parse_plans, skipped_files = _plan_archive_parse(extracted_files)
        if progress_id and parse_plans:
            with _TASK_PROGRESS_LOCK:
                rec = _TASK_PROGRESS.get(progress_id)
                if rec:
                    rec["total_files"] = int(rec.get("total_files", 0)) + max(len(parse_plans) - 1, 0)
                    rec["updated_at"] = time.time()

        # 对每个规划文件执行解析（并行解析阶段 + 串行入库阶段）
        parse_tasks = []
        for fpath, dest_fn in parse_plans:
            # 解析阶段：并行执行（受 _parse_semaphore 限流）；目标文件名已在规划阶段
            # 预分配唯一，拷贝不再做检查-改名，天然无竞态
            async def _parse_one(fp=fpath, fn=dest_fn):
                async with _parse_semaphore:
                    _progress_step(
                        progress_id,
                        stage="解析切分",
                        current_file=fn,
                        message=f"正在解析压缩包内文件：{fn}",
                    )
                    # 拷贝到上传目录（与 _upload_file_from_path 步骤2一致）
                    # 压缩包内文件名同样不可信：统一走 resolve_under 做路径归属校验
                    dest_path = str(resolve_under(upload_file_dir, fn))
                    dest_dir = os.path.dirname(dest_path)
                    if dest_dir and not os.path.exists(dest_dir):
                        os.makedirs(dest_dir, exist_ok=True)
                    if os.path.abspath(fp) != os.path.abspath(dest_path):
                        shutil.copy2(fp, dest_path)
                    file_size = os.path.getsize(dest_path)
                    parse_result = await _parse_file_from_disk(
                        dest_path, file_size, knowledge_name, fn, progress_id=progress_id
                    )
                    if ingest_mode == "manual":
                        _progress_file_done(
                            progress_id,
                            filename=fn,
                            success=parse_result.get("error_info") is None,
                            message=parse_result.get("error_info") or f"解析完成：{fn}",
                        )
                    return parse_result

            parse_tasks.append(_parse_one())

        # 并行解析所有合规文件
        parse_results = await asyncio.gather(*parse_tasks) if parse_tasks else []

        # 串行入库（_ingest_lock 保护，防止 pipeline 共享资源竞争）或仅暂存（manual 模式）
        sub_succeeded = 0
        ingest_results = []
        for pr in parse_results:
            if ingest_mode == "manual":
                # 仅解析：结果暂存，由前端确认后统一入库
                pending_parse_results.append(pr)
                if pr.get("error_info"):
                    ingest_results.append({"file": pr.get("filename"), "info": None,
                                           "error_info": pr.get("error_info")})
                elif pr.get("skipped"):
                    ingest_results.append({"file": pr.get("filename"),
                                           "info": pr.get("info"), "error_info": None})
                else:
                    ingest_results.append({"file": pr.get("filename"),
                                           "info": "解析完成，待确认入库", "error_info": None})
                    sub_succeeded += 1
            else:
                ir = await _ingest_file(pr, knowledge_name, progress_id=progress_id)
                ingest_results.append(ir)
                if ir.get("info") and not ir.get("error_info"):
                    sub_succeeded += 1

        results.extend(skipped_files)
        results.extend(ingest_results)

        results.insert(0, {
            "file": file.filename,
            "info": f"archive extracted: {sub_succeeded}/{len(extracted_files)} succeeded",
            "error_info": None,
            "archive_details": True,
        })
    except UploadError as e:
        results.append({"file": file.filename, "info": None, "error_info": e.error_info})
    except Exception as e:
        logger.exception(f"解压压缩包 {file.filename} 失败: {e}")
        results.append({"file": file.filename, "info": None, "error_info": f"解压失败: {e}"})
    finally:
        try:
            file.file.close()
        except Exception:
            pass
        # 清理临时解压目录（含读取/写盘/临时目录初始化失败路径）
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    return results, pending_parse_results


async def _expand_archive_to_candidates(file: UploadFile, base_index: int = 0,
                                        progress_id: Optional[str] = None,
                                        reserved_names: Optional[set] = None) -> tuple:
    """把压缩包展开为「候选文件列表」，供两阶段（流式会话）解析流程复用。

    与 `_extract_archive` 的区别：本函数只做「解压 + 规划 + 拷贝到上传目录」，
    不执行解析与入库，返回的每个候选与 `/upload_file_session` 中普通文件的候选结构一致，
    由调用方统一交给 `_run_upload_file_session` 并行解析、逐文件确认入库。

    压缩包内不受支持的文件类型（如 .json/.tsv）直接忽略，不产生候选也不报错，
    仅通过 skipped 列表回传，便于前端提示「已忽略 N 个不支持的文件」。

    Args:
        file: 上传的压缩包（zip/tar/gz/tgz）。
        base_index: 候选起始序号，用于与同批次其他文件的展示顺序保持一致。
        progress_id: 进度任务 id，透传给 _progress_step 使「解压压缩包」阶段可见。
        reserved_names: 已占用的目标文件名（小写），用于跨压缩包/与同批普通文件
            避让重名，避免后解压的覆盖先写入的内容。

    Returns:
        (candidates, skipped, error_info)：
          candidates: [{index, _upload_index, filename, file_path, file_size, from_archive}]
          skipped:    [{file, reason}] —— 被忽略的不支持/重复文件
          error_info: 解压失败时的错误信息，成功为 None
    """
    candidates: List[dict] = []
    skipped: List[dict] = []
    archive_name = file.filename
    # 临时目录由服务端命名，避免客户端文件名参与路径拼接
    temp_dir = os.path.join(upload_file_dir, "_temp_archive", uuid.uuid4().hex)
    os.makedirs(temp_dir, exist_ok=True)
    # 保留原始文件名（仅做路径归属校验后取 basename）：
    # .gz 单文件解压时内层文件名取自压缩包自身的 stem，若这里统一改名为
    # archive.gz，解压产物会变成没有扩展名的 archive，后续扩展名校验必然失败。
    safe_archive_name = os.path.basename(archive_name.replace("\\", "/")) or "archive"
    archive_path = os.path.join(temp_dir, safe_archive_name)
    try:
        # 流式写盘：压缩包本身可能很大（视频/图片素材包），
        # 一次性 read() 会把整个包读进内存，容易 OOM。
        # 复用视频分支的流式写入（分块 + 大小上限），上限放宽到压缩包限制。
        try:
            await _save_upload_file_stream(file, archive_path,
                                           max_size=MAX_ARCHIVE_TOTAL_SIZE)
        except ValueError as e:
            raise UploadError(HTTPStatus.BAD_REQUEST, str(e))
        file.file.close()

        _progress_step(
            progress_id,
            stage="解压压缩包",
            current_file=archive_name,
            message=f"正在解压压缩包：{archive_name}",
        )
        # 安全校验 + 递归解压（支持嵌套压缩包与目录结构，安全限制跨层累计）
        _recursive_extract(archive_path, temp_dir, 0)

        extracted_files = []
        for root, _dirs, files in os.walk(temp_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                if os.path.abspath(fpath) == os.path.abspath(archive_path):
                    continue
                extracted_files.append(fpath)

        if not extracted_files:
            return [], [], f"压缩包 {archive_name} 内无可支持的文件"

        # 解析规划：内容去重（跨嵌套层）+ 目标文件名预分配（防并行重名竞态）；
        # 不支持的类型在此被过滤进 skipped_files
        parse_plans, skipped_files = _plan_archive_parse(extracted_files)
        for item in skipped_files:
            skipped.append({"file": item.get("file"), "reason": item.get("error_info")})

        # 包内文件全部为不支持类型（或全部内容重复）时，明确报错而非静默返回空候选，
        # 否则调用方会误判为「解压成功但无文件」，用户看不到任何原因
        if not parse_plans:
            return [], skipped, (
                f"压缩包 {archive_name} 内无可支持的文件"
                f"（共 {len(extracted_files)} 个文件，已忽略 {len(skipped)} 个）"
            )

        upload_dir_abs = os.path.abspath(upload_file_dir)
        # 跨压缩包 / 与同批普通文件避让重名：_plan_archive_parse 只在本包内去重，
        # 同批两个压缩包含同名文件、或压缩包与普通文件同名时，后写入会覆盖先写入，
        # 导致两个候选指向同一路径、内容丢一份。这里在拷贝前统一分配唯一目标名。
        used_names = set(reserved_names or ())
        for offset, (src_path, dest_fn) in enumerate(parse_plans):
            dest_fn = _allocate_unique_name(dest_fn, used_names)
            dest_path = os.path.abspath(os.path.normpath(os.path.join(upload_file_dir, dest_fn)))
            if not dest_path.startswith(upload_dir_abs):
                skipped.append({"file": dest_fn, "reason": "非法文件路径，已忽略"})
                continue
            dest_dir = os.path.dirname(dest_path)
            if dest_dir and not os.path.exists(dest_dir):
                os.makedirs(dest_dir, exist_ok=True)
            if os.path.abspath(src_path) != os.path.abspath(dest_path):
                shutil.copy2(src_path, dest_path)
            candidates.append({
                "index": base_index + offset,
                "_upload_index": base_index + offset,
                "filename": dest_fn,
                "file_path": dest_path,
                "file_size": os.path.getsize(dest_path),
                "from_archive": archive_name,
            })

        logger.info(
            f"archive expanded: archive={archive_name}, candidates={len(candidates)}, "
            f"skipped={len(skipped)}"
        )
        return candidates, skipped, None
    except UploadError as e:
        return [], skipped, e.error_info
    except Exception as e:
        logger.exception(f"解压压缩包 {archive_name} 失败: {e}")
        return [], skipped, f"解压失败: {e}"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


async def _upload_file_from_path(src_path: str, knowledge_name: str, original_name: str = None):
    """处理已在磁盘上的文件（兼容接口），返回 (filename, result_info, error_info)。

    内部调用分阶段函数：解析阶段 → 入库阶段。
    """
    filename = original_name or os.path.basename(src_path)
    logger.info(f"processing extracted file: {filename}, knowledge_name: {knowledge_name}")
    try:
        # 1. 校验扩展名
        _validate_upload_extension(filename)

        # 2. 拷贝到上传目录
        dest_path = str(resolve_under(upload_file_dir, filename))
        dest_dir = os.path.dirname(dest_path)
        if dest_dir and not os.path.exists(dest_dir):
            os.makedirs(dest_dir, exist_ok=True)
        if os.path.abspath(src_path) != os.path.abspath(dest_path):
            shutil.copy2(src_path, dest_path)
        file_size = os.path.getsize(dest_path)

        # 解析阶段 + 入库阶段
        parse_result = await _parse_file_from_disk(dest_path, file_size, knowledge_name, filename)
        ingest_result = await _ingest_file(parse_result, knowledge_name)
        return ingest_result.get("file", filename), ingest_result.get("info"), ingest_result.get("error_info")
    except UploadError as e:
        return filename, None, e.error_info
    except Exception as e:
        logger.exception(f"unexpected error when processing file {filename}: {e}")
        return filename, None, f"unexpected error: {e}"


async def _upload_single_file(file: UploadFile, knowledge_name: str):
    """处理单个文件的上传入库（兼容接口），返回 (filename, result_info, error_info)。

    内部调用分阶段函数：解析阶段 → 入库阶段。
    批量上传请直接使用 upload_file 入口（支持并行解析）。
    """
    logger.info(f"start to upload file: {file.filename}, knowledge_name: {knowledge_name}")
    try:
        # 1. 校验扩展名
        file_ext = _validate_upload_extension(file.filename)

        # 2. 保存文件到磁盘
        try:
            file_path, file_size = await _save_upload_file_to_disk(file, file_ext)
        except UploadError:
            raise
        except Exception as e:
            logger.error(f"write file {file.filename} failed: {e}")
            raise UploadError(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong when upload file")
        finally:
            file.file.close()

        # 解析阶段 + 入库阶段
        parse_result = await _parse_file_from_disk(file_path, file_size, knowledge_name, file.filename)
        ingest_result = await _ingest_file(parse_result, knowledge_name)
        return ingest_result.get("file", file.filename), ingest_result.get("info"), ingest_result.get("error_info")
    except UploadError as e:
        return file.filename, None, e.error_info
    except Exception as e:
        logger.exception(f"unexpected error when upload file {file.filename}: {e}")
        return file.filename, None, f"unexpected error: {e}"
