"""解析结果写入向量库并构建知识图谱的入库服务。"""

import asyncio
import os
import time
from typing import List, Optional

from loguru import logger

from mx_rag.utils import Lang
from mx_rag.utils.file_operate import write_jsonl_to_file

from .ingest import _progress_file_done, _progress_step
from .image_ingestion import index_uploaded_image
from .video_ingestion import index_uploaded_video
from .model_clients import get_embedding
from .pipelines import get_pipeline
from .resources import get_knowledge_db
from .runtime import _config_manager
from .upload_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


# 嵌入模型输入长度兜底上限（字符数）：
# 当前嵌入模型 bge-large-zh-v1.5 最大上下文 512 tokens，中文最坏约 1 token/字符，
# 取 450 字符留有裕量。正常切分片段（chunk_size + 标题，一般 <450 字符）不受影响。
# 超长片段（用户配置 chunk_size 较大 / 历史数据 / 超大表格代码块残留）先按行分片
# 信息零丢失地适配嵌入模型上限，避免嵌入请求被服务端 400 拒绝导致整个文件入库失败
# （tei get response failed）。
_EMBED_MAX_TEXT_CHARS = 450


def _split_long_text(text: str, max_chars: int) -> List[str]:
    """按行边界把超长文本切成 ≤max_chars 的片段（行保持完整）；单行超长时按字符硬切。

    与 splitter 的按行切分保持一致：表格行/代码行不拆散，仅文本超长时按行分组，
    拼接各段可还原原文本（信息零丢失）。
    """
    parts = []
    buf = []
    buf_len = 0
    for line in text.split("\n"):
        line_len = len(line) + 1  # +1 计入行间换行符
        if len(line) > max_chars:
            # 单行超长（无行边界可用）：先清空缓冲，再按字符硬切（唯一的信息丢失点）
            if buf:
                parts.append("\n".join(buf))
                buf = []
                buf_len = 0
            for i in range(0, len(line), max_chars):
                parts.append(line[i:i + max_chars])
            continue
        if buf and buf_len + line_len > max_chars:
            parts.append("\n".join(buf))
            buf = []
            buf_len = 0
        buf.append(line)
        buf_len += line_len
    if buf:
        parts.append("\n".join(buf))
    return parts


def _guard_embed_texts(texts: List[str], meta_data: List[dict]) -> tuple:
    """嵌入前处理超长文本：按行分片（信息零丢失），极端单行才截断。

    返回 (new_texts, new_meta)，两者长度一致（meta_data 随分片同步扩展，
    并加 part_index 标记分片序号便于追溯）。不修改入参。
    """
    new_texts = []
    new_meta = []
    for t, m in zip(texts, meta_data):
        if len(t) <= _EMBED_MAX_TEXT_CHARS:
            new_texts.append(t)
            new_meta.append(m)
            continue
        parts = _split_long_text(t, _EMBED_MAX_TEXT_CHARS)
        logger.warning(f"[嵌入长度保护] 文本长度 {len(t)} 超过上限 {_EMBED_MAX_TEXT_CHARS}，"
                       f"已按行分片为 {len(parts)} 段（信息零丢失，避免嵌入模型 400 拒绝）")
        for idx, part in enumerate(parts):
            new_texts.append(part)
            nm = dict(m)
            nm["part_index"] = idx
            new_meta.append(nm)
    return new_texts, new_meta


# build_graph 会使用共享 pipeline 状态，所有入库入口共用同一把锁。
_ingest_lock = asyncio.Lock()


async def _ingest_file(parse_result: dict, knowledge_name: str,
                       progress_id: Optional[str] = None) -> dict:
    """入库阶段：存储向量 + 构建知识图谱。

    存在共享资源竞争（pipeline.docs/self.graph），用 _ingest_lock 保护串行执行。
    add_file 和 build_graph 是同步阻塞操作，用 asyncio.to_thread 包装避免阻塞事件循环。
    返回 {filename, info, error_info}。
    """
    filename = parse_result["filename"]
    ingest_started = time.perf_counter()
    # 跳过入库的情况（文件已存在）
    if parse_result.get("skipped"):
        _progress_file_done(
            progress_id,
            filename=filename,
            success=True,
            message=parse_result.get("info") or f"文件已跳过：{filename}",
        )
        return {"file": filename, "info": parse_result.get("info"), "error_info": None}

    if parse_result.get("error_info"):
        _progress_file_done(
            progress_id,
            filename=filename,
            success=False,
            message=parse_result["error_info"],
        )
        return {"file": filename, "info": None, "error_info": parse_result["error_info"]}

    lock_started = time.perf_counter()
    async with _ingest_lock:
        lock_wait_seconds = round(time.perf_counter() - lock_started, 3)
        _t_ingest0 = time.time()  # 入库阶段起点（[LV-E2E-INGEST] 的 ingest 分项）
        _progress_step(
            progress_id,
            stage="抽取实体关系",
            current_file=filename,
            message=f"正在抽取实体关系：{filename}",
        )
        file_obj = parse_result["file_obj"]
        texts = parse_result["texts"]
        meta_data = parse_result["meta_data"]
        docs = parse_result["docs"]
        input_chunk_count = len(docs)
        input_text_character_count = sum(len(text) for text in texts)
        # 嵌入长度兜底：超长片段按行分片（信息零丢失），meta_data 同步扩展；
        # 正常片段不受影响，避免嵌入请求 400 整体失败。
        # 注意：必须在此处（_do_ingest 定义之前）处理并赋值——若在闭包内
        # 执行 "texts, meta_data = ..." 赋值，Python 会将其判为闭包局部变量，
        # 赋值前读取即抛 UnboundLocalError（cannot access local variable 'texts'）。
        # texts, meta_data = _guard_embed_texts(texts, meta_data)

        def _do_ingest():
            """同步入库操作（在线程池中执行，不阻塞事件循环）。"""
            metrics = {
                "lock_wait_seconds": lock_wait_seconds,
                "input_chunk_count": input_chunk_count,
                "input_text_character_count": input_text_character_count,
                "parse": parse_result.get("metrics", {}),
            }
            emb = get_embedding()
            knowledge_db = get_knowledge_db(knowledge_name)
            # Validate graph input before writing vectors or replacing an existing document.
            pipeline = get_pipeline(knowledge_name)
            pipeline.set_docs(docs)
            doc_exists = knowledge_db.check_document_exist(file_obj.name)
            if doc_exists:
                if parse_result.get("force_reprocess"):
                    logger.warning(
                        f"force_reprocess=True, delete existing document before re-ingest: "
                        f"knowledge={knowledge_name}, document={file_obj.name}"
                    )
                    knowledge_db.delete_file(file_obj.name)
                else:
                    logger.warning(
                        f"document already exists before ingest, skip duplicate add_file: "
                        f"knowledge={knowledge_name}, document={file_obj.name}"
                    )
                    return {
                        **metrics,
                        "document_embedding_seconds": 0.0,
                        "skipped": True,
                        "info": "文件已在知识库中存在，已跳过处理（如需重新处理，请在上传时勾选确认）",
                    }
            embedding_seconds = 0.0
            # 组合方案：get_embedding 已放大 response_limit_size 至 10MB 上限；
            # 入库路径再显式控制 embedding 批次为 8（embed_documents 默认 32 文本/批）。
            # 高维模型单批响应 ≈ 批数×维度×20.6B：32 批在 8192 维时约 5.2MB 仍安全，
            # 但 16K 维起会超 10MB；8 文本/批可容纳至 ~6.3 万维，覆盖未来高维模型。
            # add_file 保持单次调用（embed 函数内部自行分批），避免重复 add_doc_info
            # 触发 document_table UNIQUE constraint failed。
            def embed_fn(texts, bs=8):
                nonlocal embedding_seconds
                start = time.perf_counter()
                try:
                    return emb.embed_documents(texts, batch_size=bs)
                finally:
                    embedding_seconds += time.perf_counter() - start

            _progress_step(
                progress_id,
                stage="构建向量索引",
                current_file=filename,
                message=f"正在写入向量索引：{filename}",
            )
            stage_started = time.perf_counter()
            knowledge_db.add_file(file_obj, texts, {"dense": embed_fn}, meta_data)
            metrics["document_store_seconds"] = round(time.perf_counter() - stage_started, 3)
            metrics["document_embedding_seconds"] = round(embedding_seconds, 3)

            # 注入自定义图谱抽取 Prompt（若用户配置了）
            prompts_cfg = _config_manager.load_prompts()
            extraction_prompts = prompts_cfg.get("extraction", {})
            if extraction_prompts.get("entity_relation") or extraction_prompts.get("event_entity") or extraction_prompts.get("event_relation"):
                import mx_rag.graphrag.prompts.extract_graph as extract_graph_module
                original_instructions = extract_graph_module.TRIPLE_INSTRUCTIONS_CN
                applied_prompts = {
                    "entity_relation": extraction_prompts.get("entity_relation", original_instructions["entity_relation"]),
                    "event_entity": extraction_prompts.get("event_entity", original_instructions["event_entity"]),
                    "event_relation": extraction_prompts.get("event_relation", original_instructions["event_relation"]),
                }
                logger.info("Applied custom extraction prompts for build_graph")
                # 打印最终生效的 Prompt 内容，便于在测试时确认配置已真正生效
                for _p_key, _p_text in applied_prompts.items():
                    logger.info(f"[PROMPT 生效] {_p_key} 内容如下:\n{_p_text}")
            else:
                # 未配置自定义抽取 Prompt：显式使用 SDK 默认模板，
                # 避免 applied_prompts 未定义导致 build_graph 参数引用报错（NameError）
                import mx_rag.graphrag.prompts.extract_graph as extract_graph_module
                applied_prompts = {
                    "entity_relation": extract_graph_module.TRIPLE_INSTRUCTIONS_CN["entity_relation"],
                    "event_entity": extract_graph_module.TRIPLE_INSTRUCTIONS_CN["event_entity"],
                    "event_relation": extract_graph_module.TRIPLE_INSTRUCTIONS_CN["event_relation"],
                }
                logger.info("[PROMPT 生效] 未配置自定义抽取 Prompt，使用默认模板")

            _progress_step(
                progress_id,
                stage="构建知识图谱",
                current_file=filename,
                message=f"正在构建知识图谱：{filename}",
            )
            # Production default: complete tables use deterministic structural
            # extraction; other chunks use one structured request for all three
            # relation categories. Legacy mode remains available for rollback.
            default_extraction_mode = "table_joint_guarded"
            extraction_mode = os.environ.get(
                "GRAPH_EXTRACTION_MODE", default_extraction_mode,
            ).lower()
            if extraction_mode not in ("legacy", "table_joint_guarded"):
                logger.warning("[图谱抽取模式] 未知模式 {}，使用 {}",
                               extraction_mode, default_extraction_mode)
                extraction_mode = default_extraction_mode
            use_optimized_extraction = extraction_mode == "table_joint_guarded"
            joint_extraction = use_optimized_extraction
            table_extraction = use_optimized_extraction
            logger.info("[图谱抽取模式] {}", extraction_mode)
            graph_metrics = {}
            failed_docs = pipeline.build_graph(
                lang=Lang.CH,
                batch_size=8,
                max_workers=5,
                triple_instructions=applied_prompts,
                perf_metrics=graph_metrics,
                joint_extraction=joint_extraction,
                table_extraction=table_extraction,
            )
            metrics["graph_build"] = graph_metrics
            # 尝试再次构建失败的文档， 如果还是失败， 则记录失败文档
            if failed_docs:
                logger.info(f"构建知识图谱失败的文档：{len(failed_docs)}个")
                pipeline.set_docs(failed_docs)
                retry_graph_metrics = {}
                failed_docs = pipeline.build_graph(
                    lang=Lang.CH,
                    batch_size=8,
                    max_workers=5,
                    triple_instructions=applied_prompts,
                    perf_metrics=retry_graph_metrics,
                    joint_extraction=joint_extraction,
                    table_extraction=table_extraction,
                )
                metrics["retry_graph_build"] = retry_graph_metrics
            metrics["remaining_failed_chunk_count"] = len(failed_docs)

            # 仅独立上传图片和视频建立视觉索引。它是文本/图谱入库后的附加步骤；
            # 失败必须反馈，但不能把已经成功的文本入库误报为全部失败。
            original_path = parse_result.get("original_path", "")
            if original_path and os.path.splitext(original_path)[1].lower() in IMAGE_EXTENSIONS:
                try:
                    metrics["visual_index_count"] = index_uploaded_image(
                        knowledge_name, file_obj.name, original_path, knowledge_db,
                    )
                except Exception as exc:
                    metrics["visual_index_error"] = str(exc)
                    logger.exception("独立图片视觉索引未完成: {}", exc)
            elif original_path and os.path.splitext(original_path)[1].lower() in VIDEO_EXTENSIONS:
                try:
                    metrics["visual_index_count"] = index_uploaded_video(
                        knowledge_name, file_obj.name, original_path, knowledge_db, docs,
                    )
                except Exception as exc:
                    metrics["visual_index_error"] = str(exc)
                    logger.exception("独立视频视觉索引未完成: {}", exc)

            relations_path = os.path.join(
                pipeline.work_dir,
                f"{pipeline.graph_name}_failed_chunks.jsonl",
            )
            if failed_docs:
                serializable_docs = [
                    {"page_content": doc.page_content, "metadata": doc.metadata}
                    for doc in failed_docs
                ]
                write_jsonl_to_file(serializable_docs, relations_path)

            return metrics

        try:
            metrics = await asyncio.to_thread(_do_ingest)
            if metrics and metrics.get("skipped"):
                info = metrics.get("info") or f"文件已跳过：{filename}"
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=True,
                    message=info,
                )
                return {
                    "file": filename,
                    "info": info,
                    "error_info": None,
                    "skipped": True,
                    "metrics": metrics,
                }
            logger.info(f"ingest file {filename} to knowledge successfully")
            # 长视频端到端观测（仅视频文件携带锚点时打印；含人工确认等待的完整口径）
            _lv_start_ts = parse_result.get("lv_e2e_start_ts")
            if _lv_start_ts is not None:
                _t_now = time.time()
                _lv_parse_done = parse_result.get("lv_parse_done_ts", _lv_start_ts)
                logger.info(
                    f"[LV-E2E-INGEST] file={filename}, "
                    f"total_sec(进入LV-Service到入库完成的总耗时)={_t_now - _lv_start_ts:.1f}, "
                    f"parse_sec(解析阶段:LV-Service分段+VLM段描述+切分准备)={_lv_parse_done - _lv_start_ts:.1f}, "
                    f"confirm_wait_sec(解析完成到开始入库的等待,manual模式含人工确认间隔,auto模式≈0)={_t_ingest0 - _lv_parse_done:.1f}, "
                    f"ingest_sec(入库阶段:文本embedding+向量写入+知识图谱构建)={_t_now - _t_ingest0:.1f}"
                )
            metrics["ingest_total_seconds"] = round(time.perf_counter() - ingest_started, 3)
            logger.info("[PERF] ingest file={} knowledge={} metrics={}", filename, knowledge_name, metrics)
            visual_warning = bool(metrics.get("visual_index_error"))
            _progress_file_done(
                progress_id,
                filename=filename,
                success=True,
                message=(f"文本入库完成，视觉索引未完成：{filename}" if visual_warning
                         else f"入库完成：{filename}"),
            )
            info = f"upload file:{filename} successfully"
            if visual_warning:
                info += "；文本已入库，但媒体视觉索引未完成，需检查失败原因并在修复后回填"
            return {
                "file": filename,
                "info": info,
                "error_info": None,
                "metrics": metrics or {},
            }
        except Exception as e:
            logger.exception(f"ingest stage failed for {filename}: {e}")
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=f"入库失败: {e}",
            )
            return {"file": filename, "info": None, "error_info": f"入库失败: {e}"}
