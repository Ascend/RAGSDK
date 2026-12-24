"""解析结果写入向量库并构建知识图谱的入库服务。"""

import asyncio
import hashlib
import os
import shutil
import threading
import time
from typing import List, Optional

from langchain_core.documents import Document
from loguru import logger

from mx_rag.utils import Lang
from mx_rag.utils.file_operate import write_jsonl_to_file

from .ingest import _progress_file_done, _progress_step
from .image_ingestion import index_uploaded_image
from .video_ingestion import index_uploaded_video
from .model_clients import get_embedding
from .pipelines import get_pipeline, refresh_pipeline_cache
from .resources import get_knowledge_db
from .runtime import _config_manager
from .subgraphs import _safe_filename
from .upload_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, upload_file_dir


# 超长 chunk 二次拆分默认关闭，实际生效值来自 embedding.max_input_chars。
# 0 表示关闭；需要时由部署方显式配置字符上限（例如 450）。
_DEFAULT_EMBED_MAX_INPUT_CHARS = 0
_MAX_EMBED_INPUT_CHARS = 1_000_000


def get_embedding_long_split_limit() -> int:
    """读取 embedding.max_input_chars；0 表示关闭超长 chunk 二次拆分。"""
    try:
        cfg = _config_manager.get_embedding_config() or {}
    except Exception as exc:
        logger.warning(
            "读取 embedding.max_input_chars 失败，默认关闭二次拆分: {}", exc,
        )
        return _DEFAULT_EMBED_MAX_INPUT_CHARS
    if not isinstance(cfg, dict):
        logger.warning("embedding 配置格式异常，默认关闭二次拆分")
        return _DEFAULT_EMBED_MAX_INPUT_CHARS
    value = cfg.get("max_input_chars", _DEFAULT_EMBED_MAX_INPUT_CHARS)
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < 0 or value > _MAX_EMBED_INPUT_CHARS):
        logger.warning(
            "embedding.max_input_chars 配置非法({})，默认关闭二次拆分",
            value,
        )
        return _DEFAULT_EMBED_MAX_INPUT_CHARS
    return value


def _split_long_text(text: str, max_chars: int) -> List[str]:
    """按行边界把超长文本切成 ≤max_chars 的片段（行保持完整）；单行超长时按字符硬切。

    与 splitter 的按行切分保持一致：表格行/代码行不拆散，仅文本超长时按行分组，
    片段包含原文本全部字符；单行硬切片段之间不会额外插入换行。
    """
    parts = []
    buf = []
    buf_len = 0
    for line in text.split("\n"):
        line_len = len(line) + 1  # +1 计入行间换行符
        if len(line) > max_chars:
            # 单行超长：优先把已有短行和首个字符片段放在同一个 chunk，避免产生只有标题的空壳块。
            buffered = "\n".join(buf) if buf else ""
            buf = []
            buf_len = 0
            rest_start = 0
            if buffered:
                first_len = max_chars - len(buffered) - 1
                if first_len > 0:
                    parts.append(buffered + "\n" + line[:first_len])
                    rest_start = first_len
                else:
                    parts.append(buffered)
            for i in range(rest_start, len(line), max_chars):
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
    max_chars = get_embedding_long_split_limit()
    if max_chars <= 0:
        return list(texts), list(meta_data)
    new_texts = []
    new_meta = []
    for t, m in zip(texts, meta_data):
        metadata = m or {}
        if (len(t) <= max_chars
                or metadata.get("split_policy") == "atomic"
                or metadata.get("content_kind") == "image_base64"):
            new_texts.append(t)
            new_meta.append(m)
            continue
        parts = _split_long_text(t, max_chars)
        logger.warning(f"[嵌入长度保护] 文本长度 {len(t)} 超过上限 {max_chars}，"
                       f"已按行分片为 {len(parts)} 段（信息零丢失，避免嵌入模型 400 拒绝）")
        for idx, part in enumerate(parts):
            new_texts.append(part)
            nm = dict(m)
            nm["part_index"] = idx
            new_meta.append(nm)
    return new_texts, new_meta


def _continuation_context_prefix(content: str, metadata: Optional[dict],
                                 max_chars: Optional[int] = None) -> str:
    """提取标题和图片证据续段提示，供后续分片复用，避免续段丢失上下文。"""
    metadata = metadata or {}
    headings = []
    saw_heading = False
    for line in (content or "").splitlines():
        if not line.strip():
            if saw_heading:
                continue
            break
        if line.startswith("#"):
            headings.append(line.rstrip())
            saw_heading = True
            continue
        break
    parts = []
    if headings:
        heading_text = "\n".join(headings)
        if max_chars and len(heading_text) > max(64, max_chars // 4):
            heading_text = headings[-1][:max(64, max_chars // 4)]
        parts.append(heading_text)
    source_type = str(metadata.get("source_type") or metadata.get("type") or "").lower()
    image_reference = str(metadata.get("image_reference") or "").strip()
    ref_id = str(metadata.get("ref_id") or "").strip()
    if source_type == "image" and (image_reference or ref_id):
        parts.append("[图片证据续段]")
    return "\n\n".join(parts)


def _split_long_documents(docs: List[Document], max_chars: Optional[int] = None) -> tuple:
    """在入库前拆分超长 Document，保证图谱与向量使用同一批片段。

    max_chars=None 时读取 embedding.max_input_chars；0 表示关闭二次拆分。
    拆分后的 Document 保留原 metadata，并增加 original_chunk_index / part_index /
    part_total；标题和图片证据续段会复用必要的上下文前缀。
    """
    if max_chars is None:
        max_chars = get_embedding_long_split_limit()
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 0:
        raise ValueError("max_chars must be a non-negative integer")
    if max_chars == 0:
        return list(docs), 0

    new_docs = []
    split_doc_count = 0
    for original_index, doc in enumerate(docs):
        content = doc.page_content or ""
        metadata = dict(doc.metadata or {})
        if (len(content) <= max_chars
                or metadata.get("split_policy") == "atomic"
                or metadata.get("content_kind") == "image_base64"):
            new_docs.append(doc)
            continue

        prefix = _continuation_context_prefix(content, metadata, max_chars)
        prefix_block = f"{prefix}\n\n" if prefix else ""
        remaining_limit = max_chars - len(prefix_block)
        if prefix_block and remaining_limit >= max(64, max_chars // 3):
            raw_parts = _split_long_text(content, remaining_limit)
            parts = [raw_parts[0]] if raw_parts else []
            for part in raw_parts[1:]:
                if prefix and part.lstrip().startswith(prefix.strip()):
                    parts.append(part)
                else:
                    parts.append(prefix_block + part)
        else:
            parts = _split_long_text(content, max_chars)

        # 极端情况下（超长前缀回退等）再做一次硬保护，确保最终片段不超过上限。
        guarded_parts = []
        for part in parts:
            if len(part) <= max_chars:
                guarded_parts.append(part)
            else:
                guarded_parts.extend(_split_long_text(part, max_chars))
        parts = guarded_parts
        if len(parts) <= 1:
            new_docs.append(doc)
            continue

        split_doc_count += 1
        total_parts = len(parts)
        for part_index, part in enumerate(parts):
            item_metadata = dict(metadata)
            item_metadata["original_chunk_index"] = original_index
            item_metadata["part_index"] = part_index
            item_metadata["part_total"] = total_parts
            new_docs.append(Document(page_content=part, metadata=item_metadata))
    return new_docs, split_doc_count


def _ingest_state_paths(knowledge_name: str, doc_name: str) -> tuple:
    kb_key = hashlib.sha256(knowledge_name.encode("utf-8")).hexdigest()[:16]
    doc_key = hashlib.sha256(doc_name.encode("utf-8")).hexdigest()
    base = os.path.join(upload_file_dir, "_ingest_state", kb_key)
    return base, os.path.join(base, f"{doc_key}.ingesting"), os.path.join(base, f"{doc_key}.ok")


def _ingest_state(knowledge_name: str, doc_name: str) -> str:
    """Return ready / partial / unknown for one document."""
    _base, started, ready = _ingest_state_paths(knowledge_name, doc_name)
    if os.path.exists(ready):
        return "ready"
    if os.path.exists(started):
        return "partial"
    return "unknown"


def _mark_ingest_started(knowledge_name: str, doc_name: str) -> None:
    base, started, ready = _ingest_state_paths(knowledge_name, doc_name)
    try:
        os.makedirs(base, exist_ok=True)
        with open(started, "w", encoding="utf-8") as handle:
            handle.write(doc_name)
        if os.path.exists(ready):
            os.remove(ready)
    except OSError as exc:
        logger.warning(f"failed to write ingest start marker for {doc_name}: {exc}")


def _mark_ingest_ready(knowledge_name: str, doc_name: str) -> None:
    base, started, ready = _ingest_state_paths(knowledge_name, doc_name)
    try:
        os.makedirs(base, exist_ok=True)
        with open(ready, "w", encoding="utf-8") as handle:
            handle.write(doc_name)
        if os.path.exists(started):
            os.remove(started)
    except OSError as exc:
        logger.warning(f"failed to write ingest ready marker for {doc_name}: {exc}")


def _clear_knowledge_ingest_markers(knowledge_name: str) -> None:
    """Remove all ingest markers for one knowledge base (file/kb deletion)."""
    base = _ingest_state_paths(knowledge_name, "_")[0]
    shutil.rmtree(base, ignore_errors=True)


def _ensure_ingest_complete(metrics: dict) -> None:
    remaining = int((metrics or {}).get("remaining_failed_chunk_count", 0) or 0)
    if remaining > 0:
        raise RuntimeError(
            f"图谱抽取仍有 {remaining} 个失败 chunk，不能标记入库完成"
        )


def _clear_ingest_markers(knowledge_name: str, doc_name: str) -> None:
    _base, started, ready = _ingest_state_paths(knowledge_name, doc_name)
    for path in (started, ready):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError as exc:
            logger.warning(f"failed to remove ingest marker {path}: {exc}")


def _remove_document_subgraph(pipeline, doc_name: str) -> None:
    subgraph_path = os.path.join(
        pipeline.work_dir,
        "subgraphs",
        pipeline.graph_name,
        f"{_safe_filename(doc_name)}_subgraph.json",
    )
    if os.path.exists(subgraph_path):
        os.remove(subgraph_path)


def _rollback_ingest(knowledge_name: str, doc_name: str) -> dict:
    """Best-effort removal of one document's chunk/graph/index data."""
    steps = {}
    try:
        knowledge_db = get_knowledge_db(knowledge_name)
        if knowledge_db.check_document_exist(doc_name):
            knowledge_db.delete_file(doc_name)
            steps["chunks"] = "ok"
        else:
            steps["chunks"] = "absent"
    except Exception as exc:
        steps["chunks"] = f"failed: {exc}"
        logger.warning(f"rollback chunks failed for {doc_name}: {exc}")

    pipeline = None
    try:
        pipeline = get_pipeline(knowledge_name)
        pipeline.delete_file(doc_name)
        steps["graph"] = "ok"
    except Exception as exc:
        steps["graph"] = f"failed: {exc}"
        logger.warning(f"rollback graph failed for {doc_name}: {exc}")

    if pipeline is not None:
        try:
            _remove_document_subgraph(pipeline, doc_name)
            steps["subgraph"] = "ok"
        except Exception as exc:
            steps["subgraph"] = f"failed: {exc}"
            logger.warning(f"rollback subgraph failed for {doc_name}: {exc}")
    else:
        steps["subgraph"] = "skipped: pipeline unavailable"

    if not any(str(value).startswith("failed:") for value in steps.values()):
        _clear_ingest_markers(knowledge_name, doc_name)
    logger.warning(f"ingest rollback result for {doc_name}: {steps}")
    return steps


def _graph_build_warning(graph_metrics: dict, remaining_failed: int,
                         retry_metrics: Optional[dict] = None) -> Optional[str]:
    """把「图谱构建成功但关系抽取不完整」翻译成可读告警，无异常时返回 None。

    文本向量入库和图谱构建是两个阶段：关系抽取因 LLM 输出被 max_tokens 截断、
    抽取 Prompt 或模型服务异常而失败时，向量仍已写入、文档也已在知识库登记，
    因此不把整个入库标记为失败，而是返回告警供调用方展示，避免出现
    「入库成功」但图谱检索永远 0 召回或图谱不完整的静默故障。
    """
    graph_metrics = graph_metrics or {}
    input_chunks = int(graph_metrics.get("input_chunk_count") or 0)
    if input_chunks <= 0:
        return None
    truncated = 0
    for metrics in (graph_metrics, retry_metrics):
        extraction = (metrics or {}).get("relation_extraction") or {}
        truncated += int(extraction.get("primary_llm_truncated_responses") or 0)
    truncated_hint = f"，其中 {truncated} 次 LLM 调用因 max_tokens 截断" if truncated else ""
    if remaining_failed >= input_chunks:
        return (
            f"知识图谱关系抽取全部失败（{remaining_failed}/{input_chunks} 个片段）{truncated_hint}；"
            "文本向量已入库，但图谱检索将无结果；请增大 LLM max_tokens"
            "（推理模型建议不小于 8192）后重新入库"
        )
    # 重试轮次存在时，final_graph_edge_count 反映的是重试后的图谱状态，
    # 应优先使用；重试指标缺该字段时才回退首轮。
    final_edge_count = None
    for metrics in (retry_metrics, graph_metrics):
        if metrics is not None and "final_graph_edge_count" in metrics:
            final_edge_count = int(metrics.get("final_graph_edge_count") or 0)
            break
    if final_edge_count is not None and final_edge_count == 0:
        return (
            f"知识图谱未抽取到任何关系（{input_chunks} 个片段，0 条边）{truncated_hint}；"
            "图谱检索将无召回；请检查 LLM max_tokens、抽取 Prompt 与模型服务是否正常"
        )
    if remaining_failed > 0:
        succeeded = input_chunks - remaining_failed
        return (
            f"知识图谱关系抽取部分失败（{remaining_failed}/{input_chunks} 个片段，"
            f"成功 {succeeded} 个）{truncated_hint}；"
            "图谱已构建但不完整，可能影响检索召回；请检查 LLM max_tokens、"
            "抽取 Prompt 与模型服务，必要时重新入库"
        )
    return None


# build_graph 会使用共享 pipeline 状态，所有入库入口共用同一把锁。
_ingest_lock = asyncio.Lock()


def _make_stage_observer(progress_id: str, filename: str, retry: bool = False):
    """把 Pipeline 的真实完成量映射到首轮或重试的独立进度区间。"""
    ranges = {
        "relation_extraction": ("抽取实体关系", (0.75, 0.85) if retry else (0.10, 0.55)),
        "graph_materialized": ("保存知识图谱", (0.85, 0.90) if retry else (0.55, 0.65)),
        "node_vector": ("构建节点向量", (0.90, 0.94) if retry else (0.65, 0.70)),
        "triple_vector": ("构建三元组向量", (0.94, 0.98) if retry else (0.70, 0.75)),
    }

    def observe(stage: str, completed: int, total: int) -> None:
        stage_range = ranges.get(stage)
        if stage_range is None:
            logger.warning("收到未知图谱进度阶段：{}，已跳过该进度事件", stage)
            return
        try:
            label, (start, end) = stage_range
            fraction = end if total == 0 else start + (end - start) * completed / total
            _progress_step(
                progress_id, stage=label, current_file=filename,
                message=f"{label}：{filename}（{completed}/{total}）",
                file_fraction=fraction, stage_completed=completed, stage_total=total,
            )
        except Exception as exc:
            logger.warning("更新图谱入库进度失败，不影响入库：{}", exc)
    return observe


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
            stage="构建文本向量",
            current_file=filename,
            message=f"正在构建文本向量：{filename}",
            file_fraction=0.02,
        )
        file_obj = parse_result["file_obj"]
        texts = parse_result["texts"]
        meta_data = parse_result["meta_data"]
        docs = parse_result["docs"]
        input_chunk_count = len(docs)
        input_text_character_count = sum(len(text) for text in texts)
        # 超长片段已在解析阶段通过 _split_long_documents 拆分，docs/texts/
        # meta_data/图谱 raw_text 使用同一批片段。这里保留 _guard_embed_texts
        # 仅作为历史数据/直接调用 SDK 的兜底，不在正常上传链路启用，避免只拆
        # texts 而 docs 仍为长 chunk，导致图谱与向量证据不一致。

        # 上次进程被强杀或写库异常会留下 partial 标记；先清理本次文档的残渣，
        # 再走正常入库，避免重复节点/三元组叠加。
        if _ingest_state(knowledge_name, file_obj.name) == "partial":
            logger.warning(f"[自愈] rollback partial ingest before retry: {filename}")
            try:
                rollback_steps = await asyncio.to_thread(
                    _rollback_ingest, knowledge_name, file_obj.name
                )
            except Exception as rollback_exc:
                rollback_steps = {"rollback": f"failed: {rollback_exc}"}
                logger.exception(f"partial pre-clean failed for {filename}: {rollback_exc}")
            if any(str(value).startswith("failed:") for value in rollback_steps.values()):
                _progress_file_done(
                    progress_id,
                    filename=filename,
                    success=False,
                    message=f"上次入库残渣清理失败: {filename}",
                )
                return {
                    "file": filename,
                    "info": None,
                    "error_info": f"上次入库残渣清理失败: {rollback_steps}",
                    "metrics": {"rollback": rollback_steps},
                }
        # 嵌入长度兜底：超长片段按行分片（信息零丢失），meta_data 同步扩展；
        # 正常片段不受影响，避免嵌入请求 400 整体失败。
        # 注意：必须在此处（_do_ingest 定义之前）处理并赋值——若在闭包内
        # 执行 "texts, meta_data = ..." 赋值，Python 会将其判为闭包局部变量，
        # 赋值前读取即抛 UnboundLocalError（cannot access local variable 'texts'）。
        # texts, meta_data = _guard_embed_texts(texts, meta_data)

        ingest_progress = {"started": False, "rollback_needed": False}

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
            if parse_result.get("force_reprocess"):
                # set_docs 校验通过后才允许删除既有数据，避免新输入被拒时先丢旧文档。
                logger.warning(
                    f"force_reprocess=True, delete existing document before re-ingest: "
                    f"knowledge={knowledge_name}, document={file_obj.name}"
                )
                ingest_progress["rollback_needed"] = True
                rollback_steps = _rollback_ingest(knowledge_name, file_obj.name)
                if any(str(value).startswith("failed:") for value in rollback_steps.values()):
                    raise RuntimeError(f"重新处理前清理失败: {rollback_steps}")
                ingest_progress["rollback_needed"] = False
                doc_exists = False
            if doc_exists:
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
            _mark_ingest_started(knowledge_name, file_obj.name)
            ingest_progress["started"] = True
            embedding_seconds = 0.0
            embedded_count = 0
            embedding_progress_lock = threading.Lock()

            def on_batch_complete(_, batch_len, total):
                nonlocal embedded_count
                try:
                    with embedding_progress_lock:
                        embedded_count += batch_len
                        _progress_step(
                            progress_id, stage="构建文本向量", current_file=filename,
                            message=f"构建文本向量：{filename}（{embedded_count}/{total}）",
                            file_fraction=0.02 + 0.08 * embedded_count / total,
                            stage_completed=embedded_count, stage_total=total,
                        )
                except Exception as exc:
                    logger.warning("更新文本向量进度失败，不影响入库：{}", exc)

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
                    if progress_id:
                        return emb.embed_documents(
                            texts, batch_size=bs, on_batch_complete=on_batch_complete,
                        )
                    return emb.embed_documents(texts, batch_size=bs)
                finally:
                    embedding_seconds += time.perf_counter() - start

            stage_started = time.perf_counter()
            knowledge_db.add_file(file_obj, texts, {"dense": embed_fn}, meta_data)
            _progress_step(
                progress_id,
                stage="写入文本索引",
                current_file=filename,
                message=f"文本向量已写入：{filename}",
                file_fraction=0.10,
            )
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
                stage="抽取实体关系",
                current_file=filename,
                message=f"正在抽取实体关系：{filename}",
                file_fraction=0.10,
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
            graph_kwargs = {
                "lang": Lang.CH, "batch_size": 8, "max_workers": 5,
                "triple_instructions": applied_prompts,
                "joint_extraction": joint_extraction, "table_extraction": table_extraction,
            }

            def run_graph(graph_metrics, retry=False):
                kwargs = dict(graph_kwargs, perf_metrics=graph_metrics)
                if progress_id:
                    kwargs["on_stage_progress"] = _make_stage_observer(progress_id, filename, retry)
                return pipeline.build_graph(**kwargs)

            graph_metrics = {}
            failed_docs = run_graph(graph_metrics)
            metrics["graph_build"] = graph_metrics
            # 尝试再次构建失败的文档， 如果还是失败， 则记录失败文档
            if failed_docs:
                logger.info(f"构建知识图谱失败的文档：{len(failed_docs)}个")
                pipeline.set_docs(failed_docs)
                retry_graph_metrics = {}
                failed_docs = run_graph(retry_graph_metrics, retry=True)
                metrics["retry_graph_build"] = retry_graph_metrics
            # 建图已保存新的图谱文件：若缓存仍是本次写者实例，只需同步指纹，
            # 批量入库时后续文件可继续复用；若建图期间缓存已被并发请求换成
            # 其他实例（持有旧图），则由 refresh_pipeline_cache 移除。
            refresh_pipeline_cache(knowledge_name, pipeline)
            metrics["remaining_failed_chunk_count"] = len(failed_docs)
            graph_warning = _graph_build_warning(
                metrics.get("graph_build") or {},
                metrics["remaining_failed_chunk_count"],
                metrics.get("retry_graph_build"),
            )
            if graph_warning:
                metrics["graph_warning"] = graph_warning
                logger.warning(f"[{filename}] {graph_warning}")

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
            if not (metrics and metrics.get("skipped")):
                _ensure_ingest_complete(metrics)
        except Exception as e:
            logger.exception(f"ingest stage failed for {filename}: {e}")
            if ingest_progress["started"] or ingest_progress["rollback_needed"]:
                try:
                    rollback_steps = await asyncio.to_thread(
                        _rollback_ingest, knowledge_name, file_obj.name
                    )
                except Exception as rollback_exc:
                    rollback_steps = {"rollback": f"failed: {rollback_exc}"}
                    logger.exception(f"rollback failed for {filename}: {rollback_exc}")
            else:
                rollback_steps = {"skipped": "no writes committed"}
            _progress_file_done(
                progress_id,
                filename=filename,
                success=False,
                message=f"入库失败: {e}",
            )
            return {
                "file": filename,
                "info": None,
                "error_info": f"入库失败: {e}",
                "metrics": {"rollback": rollback_steps},
            }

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
        _mark_ingest_ready(knowledge_name, file_obj.name)
        logger.info("[PERF] ingest file={} knowledge={} metrics={}", filename, knowledge_name, metrics)
        visual_warning = bool(metrics.get("visual_index_error"))
        graph_warning = str(metrics.get("graph_warning") or "")
        if visual_warning or graph_warning:
            warning_summary = "，".join(
                part for part in (
                    "视觉索引未完成" if visual_warning else "",
                    "图谱构建不完整" if graph_warning else "",
                ) if part
            )
            progress_message = f"文本入库完成（{warning_summary}）：{filename}"
        else:
            progress_message = f"入库完成：{filename}"
        _progress_file_done(
            progress_id,
            filename=filename,
            success=True,
            message=progress_message,
        )
        info = f"upload file:{filename} successfully"
        if visual_warning:
            info += "；文本已入库，但媒体视觉索引未完成，需检查失败原因并在修复后回填"
        if graph_warning:
            info += f"；警告：{graph_warning}"
        return {
            "file": filename,
            "info": info,
            "error_info": None,
            "metrics": metrics or {},
        }
