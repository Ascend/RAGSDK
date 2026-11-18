"""长视频理解编排分支（KTS 语义分段，LV-Service 外部服务）。

集成 RFC v0.9 §4.2 调用链路：上传视频 → LV-Service 语义分段（边界 + 代表帧相对路径）
→ 复用多模态 VLM 服务逐段生成描述（并发限流）→ 带时间戳元数据的 Document 列表，
直出入库（跳过 Loader/Splitter，与旧视频分支同模式）。

路由规则（RFC §4.1）：``get_long_video_client()`` 返回非 None（service_url 已配置）
时长视频分支接管全部视频格式；否则回退旧视频分支（废弃保留），无 enabled 开关。

错误语义（RFC §5.2，由 dify 上传流程映射为 UploadError）：
- LongVideoBadRequestError          -> 400（文件/格式问题）
- LongVideoServiceUnavailableError  -> 502（LV-Service / VLM 不可达）
- LongVideoTimeoutError             -> 504（任务/等待超时）
- LongVideoConcurrencyError         -> 429（服务并发闸门满，提示稍后重试）
"""

import asyncio
import base64
import json
import os
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

import httpx
from langchain_core.documents import Document
from loguru import logger

from jianghuai_app.runtime import _config_manager

from .frame_assets import register_frames, video_ref_id
from mx_rag.long_video import (
    LongVideoBadRequestError,
    LongVideoConcurrencyError,
    LongVideoConfig,
    LongVideoServiceClient,
    LongVideoServiceUnavailableError,
    LongVideoTimeoutError,
    resolve_frame_paths,
    to_relpath,
)

_CONFIG_FIELDS = (
    "service_url",
    "shared_root",
    "target_segment_duration",
    "dedup_diff_threshold",
    "max_frames_per_segment",
    "poll_interval_sec",
    "max_wait_sec",
    "describe_concurrency",
    "graph_build_async",
    "fallback_to_legacy_video_service",
    "token",
)

_DESCRIBE_PROMPT = (
    "你是视频内容分析助手。以下是同一视频片段（{start_str} 至 {end_str}）中按时间顺序"
    "抽取的 {n_frames} 帧画面。请用简体中文客观描述该片段的核心内容（80~150 字）："
    "发生了什么事、出现了哪些人物/物体/场景、关键细节（画面文字、动作、数量等）。"
    "只输出描述文本本身，不要输出思考过程、标题或其他内容。"
)

_DESCRIBE_MAX_TOKENS = 1024  # 段描述为短文本，独立于 vlm_max_tokens 钳制，控制响应体积


def get_long_video_client() -> Optional[LongVideoServiceClient]:
    """构建长视频服务客户端；service_url 未配置时返回 None（分支不接管）。"""
    cfg_dict = _config_manager.get_long_video_config()
    if not cfg_dict.get("service_url"):
        return None
    cfg = LongVideoConfig(**{k: cfg_dict.get(k) for k in _CONFIG_FIELDS if k in cfg_dict})
    return LongVideoServiceClient(cfg)


def _format_timestamp(seconds: float) -> str:
    """秒 → HH:MM:SS（与 dify 上传流程的时间戳展示口径一致）。"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _get_vlm_settings() -> Dict[str, Any]:
    """读取多模态 VLM 服务配置（第一轮第一地址），未配置时抛 502 语义错误。"""
    mm = _config_manager.get_multimodal_config()
    vlm_servers = mm.get("vlm_servers") or []
    url = vlm_servers[0][0] if vlm_servers and vlm_servers[0] else ""
    model_name = mm.get("vlm_model_name", "")
    if not url or not model_name:
        raise LongVideoServiceUnavailableError("VLM 服务未配置（multimodal.vlm_servers/vlm_model_name 为空）")
    return {
        "url": url,
        "model_name": model_name,
        "token": mm.get("vlm_token", ""),
        "max_tokens": min(int(mm.get("vlm_max_tokens", 1024)), _DESCRIBE_MAX_TOKENS),
        "temperature": float(mm.get("vlm_temperature", 0.1)),
        "timeout": int(mm.get("vlm_timeout", 300)),
    }


def _read_frame_b64(frame_path: str) -> str:
    """读取帧 JPEG 并编码为 data URL（vLLM chat completions 图像消息格式）。"""
    with open(frame_path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")


async def _describe_segment(
    segment: Dict[str, Any],
    shared_root: str,
    settings: Dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> str:
    """对单个分段生成描述文本：解析帧路径 → base64 → VLM chat completions。"""
    frame_paths = resolve_frame_paths(shared_root, segment.get("frame_relpaths") or [])
    frames_b64 = [await asyncio.to_thread(_read_frame_b64, p) for p in frame_paths]
    content = [{"type": "image_url", "image_url": {"url": u}} for u in frames_b64]
    content.append(
        {
            "type": "text",
            "text": _DESCRIBE_PROMPT.format(
                start_str=_format_timestamp(float(segment.get("start_time", 0.0))),
                end_str=_format_timestamp(float(segment.get("end_time", 0.0))),
                n_frames=len(frames_b64),
            ),
        }
    )
    payload = {
        "model": settings["model_name"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": settings["max_tokens"],
        "temperature": settings["temperature"],
    }
    headers = {"Authorization": f"Bearer {settings['token']}"} if settings["token"] else {}
    async with semaphore:
        async with httpx.AsyncClient(timeout=httpx.Timeout(settings["timeout"])) as http:
            resp = await http.post(settings["url"], json=payload, headers=headers)
    if resp.status_code != 200:
        raise LongVideoServiceUnavailableError(f"VLM 描述调用失败（HTTP {resp.status_code}）：{resp.text[:200]}")
    choices = (resp.json() or {}).get("choices") or []
    if not choices:
        raise LongVideoServiceUnavailableError("VLM 描述调用返回为空")
    return str(choices[0].get("message", {}).get("content", "")).strip()


def _segment_to_document(
    segment: Dict[str, Any],
    description: str,
    result: Dict[str, Any],
    video_relpath: str,
    video_abspath: str,
) -> Document:
    """分段 + 描述 → 带时间戳元数据的 Document。

    metadata 对齐多模态输出协议（youzhen multimodal_rag 消费口径）：
    - ``source_type`` 使用协议白名单值 ``video``（原 ``long_video_kts`` 挪至
      ``pipeline`` 字段保留溯源）；
    - ``source``/``video_path`` 存绝对路径（协议按 ``os.path.isfile`` 校验）；
    - 预写 ``ref_id``（协议 explicit 优先，youzhen 入库侧直接沿用）。

    注意：metadata 各值必须为标量（mx_rag add_file 的 validate_sequence 校验
    嵌套深度不超过 1，列表值会被拒——曾致入库阶段 500）；帧路径不入 chunk，
    以 ``{shared_root}/.lv_frame_index.json`` 帧索引为单一真源，检索时经
    ``/video_frames`` 端点按 ref_id 取回。
    """
    start_time = float(segment.get("start_time", 0.0))
    end_time = float(segment.get("end_time", 0.0))
    segment_index = int(segment.get("segment_index", 0) or 0)
    metadata = {
        "source": video_abspath,
        "type": "video",
        "source_type": "video",
        "pipeline": "long_video_kts",
        "video_path": video_abspath,
        "video_relpath": video_relpath,
        "ref_id": video_ref_id(video_abspath, segment_index),
        "total_segments": result.get("total_segments", 0),
        "total_duration": result.get("video_duration_sec", 0.0),
        "processing_time": result.get("processing_time_sec", 0.0),
        "segment_index": segment_index,
        "start_time": start_time,
        "end_time": end_time,
        "start_time_str": _format_timestamp(start_time),
        "end_time_str": _format_timestamp(end_time),
        "kts_lambda": result.get("lambda_penalty", 0.0),
        "frame_count": segment.get("n_selected_frames", 0),
    }
    return Document(page_content=description, metadata=metadata)


async def process_long_video(
    file_path: str,
    file_size: int,
    *,
    legacy_fallback: Optional[Callable[[str, int], Awaitable[Optional[List[Document]]]]] = None,
) -> List[Document]:
    """长视频处理主流程：LV-Service 分段 → VLM 段描述 → Document 列表。

    Args:
        file_path: 落盘视频绝对路径（须位于 long_video.shared_root 之下）。
        file_size: 文件大小（字节，日志用）。
        legacy_fallback: 旧视频分支可调用对象；仅在
            ``fallback_to_legacy_video_service=true`` 且发生服务侧故障
            （502/504/429 类）时启用，输入错误类故障不降级。

    Raises:
        LongVideoBadRequestError: 路径越出共享根 / 服务判定输入非法 / 无分段产出。
        LongVideoServiceUnavailableError: LV-Service 或 VLM 不可达、段描述全部失败。
        LongVideoTimeoutError: 分段任务或等待超时。
        LongVideoConcurrencyError: 服务并发闸门满。
    """
    cfg_dict = _config_manager.get_long_video_config()
    cfg = LongVideoConfig(**{k: cfg_dict.get(k) for k in _CONFIG_FIELDS if k in cfg_dict})
    client = LongVideoServiceClient(cfg)

    try:
        video_relpath = to_relpath(cfg.shared_root, file_path)
    except LongVideoBadRequestError as exc:
        raise LongVideoBadRequestError(
            f"视频文件不在共享根目录下（shared_root={cfg.shared_root}），"
            f"请将上传目录配置到共享根之内：{exc}"
        ) from exc

    # 端到端观测计时（[LV-E2E] 日志的各分项时间戳）
    _t_e2e0 = time.monotonic()
    # 协议对齐用绝对路径（ref_id 哈希源 / youzhen isfile 校验链均使用该值）
    video_abspath = os.path.abspath(str(file_path))
    task_id = await client.submit(video_relpath)
    _t_submitted = time.monotonic()
    logger.info(
        f"long-video segment task submitted: task_id={task_id}, "
        f"relpath={video_relpath}, size={file_size}"
    )
    try:
        result = await client.wait(task_id)
    except LongVideoBadRequestError:
        raise  # 输入错误不降级
    except (LongVideoTimeoutError, LongVideoConcurrencyError, LongVideoServiceUnavailableError):
        if cfg.fallback_to_legacy_video_service and legacy_fallback is not None:
            logger.warning(f"long-video branch failed (task={task_id}), falling back to legacy video service")
            return await legacy_fallback(file_path, file_size)
        raise
    _t_segmented = time.monotonic()

    segments = result.get("segments") or []
    if not segments:
        raise LongVideoBadRequestError("长视频服务未产出任何分段，请检查视频内容或服务日志")

    settings = _get_vlm_settings()
    semaphore = asyncio.Semaphore(cfg.describe_concurrency)

    async def _describe_or_skip(segment: Dict[str, Any]) -> Optional[Document]:
        try:
            description = await _describe_segment(segment, cfg.shared_root, settings, semaphore)
            if not description:
                logger.warning(f"empty description for segment {segment.get('segment_index')}, skipping")
                return None
            return _segment_to_document(segment, description, result, video_relpath, video_abspath)
        except Exception as exc:  # noqa: BLE001  段级失败容忍（其余段继续），汇总日志定位
            logger.warning(f"describe segment {segment.get('segment_index')} failed, skipping: {exc}")
            return None

    docs = await asyncio.gather(*[_describe_or_skip(seg) for seg in segments])
    docs = [d for d in docs if d is not None]
    if not docs:
        raise LongVideoServiceUnavailableError(
            f"全部 {len(segments)} 个分段的描述生成均失败，请检查 VLM 服务状态"
        )
    logger.info(
        f"long-video processing completed: {len(docs)}/{len(segments)} segments described, "
        f"task_id={task_id}, duration={result.get('video_duration_sec', 0.0):.1f}s, "
        f"processing={result.get('processing_time_sec', 0.0):.1f}s"
    )
    # 端到端观测日志（带识别 tag；key 后括号内为该值含义，grep 关键字 [LV-E2E]）
    _t_described = time.monotonic()
    logger.info(
        f"[LV-E2E] task_id={task_id}, video={video_relpath}, "
        f"e2e_sec(RAG侧长视频编排端到端总耗时:提交+等待分段+VLM描述)={_t_described - _t_e2e0:.3f}, "
        f"submit_sec(提交分段请求耗时)={_t_submitted - _t_e2e0:.3f}, "
        f"wait_sec(轮询等待LV-Service分段完成耗时,含服务端排队)={_t_segmented - _t_submitted:.3f}, "
        f"describe_sec(VLM段描述耗时,并发度={cfg.describe_concurrency})={_t_described - _t_segmented:.3f}, "
        f"lv_processing_sec(LV-Service服务端分段耗时,服务自报)={result.get('processing_time_sec', 0.0):.3f}, "
        f"segments_described(成功描述段数/总段数)={len(docs)}/{len(segments)}, "
        f"video_duration_sec(视频时长)={result.get('video_duration_sec', 0.0):.3f}"
    )

    # 帧资产注册 + LV 结果落盘（best-effort：失败仅告警，不影响入库主流程）。
    # 注册后 /video_frames/{ref_id} 端点即可按 chunk metadata 中的 ref_id 取回
    # 片段代表帧；{视频}.lv_result.json 留存 LV-Service 完整结果（溯源/调试用）。
    try:
        registered = await asyncio.to_thread(
            register_frames, cfg.shared_root, video_abspath, video_relpath, segments
        )
        logger.info(f"[LV-FRAMES] 帧索引注册完成: {registered}/{len(segments)} segments, "
                    f"video={video_relpath}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[LV-FRAMES] 帧索引注册失败（不影响入库）: {exc}")
    try:
        await asyncio.to_thread(
            _persist_lv_result, video_abspath, task_id, result
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[LV-FRAMES] LV 结果落盘失败（不影响入库）: {exc}")
    return docs


def _persist_lv_result(video_abspath: str, task_id: str, result: Dict[str, Any]) -> None:
    """LV-Service 完整结果写入 {视频绝对路径}.lv_result.json（共享目录内，双容器可见）。"""
    sidecar = f"{os.path.abspath(str(video_abspath))}.lv_result.json"
    payload = {"task_id": task_id, "lv_result": result}
    tmp = f"{sidecar}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, sidecar)
