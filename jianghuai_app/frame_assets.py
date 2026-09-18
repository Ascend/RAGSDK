"""长视频片段帧资产注册、索引与查询。

职责（多模态输出对接，jianghuai ↔ youzhen 协议支撑）：
- 入库侧：``long_video.process_long_video`` 分段完成后调用 ``register_frames``，
  将每个分段的代表帧相对路径注册到全局索引 ``{shared_root}/.lv_frame_index.json``；
- 检索侧：``/video_frames/{ref_id}`` 系列端点通过 ``list_frames`` /
  ``resolve_frame`` 查询片段元信息与帧文件；youzhen 侧 ``multimodal_rag``
  重启恢复通过 ``find_video_by_ref`` 反查视频绝对路径。

设计要点（均不侵入现有功能）：
- 纯模块：不 import 应用配置（shared_root 由调用方传入），可独立单测；
- 真源为索引文件：内存字典仅作缓存（lazy 加载），后端重启后首次查询
  自动从索引文件恢复，无需重新入库；
- 原子写：临时文件 + ``os.replace``；``threading.Lock`` 串行化并发上传的
  读-改-写（关键区为小文件读写，毫秒级；上传流程经 ``asyncio.to_thread``
  调用本函数，不阻塞事件循环）；
- 安全：帧路径经 ``resolve_under_root`` 解析（拒绝 ``..``/绝对路径/越根），
  端点入参仅 ref_id + 整数序号，无任意路径读取面；
- ref_id 规则：``video_{sha1(视频绝对路径)[:12]}_s{段序号:04d}``，与 youzhen
  ``multimodal_rag._source_ref_id`` 视频分支一致（长视频 chunk metadata 预写
  该值，youzhen 入库代码 explicit ref_id 优先，两侧口径天然一致）。
"""

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from mx_rag.long_video.errors import LongVideoBadRequestError
from mx_rag.long_video.paths import resolve_under_root

FRAME_INDEX_FILENAME = ".lv_frame_index.json"
_INDEX_VERSION = 1

# 内存缓存：ref_id -> 分段条目（真源为索引文件，此处仅加速查询）
_CACHE: Dict[str, Dict[str, Any]] = {}
# 已完成 lazy 加载的 shared_root 集合（切换 shared_root 配置后仍能加载新根）
_LOADED_ROOTS: set = set()
# 并发上传时串行化索引的读-改-写（单后端进程内有效）
_INDEX_LOCK = threading.Lock()


def video_ref_id(video_abspath: str, segment_index: int) -> str:
    """生成长视频分段 ref_id（与 youzhen multimodal_rag._source_ref_id 视频分支一致）。

    格式：``video_{sha1(str(视频绝对路径))[:12]}_s{segment_index:04d}``。
    """
    digest = hashlib.sha1(str(video_abspath).encode("utf-8")).hexdigest()[:12]
    return f"video_{digest}_s{int(segment_index):04d}"


def _index_path(shared_root: str) -> Path:
    return Path(shared_root) / FRAME_INDEX_FILENAME


def _load_index(shared_root: str) -> Dict[str, Dict[str, Any]]:
    """加载索引到内存缓存（幂等；文件缺失/损坏按空索引处理，不抛异常）。"""
    root_key = os.path.realpath(str(shared_root))
    if root_key not in _LOADED_ROOTS:
        try:
            raw = json.loads(_index_path(shared_root).read_text(encoding="utf-8"))
            entries = raw.get("entries") if isinstance(raw, dict) else None
            if isinstance(entries, dict):
                _CACHE.update(entries)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning(f"[LV-FRAMES] 帧索引读取失败（按空索引处理）: {exc}")
        _LOADED_ROOTS.add(root_key)
    return _CACHE


def _persist_index(shared_root: str, cache: Dict[str, Dict[str, Any]]) -> None:
    """全量落盘索引（临时文件 + os.replace 原子替换；失败仅告警不影响主流程）。"""
    path = _index_path(shared_root)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(
            json.dumps({"version": _INDEX_VERSION, "entries": cache}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning(f"[LV-FRAMES] 帧索引写入失败（不影响入库）: {exc}")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _entry_from_segment(video_abspath: str, video_relpath: str, seg: Any) -> Optional[dict]:
    """单个分段 -> 索引条目；缺少 segment_index 视为不可注册返回 None。"""
    if not isinstance(seg, dict):
        return None
    idx = seg.get("segment_index")
    if idx is None:
        return None
    relpaths = seg.get("frame_relpaths")
    if not isinstance(relpaths, list):
        relpaths = []
    try:
        start_time = float(seg.get("start_time", 0.0) or 0.0)
        end_time = float(seg.get("end_time", 0.0) or 0.0)
    except (TypeError, ValueError):
        start_time, end_time = 0.0, 0.0
    return {
        "video_path": os.path.abspath(str(video_abspath)),
        "video_relpath": str(video_relpath),
        "segment_index": int(idx),
        "start_time": start_time,
        "end_time": end_time,
        "frame_relpaths": [str(p) for p in relpaths],
    }


def register_frames(shared_root: str, video_abspath: str, video_relpath: str,
                    segments: List[dict]) -> int:
    """将一个视频全部分段的帧信息注册进索引；返回注册条数。

    同步函数（上传流程经 ``asyncio.to_thread`` 调用）；幂等：同视频重复
    注册覆盖旧条目。失败语义由调用方决定（long_video 侧 best-effort，
    不阻断入库主流程）。
    """
    entries: Dict[str, dict] = {}
    for seg in segments or []:
        entry = _entry_from_segment(video_abspath, video_relpath, seg)
        if entry is None:
            continue
        entries[video_ref_id(video_abspath, entry["segment_index"])] = entry
    if not entries:
        return 0
    with _INDEX_LOCK:
        cache = _load_index(shared_root)
        cache.update(entries)
        _persist_index(shared_root, cache)
    return len(entries)


def list_frames(shared_root: str, ref_id: str) -> Optional[dict]:
    """查询片段帧元信息（不含帧文件本体）；未注册返回 None。"""
    entry = _load_index(shared_root).get(ref_id)
    if not isinstance(entry, dict):
        return None
    return {
        "ref_id": ref_id,
        "video_path": entry.get("video_path"),
        "video_relpath": entry.get("video_relpath"),
        "segment_index": entry.get("segment_index"),
        "start_time": entry.get("start_time"),
        "end_time": entry.get("end_time"),
        "frame_count": len(entry.get("frame_relpaths") or []),
    }


def resolve_frame(shared_root: str, ref_id: str, frame_index: int) -> Optional[str]:
    """解析第 frame_index 帧的绝对路径；越界/未注册/路径非法返回 None。"""
    entry = _load_index(shared_root).get(ref_id)
    relpaths = entry.get("frame_relpaths") if isinstance(entry, dict) else None
    relpaths = relpaths or []
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        return None
    if frame_index < 0 or frame_index >= len(relpaths):
        return None
    try:
        return resolve_under_root(shared_root, relpaths[frame_index])
    except LongVideoBadRequestError as exc:
        logger.warning(f"[LV-FRAMES] 帧路径非法（ref={ref_id}, i={frame_index}）: {exc}")
        return None


def find_video_by_ref(shared_root: str, ref_id: str) -> Optional[str]:
    """按 ref_id 反查视频绝对路径（youzhen 侧重启恢复用）；文件不存在返回 None。"""
    entry = _load_index(shared_root).get(ref_id)
    path = entry.get("video_path") if isinstance(entry, dict) else None
    if path and os.path.isfile(str(path)):
        return str(path)
    return None


def _reset_cache() -> None:
    """清空内存缓存（仅单测使用）。"""
    _CACHE.clear()
    _LOADED_ROOTS.clear()
