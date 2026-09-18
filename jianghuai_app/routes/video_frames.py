"""长视频片段代表帧访问端点（多模态输出对接）。

数据合同：
- ``GET /video_frames/{ref_id}``          片段元信息 + 帧列表（JSON）
- ``GET /video_frames/{ref_id}/{frame_index}``  第 frame_index 帧 JPEG（FileResponse）

ref_id 由长视频入库时写入 chunk metadata（``frame_assets.video_ref_id``，
与 youzhen ``multimodal_rag._source_ref_id`` 视频分支同规则），前端从检索
响应 ``sources[].ref_id`` / ``sources[].metadata.frame_relpaths`` 获得后按需取帧。

无 ffmpeg 依赖（帧文件由 LV-Service 在分段阶段写入 shared_root）；
未配置长视频或 ref 未注册时返回 404，前端按缺省处理，不影响既有功能。
"""

import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from ..frame_assets import list_frames, resolve_frame
from ..runtime import _config_manager


router = APIRouter()


def _get_shared_root() -> str:
    """读取长视频共享根配置；未配置时抛 404（长视频功能未启用）。"""
    cfg = _config_manager.get_long_video_config() or {}
    root = str(cfg.get("shared_root") or "").strip()
    if not root:
        raise HTTPException(status_code=404, detail="长视频功能未配置（long_video.shared_root 为空）")
    return root


@router.get("/video_frames/{ref_id}")
async def video_frames(ref_id: str):
    root = _get_shared_root()
    entry = list_frames(root, ref_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"视频片段未注册: {ref_id}")
    frames = [
        {"frame_index": i, "url": f"/video_frames/{ref_id}/{i}"}
        for i in range(entry["frame_count"])
    ]
    # 不透出服务器内部绝对路径（video_path），仅返回检索/展示所需字段
    return JSONResponse(content={
        "ref_id": entry["ref_id"],
        "video_relpath": entry["video_relpath"],
        "segment_index": entry["segment_index"],
        "start_time": entry["start_time"],
        "end_time": entry["end_time"],
        "frame_count": entry["frame_count"],
        "frames": frames,
    })


@router.get("/video_frames/{ref_id}/{frame_index}")
async def video_frame(ref_id: str, frame_index: int):
    root = _get_shared_root()
    path = resolve_frame(root, ref_id, frame_index)
    if path is None:
        raise HTTPException(status_code=404, detail=f"帧不存在: {ref_id}#{frame_index}")
    if not os.path.isfile(path):
        logger.warning(f"[LV-FRAMES] 帧索引指向的文件缺失: {path}")
        raise HTTPException(status_code=404, detail=f"帧文件不存在: {ref_id}#{frame_index}")
    return FileResponse(path, media_type="image/jpeg")
