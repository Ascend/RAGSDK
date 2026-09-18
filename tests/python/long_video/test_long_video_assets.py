"""long_video 编排层资产对接单测：metadata 对齐、帧注册、LV 结果落盘。

全部 mock（LV-Service 客户端 + VLM 描述），不依赖 NPU/外部服务。
"""

import asyncio
import json
import os

import pytest

from jianghuai_app import frame_assets as fa
from jianghuai_app import long_video as lv
from mx_rag.long_video import LongVideoServiceUnavailableError


FAKE_RESULT = {
    "segments": [
        {"segment_index": 0, "start_time": 0.0, "end_time": 25.0,
         "frame_relpaths": ["frames/d/f0.jpg", "frames/d/f1.jpg"], "n_selected_frames": 2},
        {"segment_index": 1, "start_time": 25.0, "end_time": 50.0,
         "frame_relpaths": ["frames/d/f2.jpg"], "n_selected_frames": 1},
    ],
    "total_segments": 2,
    "video_duration_sec": 50.0,
    "processing_time_sec": 6.0,
    "lambda_penalty": 0.42,
}


class _FakeClient:
    def __init__(self, cfg):
        self.cfg = cfg

    async def submit(self, relpath):
        return "task-fake-1"

    async def wait(self, task_id):
        return dict(FAKE_RESULT)


class _StubConfig:
    def __init__(self, root):
        self._root = root

    def get_long_video_config(self):
        return {"service_url": "http://lv", "shared_root": self._root,
                "fallback_to_legacy_video_service": False}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """构造 shared_root + 视频文件 + 帧文件，桩掉客户端/配置/VLM。"""
    root = tmp_path / "share"
    video = root / "videos" / "long.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"fake-mp4")
    frames = root / "frames" / "d"
    frames.mkdir(parents=True)
    for name in ("f0.jpg", "f1.jpg", "f2.jpg"):
        (frames / name).write_bytes(f"jpeg-{name}".encode())

    monkeypatch.setattr(lv, "_config_manager", _StubConfig(str(root)))
    monkeypatch.setattr(lv, "LongVideoServiceClient", _FakeClient)
    monkeypatch.setattr(lv, "_get_vlm_settings", lambda: {
        "url": "http://vlm", "model_name": "m", "token": "", "max_tokens": 100,
        "temperature": 0.1, "timeout": 1,
    })

    async def _fake_describe(segment, shared_root, settings, semaphore):
        return f"片段 {segment['segment_index']} 的描述文本"

    monkeypatch.setattr(lv, "_describe_segment", _fake_describe)
    fa._reset_cache()
    yield str(root), str(video)
    fa._reset_cache()


def _run(coro):
    return asyncio.run(coro)


def test_process_long_video_metadata_and_assets(env):
    root, video = env
    docs = _run(lv.process_long_video(video, 1234))

    assert len(docs) == 2
    for doc in docs:
        md = doc.metadata
        # 协议对齐断言
        assert md["source_type"] == "video"          # 白名单值（原 long_video_kts）
        assert md["pipeline"] == "long_video_kts"    # 溯源标识保留
        assert md["type"] == "video"
        assert os.path.isabs(md["source"]) and md["source"] == os.path.abspath(video)
        assert md["video_path"] == os.path.abspath(video)
        assert md["video_relpath"] == "videos/long.mp4"
        assert md["ref_id"] == fa.video_ref_id(os.path.abspath(video), md["segment_index"])
        # 回归断言：metadata 值必须全为标量（mx_rag add_file 的 validate_sequence
        # 拒绝嵌套序列——frame_relpaths 列表曾致入库阶段 ValueError）
        for value in md.values():
            assert value is None or isinstance(value, (str, int, float, bool)), \
                f"metadata 含非标量值（会被 mx_rag 拒绝）: {value!r}"
        # 既有字段不回归
        assert "start_time_str" in md and "end_time_str" in md
        assert md["total_segments"] == 2 and md["kts_lambda"] == 0.42

    assert docs[0].metadata["ref_id"].endswith("_s0000")
    assert docs[1].metadata["ref_id"].endswith("_s0001")

    # 帧索引已注册且可解析到真实文件
    ref0 = docs[0].metadata["ref_id"]
    assert fa.list_frames(root, ref0)["frame_count"] == 2
    p = fa.resolve_frame(root, ref0, 0)
    assert p and os.path.isfile(p)

    # LV 结果 sidecar 落盘（双容器可见）
    sidecar = f"{os.path.abspath(video)}.lv_result.json"
    assert os.path.isfile(sidecar)
    with open(sidecar, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["task_id"] == "task-fake-1"
    assert payload["lv_result"]["total_segments"] == 2


def test_register_only_after_describe_success(env, monkeypatch):
    """全部段描述失败时应抛错且不注册帧索引（注册仅在成功路径执行）。"""
    root, video = env

    async def _fail(segment, shared_root, settings, semaphore):
        raise RuntimeError("vlm down")

    monkeypatch.setattr(lv, "_describe_segment", _fail)
    with pytest.raises(LongVideoServiceUnavailableError):
        _run(lv.process_long_video(video, 1234))
    assert not os.path.exists(os.path.join(root, fa.FRAME_INDEX_FILENAME))
    assert not os.path.exists(f"{os.path.abspath(video)}.lv_result.json")


def test_asset_failure_does_not_block_ingest(env, monkeypatch):
    """帧注册/LV 落盘失败仅告警，入库主流程不受影响。"""
    root, video = env

    def _boom(shared_root, video_abspath, video_relpath, segments):
        raise OSError("disk full")

    monkeypatch.setattr(lv, "register_frames", _boom)
    docs = _run(lv.process_long_video(video, 1234))
    assert len(docs) == 2  # 主流程正常返回
    # LV sidecar 仍应写入（两个 best-effort 分支互相独立）
    assert os.path.isfile(f"{os.path.abspath(video)}.lv_result.json")
