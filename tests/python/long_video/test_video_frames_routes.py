"""video_frames 路由单元测试（TestClient + monkeypatch 配置桩）。"""

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from jianghuai_app import frame_assets as fa
from jianghuai_app.routes import video_frames as vf


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """独立 FastAPI 应用 + shared_root 配置桩 + 已注册的一个片段。"""
    root = tmp_path / "share"
    root.mkdir()
    video = root / "videos" / "demo.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"fake-mp4")
    frames_dir = root / "frames" / "demo"
    frames_dir.mkdir(parents=True)
    relpaths = []
    for i in range(2):
        f = frames_dir / f"seg0_f{i}.jpg"
        f.write_bytes(f"jpeg-{i}".encode())
        relpaths.append(os.path.relpath(f, root).replace(os.sep, "/"))
    segments = [{"segment_index": 3, "start_time": 62.0, "end_time": 87.5,
                 "frame_relpaths": relpaths}]
    fa._reset_cache()
    fa.register_frames(str(root), str(video), "videos/demo.mp4", segments)

    class _StubConfig:
        @staticmethod
        def get_long_video_config():
            return {"shared_root": str(root)}

    monkeypatch.setattr(vf, "_config_manager", _StubConfig())
    app = FastAPI()
    app.include_router(vf.router)
    yield TestClient(app), fa.video_ref_id(str(video), 3)
    fa._reset_cache()


def test_list_frames_endpoint(client):
    tc, ref = client
    resp = tc.get(f"/video_frames/{ref}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ref_id"] == ref
    assert data["video_relpath"] == "videos/demo.mp4"
    assert data["segment_index"] == 3
    assert data["start_time"] == 62.0
    assert data["end_time"] == 87.5
    assert data["frame_count"] == 2
    assert [f["frame_index"] for f in data["frames"]] == [0, 1]
    assert data["frames"][0]["url"] == f"/video_frames/{ref}/0"
    # 不透出服务器内部绝对路径
    assert "video_path" not in data


def test_get_frame_returns_jpeg_bytes(client):
    tc, ref = client
    resp = tc.get(f"/video_frames/{ref}/0")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"
    assert resp.content == b"jpeg-0"
    resp1 = tc.get(f"/video_frames/{ref}/1")
    assert resp1.content == b"jpeg-1"


def test_frame_out_of_range_is_404(client):
    tc, ref = client
    assert tc.get(f"/video_frames/{ref}/2").status_code == 404
    assert tc.get(f"/video_frames/{ref}/-1").status_code == 404


def test_non_integer_frame_index_is_422(client):
    tc, ref = client
    assert tc.get(f"/video_frames/{ref}/abc").status_code == 422


def test_unknown_ref_is_404(client):
    tc, _ = client
    assert tc.get("/video_frames/video_nope_s0009").status_code == 404


def test_unconfigured_shared_root_is_404(tmp_path, monkeypatch):
    fa._reset_cache()

    class _EmptyConfig:
        @staticmethod
        def get_long_video_config():
            return {}

    monkeypatch.setattr(vf, "_config_manager", _EmptyConfig())
    app = FastAPI()
    app.include_router(vf.router)
    tc = TestClient(app)
    resp = tc.get("/video_frames/video_any_s0000")
    assert resp.status_code == 404
