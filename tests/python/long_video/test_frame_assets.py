"""frame_assets 单元测试：ref_id 规则、注册/查询/解析、索引持久化与边界。"""

import json
import os

import pytest

from jianghuai_app import frame_assets as fa


@pytest.fixture(autouse=True)
def _clean_cache():
    fa._reset_cache()
    yield
    fa._reset_cache()


def _make_video_tree(root, name="demo.mp4"):
    """构造 shared_root 下的视频 + 帧文件，返回 (video_abs, segments)。"""
    video = root / "videos" / name
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"fake-mp4")
    frames_dir = root / "frames" / "demo"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_files = []
    for i in range(2):
        f = frames_dir / f"seg0_f{i}.jpg"
        f.write_bytes(f"jpeg-{i}".encode())
        frame_files.append(f)
    relpaths = [os.path.relpath(f, root).replace(os.sep, "/") for f in frame_files]
    segments = [
        {"segment_index": 3, "start_time": 62.0, "end_time": 87.5,
         "frame_relpaths": relpaths, "n_selected_frames": 2},
    ]
    return str(video), segments


def test_ref_id_matches_youzhen_protocol_vector():
    """ref_id 必须与 youzhen _source_ref_id 视频分支规则一致（防双仓漂移）。

    向量：sha1('/home/share/videos/demo.mp4')[:12] == '2a8aa05aec86'。
    """
    assert fa.video_ref_id("/home/share/videos/demo.mp4", 3) == "video_2a8aa05aec86_s0003"
    assert fa.video_ref_id("/home/share/videos/demo.mp4", 0) == "video_2a8aa05aec86_s0000"
    assert fa.video_ref_id("other.mp4", 12) == "video_" + __import__("hashlib").sha1(
        b"other.mp4").hexdigest()[:12] + "_s0012"


def test_register_list_resolve_roundtrip(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    video, segments = _make_video_tree(tmp_path / "share")

    registered = fa.register_frames(root, video, "videos/demo.mp4", segments)
    assert registered == 1

    ref = fa.video_ref_id(video, 3)
    entry = fa.list_frames(root, ref)
    assert entry is not None
    assert entry["video_path"] == os.path.abspath(video)
    assert entry["video_relpath"] == "videos/demo.mp4"
    assert entry["segment_index"] == 3
    assert entry["start_time"] == 62.0
    assert entry["end_time"] == 87.5
    assert entry["frame_count"] == 2

    p0 = fa.resolve_frame(root, ref, 0)
    p1 = fa.resolve_frame(root, ref, 1)
    assert p0 and p1 and p0 != p1
    with open(p0, "rb") as fh:
        assert fh.read() == b"jpeg-0"


def test_resolve_frame_bounds_and_unknown(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    video, segments = _make_video_tree(tmp_path / "share")
    fa.register_frames(root, video, "videos/demo.mp4", segments)
    ref = fa.video_ref_id(video, 3)

    assert fa.resolve_frame(root, ref, 2) is None   # 越上界
    assert fa.resolve_frame(root, ref, -1) is None   # 越下界
    assert fa.resolve_frame(root, "video_unknown_s0001", 0) is None  # 未注册


def test_resolve_frame_rejects_path_escape(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    video, _ = _make_video_tree(tmp_path / "share")
    evil = [{
        "segment_index": 0, "start_time": 0.0, "end_time": 10.0,
        "frame_relpaths": ["../../etc/passwd.jpg"],
    }]
    fa.register_frames(root, video, "videos/demo.mp4", evil)
    ref = fa.video_ref_id(video, 0)
    assert fa.list_frames(root, ref) is not None
    assert fa.resolve_frame(root, ref, 0) is None  # 越根路径被拒绝


def test_index_persist_and_lazy_reload(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    video, segments = _make_video_tree(tmp_path / "share")
    fa.register_frames(root, video, "videos/demo.mp4", segments)
    ref = fa.video_ref_id(video, 3)

    # 模拟后端重启：清空内存缓存后应能从索引文件恢复
    fa._reset_cache()
    assert fa.list_frames(root, ref) is not None
    assert fa.resolve_frame(root, ref, 0) is not None
    assert fa.find_video_by_ref(root, ref) == os.path.abspath(video)

    # 索引文件结构校验
    with open(os.path.join(root, fa.FRAME_INDEX_FILENAME), encoding="utf-8") as fh:
        raw = json.load(fh)
    assert raw["version"] == 1
    assert ref in raw["entries"]


def test_register_idempotent_overwrite(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    video, segments = _make_video_tree(tmp_path / "share")
    fa.register_frames(root, video, "videos/demo.mp4", segments)
    ref = fa.video_ref_id(video, 3)

    updated = [{"segment_index": 3, "start_time": 1.0, "end_time": 2.0,
                 "frame_relpaths": ["frames/a.jpg"]}]
    fa.register_frames(root, video, "videos/demo.mp4", updated)
    entry = fa.list_frames(root, ref)
    assert entry["start_time"] == 1.0
    assert entry["frame_count"] == 1


def test_register_empty_segments_writes_nothing(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    assert fa.register_frames(root, str(tmp_path / "v.mp4"), "v.mp4", []) == 0
    assert not os.path.exists(os.path.join(root, fa.FRAME_INDEX_FILENAME))


def test_corrupt_index_treated_as_empty(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, fa.FRAME_INDEX_FILENAME), "w", encoding="utf-8") as fh:
        fh.write("{not valid json")
    fa._reset_cache()
    assert fa.list_frames(root, "video_x_s0000") is None  # 不抛异常


def test_find_video_by_ref_missing_file(tmp_path):
    root = str(tmp_path / "share")
    os.makedirs(root, exist_ok=True)
    video, segments = _make_video_tree(tmp_path / "share")
    fa.register_frames(root, video, "videos/demo.mp4", segments)
    ref = fa.video_ref_id(video, 3)
    os.remove(video)
    assert fa.find_video_by_ref(root, ref) is None
