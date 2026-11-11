"""多模态输出协议集成测试（youzhen 侧）。

覆盖长视频 chunk 元数据 → 同事入库注入（documents._prepare_texts_and_metadata）
→ 检索归一化（multimodal_rag._normalize_source）→ 重启恢复（_asset_url）
全链路的关键断言，验证 jianghuai 侧 metadata 对齐后协议自动走通。
"""

import os
from pathlib import Path

import pytest

from jianghuai_app import documents
from jianghuai_app import frame_assets as fa
from jianghuai_app import long_video as lv
from jianghuai_app import multimodal_rag as mr


LV_RESULT = {
    "total_segments": 2,
    "video_duration_sec": 90.0,
    "processing_time_sec": 6.0,
    "lambda_penalty": 0.4,
}


@pytest.fixture()
def protocol_env(tmp_path, monkeypatch):
    """shared_root + 视频 + 帧 + 一个已注册分段；隔离协议内存注册表。"""
    root = tmp_path / "share"
    video = root / "videos" / "demo.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"fake-mp4")
    frames = root / "frames" / "demo"
    frames.mkdir(parents=True)
    for name in ("f0.jpg", "f1.jpg"):
        (frames / name).write_bytes(b"jpeg")

    seg = {"segment_index": 3, "start_time": 62.0, "end_time": 87.5,
           "frame_relpaths": ["frames/demo/f0.jpg", "frames/demo/f1.jpg"],
           "n_selected_frames": 2}
    video_abspath = os.path.abspath(str(video))
    fa._reset_cache()
    fa.register_frames(str(root), video_abspath, "videos/demo.mp4", [seg])

    saved_assets = dict(mr._SOURCE_ASSETS)
    saved_video_seg = dict(mr._VIDEO_SEGMENTS)
    mr._SOURCE_ASSETS.clear()
    mr._VIDEO_SEGMENTS.clear()

    class _Cfg:
        @staticmethod
        def get_long_video_config():
            return {"shared_root": str(root)}

    monkeypatch.setattr(mr, "_config_manager", _Cfg())
    yield {
        "root": str(root),
        "video": video_abspath,
        "segment": seg,
        "ref": fa.video_ref_id(video_abspath, 3),
    }
    mr._SOURCE_ASSETS.clear()
    mr._SOURCE_ASSETS.update(saved_assets)
    mr._VIDEO_SEGMENTS.clear()
    mr._VIDEO_SEGMENTS.update(saved_video_seg)
    fa._reset_cache()


def test_ingest_injects_video_marker_and_registers_asset(protocol_env):
    """入库链路：长视频 metadata 触发同事的注入逻辑（前缀标记 + 资产注册）。"""
    env = protocol_env
    doc = lv._segment_to_document(env["segment"], "片段描述", LV_RESULT,
                                  "videos/demo.mp4", env["video"])
    texts, meta = documents._prepare_texts_and_metadata([doc])

    assert len(texts) == 1
    assert texts[0].startswith(f"视频证据：video://{env['ref']}\n")
    assert texts[0].endswith("片段描述")
    assert meta[0]["ref_id"] == env["ref"]
    assert meta[0]["source_type"] == "video"
    # 回归断言：metadata 值必须全为标量（mx_rag validate_sequence 拒绝嵌套列表，
    # frame_relpaths 曾致 add_file 阶段 ValueError → 界面入库报错）
    for value in meta[0].values():
        assert value is None or isinstance(value, (str, int, float, bool)), \
            f"metadata 含非标量值: {value!r}"
    # 入库时注册资产表（serve_multimodal_asset 的取片来源之一）
    assert mr._SOURCE_ASSETS[env["ref"]] == env["video"]


def test_normalize_source_exposes_protocol_fields(protocol_env):
    """检索链路：_normalize_source 产出播放切片与取帧所需的全部字段。"""
    env = protocol_env
    doc = lv._segment_to_document(env["segment"], "片段描述", LV_RESULT,
                                  "videos/demo.mp4", env["video"])
    content = f"视频证据：video://{env['ref']}\n片段描述"

    item = mr._normalize_source(content, dict(doc.metadata), 0.87, 1, "kb1")
    src = item["source"]

    assert src["source_type"] == "video"
    assert src["ref_id"] == env["ref"]
    assert src["asset_url"] == f"/multimodal_asset/kb1/{env['ref']}"
    # 数值优先修复：start_time 应为 62.0 而非 "00:01:02"
    assert src["start_time"] == 62.0
    assert src["end_time"] == 87.5
    # 帧字段增强：前端据此渲染缩略图
    assert src["frame_count"] == 2
    assert src["frame_url"] == f"/video_frames/{env['ref']}"
    # 视频分段注册（ffmpeg 切片依赖数值 start/end）
    assert mr._VIDEO_SEGMENTS[env["ref"]]["start_time"] == 62.0
    assert mr._VIDEO_SEGMENTS[env["ref"]]["end_time"] == 87.5


def test_zero_start_time_stays_numeric(protocol_env):
    """坑1回归：start_time=0.0（首段）不得因 or 链落入 start_time_str。"""
    env = protocol_env
    seg0 = {"segment_index": 0, "start_time": 0.0, "end_time": 25.0,
            "frame_relpaths": ["frames/demo/f0.jpg"], "n_selected_frames": 1}
    doc = lv._segment_to_document(seg0, "首段", LV_RESULT, "videos/demo.mp4", env["video"])
    ref0 = fa.video_ref_id(env["video"], 0)
    fa.register_frames(env["root"], env["video"], "videos/demo.mp4", [seg0])

    content = f"视频证据：video://{ref0}\n首段"
    item = mr._normalize_source(content, dict(doc.metadata), 0.9, 1, "kb1")

    assert item["source"]["start_time"] == 0.0
    assert item["source"]["end_time"] == 25.0


def test_restart_recovery_via_frame_index(protocol_env):
    """重启恢复：内存注册表清空 + 稀疏 metadata（graph 节点形态）→ 帧索引恢复。"""
    env = protocol_env
    sparse = {"type": "video"}  # 无 source/video_path，模拟旧图谱节点

    url = mr._asset_url("kb1", env["ref"], sparse)

    assert url == f"/multimodal_asset/kb1/{env['ref']}"
    assert mr._SOURCE_ASSETS[env["ref"]] == env["video"]
    # 时间段从帧索引恢复（切片可用），并回写 metadata
    assert sparse["start_time"] == 62.0
    assert sparse["end_time"] == 87.5


def test_graph_node_content_carries_marker(protocol_env):
    """图谱路径回归：标记须写回 doc.page_content（图谱 raw_text 节点名），
    否则 graph/fusion 检索的节点无标记，_normalize_source 判为 text（纯文本输出）。
    """
    env = protocol_env
    doc = lv._segment_to_document(env["segment"], "片段描述", LV_RESULT,
                                  "videos/demo.mp4", env["video"])
    original_content = doc.page_content
    texts, meta = documents._prepare_texts_and_metadata([doc])

    # 标记已写回 doc（图谱节点与 chunk 库内容一致）
    assert doc.page_content == texts[0]
    assert doc.page_content != original_content

    # 模拟 graph_query：节点内容 + 空 metadata（retrieve_graph_with_ppr 的
    # chunks_info 不带 metadata）→ 靠 content 标记 + 帧索引恢复视频源
    graph_chunk_content = doc.page_content
    item = mr._normalize_source(graph_chunk_content, {}, 0.8, 1, "kb1")
    src = item["source"]
    assert src["source_type"] == "video"
    assert src["ref_id"] == env["ref"]
    assert src["asset_url"] == f"/multimodal_asset/kb1/{env['ref']}"
    assert src["start_time"] == 62.0
    assert src["end_time"] == 87.5
    assert src.get("frame_count") == 2
    assert src.get("frame_url") == f"/video_frames/{env['ref']}"


def test_standalone_caption_resolves_original_image(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from jianghuai_app import media_store

    image = tmp_path / "轮胎 展示.PNG"
    image.write_bytes(b"test image")
    source = str(image.with_suffix(".md"))
    doc = SimpleNamespace(page_content="蓝色轮胎", metadata={"source": source})
    monkeypatch.setattr(mr, "_UPLOADED_IMAGE_PATHS", {})
    monkeypatch.setattr(media_store, "upload_file_dir", str(tmp_path))
    documents._annotate_media_documents([doc], str(image))
    texts, metadata = documents._prepare_texts_and_metadata([doc])
    assert metadata[0]["source"] == source
    evidence = mr._normalize_source(texts[0], metadata[0], 1.0, 1, "test")["source"]
    assert evidence["source_type"] == "image"
    assert evidence["file_name"] == image.name
    assert evidence["asset_url"].endswith("/" + evidence["ref_id"])
    response = asyncio.run(mr.serve_multimodal_asset("test", evidence["ref_id"]))
    assert Path(response.path).read_bytes() == b"test image"

    media_store.MediaAssetStore("test").put_file(image)
    image.write_bytes(b"replacement")
    mr._UPLOADED_IMAGE_PATHS.clear()
    graph_hit = mr._normalize_source(doc.page_content, {}, 1.0, 1, "test")["source"]
    assert graph_hit["asset_url"] == evidence["asset_url"]
    response = asyncio.run(mr.serve_multimodal_asset("test", graph_hit["ref_id"]))
    assert Path(response.path).read_bytes() == b"test image"
    assert not mr._normalize_source(doc.page_content, {}, 1.0, 1, "other")["source"]["asset_url"]

    embedded = SimpleNamespace(page_content="图片证据：images/wheel.png", metadata={})
    documents._annotate_media_documents([embedded], str(tmp_path / "manual.docx"))
    assert embedded.metadata["image_reference"] == "images/wheel.png"
    assert "asset_path" not in embedded.metadata
