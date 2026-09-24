"""阶段 5：视频片段、抽帧、批量编码及版本替换。"""

import io
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from jianghuai_app import video_ingestion
from jianghuai_app.media_generation import MediaGenerationStore
from jianghuai_app.media_index import MediaIndex
from jianghuai_app.media_store import MediaAssetStore
from test_media_index import FakeMilvus


def _jpeg(color):
    output = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(output, format="JPEG")
    return output.getvalue()


def _setup(monkeypatch, tmp_path, duration=65):
    backend = FakeMilvus()
    generations = MediaGenerationStore(tmp_path / "meta.db")
    monkeypatch.setattr(video_ingestion, "MediaAssetStore",
                        lambda name: MediaAssetStore(name, tmp_path))
    monkeypatch.setattr(video_ingestion, "MediaIndex",
                        lambda name: MediaIndex(name, client=backend, generations=generations))
    monkeypatch.setattr(video_ingestion._config_manager, "get_multimodal_config",
                        lambda: {"visual_embedding_url": "http://clip.example/encode",
                                 "visual_embedding_model_id": "clip-v1"})

    class Capture:
        def isOpened(self):
            return True

        def get(self, prop):
            return 1 if prop == video_ingestion.cv2.CAP_PROP_FPS else duration

        def release(self):
            pass

    monkeypatch.setattr(video_ingestion.cv2, "VideoCapture", lambda path: Capture())
    timestamps = []

    def frame_jpeg(capture, timestamp):
        timestamps.append(timestamp)
        return _jpeg((round(timestamp) % 256, 0, 0))

    monkeypatch.setattr(video_ingestion, "_frame_jpeg", frame_jpeg)

    class Embedding:
        batch_sizes = []

        def __init__(self, settings):
            pass

        def embed_images(self, images):
            self.batch_sizes.append(len(images))
            return [[0.1, 0.2] for _ in images]

    monkeypatch.setattr(video_ingestion, "VisualEmbeddingClient", Embedding)
    db = SimpleNamespace(get_all_documents=lambda: [
        SimpleNamespace(document_id=9, document_name="movie.mp4")])
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"fake video bytes")
    return backend, generations, db, source, timestamps, Embedding


def test_video_uses_existing_segment_times_and_two_frames(monkeypatch, tmp_path):
    backend, generations, db, source, timestamps, _ = _setup(monkeypatch, tmp_path)
    docs = [SimpleNamespace(metadata={"segment_index": 4, "start_time": 10, "end_time": 20}),
            SimpleNamespace(metadata={"segment_index": 5, "start_time": 20, "end_time": 35})]
    assert video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db, docs) == 4
    rows = list(MediaIndex("demo", client=backend, generations=generations).iter_metadata())
    assert {(r["segment_index"], r["frame_index"], r["start_time"], r["end_time"])
            for r in rows} == {(4, 0, 10, 20), (4, 1, 10, 20),
                              (5, 0, 20, 35), (5, 1, 20, 35)}
    assert all(r["source_type"] == "video" and r["document_id"] == 9 for r in rows)
    assert timestamps == pytest.approx([13.3333, 16.6667, 25, 30], abs=0.0001)
    assert MediaAssetStore("demo", tmp_path).resolve(rows[0]["asset_key"]).read_bytes() == source.read_bytes()


def test_video_fallback_segments_and_batch_bound(monkeypatch, tmp_path):
    backend, generations, db, source, _, embedding = _setup(monkeypatch, tmp_path, duration=301)
    docs = [SimpleNamespace(metadata={})]
    assert video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db, docs) == 22
    rows = list(MediaIndex("demo", client=backend, generations=generations).iter_metadata())
    assert embedding.batch_sizes == [16, 6]
    assert {(r["start_time"], r["end_time"]) for r in rows} == {
        (start, min(start + 30, 301)) for start in range(0, 301, 30)}


def test_failed_reprocess_preserves_active_generation(monkeypatch, tmp_path):
    backend, generations, db, source, _, _ = _setup(monkeypatch, tmp_path)
    docs = [SimpleNamespace(metadata={"segment_index": 0, "start_time": 0, "end_time": 30})]
    video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db, docs)
    before = list(MediaIndex("demo", client=backend, generations=generations).iter_metadata())
    monkeypatch.setattr(video_ingestion, "_frame_jpeg", lambda *args: None)
    with pytest.raises(ValueError, match="未抽取到有效关键帧"):
        video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db, docs)
    assert list(MediaIndex("demo", client=backend, generations=generations).iter_metadata()) == before


def test_successful_reprocess_replaces_visible_frames(monkeypatch, tmp_path):
    backend, generations, db, source, _, _ = _setup(monkeypatch, tmp_path)
    docs = [SimpleNamespace(metadata={"segment_index": 0, "start_time": 0, "end_time": 30})]
    video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db, docs)
    monkeypatch.setattr(video_ingestion, "_frame_jpeg", lambda *args: _jpeg((0, 255, 0)))
    video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db, docs)
    rows = list(MediaIndex("demo", client=backend, generations=generations).iter_metadata())
    assert len(rows) == 2
    assert {row["generation"] for row in rows} == {2}
    assert len(list(MediaIndex("demo", client=backend, generations=generations)
                    .iter_file("movie.mp4", include_inactive=True))) == 2


def test_frame_limit_fails_explicitly(monkeypatch, tmp_path):
    backend, _, db, source, _, _ = _setup(monkeypatch, tmp_path, duration=20000)
    with pytest.raises(ValueError, match="最多处理"):
        video_ingestion.index_uploaded_video("demo", "movie.mp4", str(source), db,
                                             [SimpleNamespace(metadata={})])
    assert not backend.rows


def test_real_opencv_video_frame_decodes(tmp_path):
    source = tmp_path / "frames.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("本地 OpenCV 不支持 MJPG 视频编码")
    try:
        for index in range(20):
            writer.write(np.full((48, 64, 3), (index * 10, 0, 0), dtype=np.uint8))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(source))
    try:
        data = video_ingestion._frame_jpeg(capture, 0.5)
        assert data is not None
        with Image.open(io.BytesIO(data)) as image:
            assert image.size == (64, 48)
    finally:
        capture.release()
