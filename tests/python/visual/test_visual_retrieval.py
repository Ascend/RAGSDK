"""阶段 7：查询媒体校验、纯视觉召回、去重及稳定排序。"""

import io

import pytest
from PIL import Image

from jianghuai_app import visual_retrieval
from jianghuai_app.image_ingestion import FINGERPRINT_VERSION, image_phash
from jianghuai_app.visual_embedding import VisualEmbeddingSettings


def _image_bytes(color=(100, 20, 30), image_format="PNG"):
    output = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(output, format=image_format)
    return output.getvalue()


def _row(record_id, *, asset_key, sha256="a" * 64, phash="0" * 16,
         source_type="image", source_file="photo.md", segment_index=-1,
         score=0.0):
    return {
        "id": record_id,
        "score": score,
        "document_id": 7,
        "source_file": source_file,
        "source_type": source_type,
        "asset_key": asset_key,
        "sha256": sha256,
        "phash": phash,
        "fingerprint_version": FINGERPRINT_VERSION,
        "model_id": "clip-v1",
        "segment_index": segment_index,
        "frame_index": 0,
        "start_time": float(max(segment_index, 0) * 10),
        "end_time": float(max(segment_index, 0) * 10 + 10),
    }


class _Index:
    def __init__(self, metadata, vector_rows):
        self.metadata = metadata
        self.vector_rows = vector_rows
        self.search_calls = []

    def iter_metadata(self):
        yield from self.metadata

    def search(self, vector, model_id, fingerprint_version, top_k):
        self.search_calls.append((vector, model_id, fingerprint_version, top_k))
        return list(self.vector_rows)


class _Embedding:
    def __init__(self, vectors=None):
        self.vectors = vectors
        self.received = []

    def embed_images(self, images):
        self.received.append(images)
        return self.vectors or [[0.1, 0.2] for _ in images]


def _settings():
    return VisualEmbeddingSettings("http://clip.example/encode", "clip-v1")


def test_image_retrieval_prioritizes_exact_near_and_visual(tmp_path):
    data = _image_bytes()
    source = tmp_path / "query.png"
    source.write_bytes(data)
    query_hash = visual_retrieval.hashlib.sha256(data).hexdigest()
    query_phash = image_phash(data)
    near_phash = f"{int(query_phash, 16) ^ 1:016x}"
    exact = _row(1, asset_key="1" * 64 + ".png", sha256=query_hash, phash=query_phash,
                 source_file="exact.md")
    near = _row(2, asset_key="2" * 64 + ".png", phash=near_phash, source_file="near.md")
    visual = _row(3, asset_key="3" * 64 + ".png", phash="f" * 16,
                  source_file="visual.md", score=0.9)
    index = _Index([exact, near, visual], [
        {**exact, "score": 1.0}, {**near, "score": 1.0}, visual,
    ])

    results = visual_retrieval.retrieve_visual(
        "demo", source, top_k=3, score_threshold=0.5,
        media_index=index, settings=_settings(), embedding_client=_Embedding(),
    )

    assert [(item["source_file"], item["match_type"]) for item in results] == [
        ("exact.md", "exact"), ("near.md", "near_duplicate"), ("visual.md", "visual")]
    assert results[0]["score"] == 1.0
    assert results[1]["score"] == pytest.approx(63 / 64)
    assert results[2]["score"] == 0.95  # Milvus cosine 0.9 映射到公开分数 0.95
    assert index.search_calls == [([0.1, 0.2], "clip-v1", FINGERPRINT_VERSION, 32)]


def test_threshold_applies_to_all_match_types_and_top_k(tmp_path):
    data = _image_bytes()
    source = tmp_path / "query.jpg"
    source.write_bytes(_image_bytes(image_format="JPEG"))
    actual = source.read_bytes()
    query_hash = visual_retrieval.hashlib.sha256(actual).hexdigest()
    query_phash = image_phash(actual)
    exact = _row(1, asset_key="1" * 64 + ".jpg", sha256=query_hash, phash=query_phash)
    near = _row(2, asset_key="2" * 64 + ".jpg",
                phash=f"{int(query_phash, 16) ^ 1:016x}")
    index = _Index([exact, near], [{**near, "score": 0.5}])
    results = visual_retrieval.retrieve_visual(
        "demo", source, top_k=1, score_threshold=0.99,
        media_index=index, settings=_settings(), embedding_client=_Embedding(),
    )
    assert [item["match_type"] for item in results] == ["exact"]


def test_same_image_and_video_segment_are_deduplicated(tmp_path):
    source = tmp_path / "query.png"
    source.write_bytes(_image_bytes())
    query_phash = image_phash(source.read_bytes())
    image_first = _row(1, asset_key="a" * 64 + ".png", phash=query_phash,
                       source_file="copy-a.md", score=0.2)
    image_second = _row(2, asset_key="a" * 64 + ".png", phash="f" * 16,
                        source_file="copy-b.md", score=0.99)
    video_first = _row(3, asset_key="b" * 64 + ".mp4", phash="f" * 16,
                       source_type="video", source_file="movie.mp4", segment_index=4, score=0.8)
    video_second = _row(4, asset_key="b" * 64 + ".mp4", phash="f" * 16,
                        source_type="video", source_file="movie.mp4", segment_index=4, score=0.9)
    index = _Index([image_first], [image_first, image_second, video_first, video_second])
    results = visual_retrieval.retrieve_visual(
        "demo", source, top_k=5, media_index=index,
        settings=_settings(), embedding_client=_Embedding(),
    )
    assert len(results) == 2
    assert results[0]["match_type"] == "near_duplicate"
    assert results[1]["source_type"] == "video"
    assert results[1]["id"] == 4
    assert results[1]["segment_index"] == 4


def test_query_video_frames_search_separately_then_aggregate_segment(tmp_path, monkeypatch):
    source = tmp_path / "query.mp4"
    source.write_bytes(b"video")
    frames = [
        visual_retrieval._QueryFrame(b"frame-a", "a" * 64, "0" * 16),
        visual_retrieval._QueryFrame(b"frame-b", "b" * 64, "f" * 16),
    ]
    monkeypatch.setattr(visual_retrieval, "_query_frames", lambda path: frames)
    first = _row(8, asset_key="c" * 64 + ".mp4", source_type="video",
                 source_file="movie.mp4", segment_index=2, score=0.6)
    second = _row(9, asset_key="c" * 64 + ".mp4", source_type="video",
                  source_file="movie.mp4", segment_index=2, score=0.9)

    class MultiFrameIndex(_Index):
        def search(self, vector, model_id, fingerprint_version, top_k):
            self.search_calls.append((vector, model_id, fingerprint_version, top_k))
            return [first] if vector == [1.0] else [second]

    index = MultiFrameIndex([], [])
    results = visual_retrieval.retrieve_visual(
        "demo", source, media_index=index, settings=_settings(),
        embedding_client=_Embedding([[1.0], [2.0]]),
    )
    assert len(index.search_calls) == 2
    assert len(results) == 1
    assert results[0]["id"] == 9
    assert results[0]["score"] == 0.95


def test_invalid_image_extension_content_and_size(tmp_path, monkeypatch):
    unsupported = tmp_path / "query.gif"
    unsupported.write_bytes(_image_bytes())
    with pytest.raises(visual_retrieval.VisualQueryInputError, match="只支持"):
        visual_retrieval._query_frames(unsupported)

    disguised = tmp_path / "query.png"
    disguised.write_bytes(b"not an image")
    with pytest.raises(visual_retrieval.VisualQueryInputError, match="无法解码"):
        visual_retrieval._query_frames(disguised)

    valid = _image_bytes()
    disguised.write_bytes(valid)
    monkeypatch.setattr(visual_retrieval, "MAX_QUERY_IMAGE_BYTES", len(valid) - 1)
    with pytest.raises(visual_retrieval.VisualQueryTooLargeError, match="50 MiB"):
        visual_retrieval._query_frames(disguised)


class _Capture:
    def __init__(self, duration, opened=True):
        self.duration = duration
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return 10.0 if prop == visual_retrieval.cv2.CAP_PROP_FPS else self.duration * 10.0

    def release(self):
        self.released = True


def test_video_30_seconds_allowed_and_samples_eight_frames(tmp_path, monkeypatch):
    source = tmp_path / "query.mp4"
    source.write_bytes(b"video")
    capture = _Capture(30.0)
    timestamps = []
    monkeypatch.setattr(visual_retrieval.cv2, "VideoCapture", lambda path: capture)

    def frame(capture_arg, timestamp):
        timestamps.append(timestamp)
        return _image_bytes((round(timestamp), 0, 0), "JPEG")

    monkeypatch.setattr(visual_retrieval, "_frame_jpeg", frame)
    frames = visual_retrieval._query_frames(source)
    assert len(frames) == 8
    assert timestamps == pytest.approx([30 * position / 9 for position in range(1, 9)])
    assert timestamps[2] == 10.0 and timestamps[5] == 20.0
    assert capture.released


def test_video_over_30_seconds_and_100_mib_rejected(tmp_path, monkeypatch):
    source = tmp_path / "query.mp4"
    source.write_bytes(b"video")
    capture = _Capture(30.001)
    monkeypatch.setattr(visual_retrieval.cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(visual_retrieval.VisualQueryTooLargeError, match="30 秒"):
        visual_retrieval._query_frames(source)
    assert capture.released

    monkeypatch.setattr(visual_retrieval, "MAX_QUERY_VIDEO_BYTES", 4)
    with pytest.raises(visual_retrieval.VisualQueryTooLargeError, match="100 MiB"):
        visual_retrieval._query_frames(source)


def test_video_decode_and_no_frame_failures_release_capture(tmp_path, monkeypatch):
    source = tmp_path / "query.webm"
    source.write_bytes(b"video")
    unopened = _Capture(1, opened=False)
    monkeypatch.setattr(visual_retrieval.cv2, "VideoCapture", lambda path: unopened)
    with pytest.raises(visual_retrieval.VisualQueryInputError, match="无法解码"):
        visual_retrieval._query_frames(source)
    assert unopened.released

    opened = _Capture(1)
    monkeypatch.setattr(visual_retrieval.cv2, "VideoCapture", lambda path: opened)
    monkeypatch.setattr(visual_retrieval, "_frame_jpeg", lambda *args: None)
    with pytest.raises(visual_retrieval.VisualQueryInputError, match="有效画面"):
        visual_retrieval._query_frames(source)
    assert opened.released


@pytest.mark.parametrize("top_k,threshold", [(0, 0.5), (21, 0.5), (5, -0.1), (5, 1.1)])
def test_invalid_retrieval_parameters_fail_before_services(tmp_path, top_k, threshold):
    source = tmp_path / "query.png"
    source.write_bytes(_image_bytes())
    with pytest.raises(visual_retrieval.VisualQueryInputError):
        visual_retrieval.retrieve_visual(
            "demo", source, top_k=top_k, score_threshold=threshold,
            media_index=_Index([], []), settings=_settings(), embedding_client=_Embedding(),
        )
