"""Media fallback markers must be unique per ref_id."""

import pytest
from langchain_core.documents import Document

from jianghuai_app.multimodal_rag import (
    _annotate_image_evidence,
    _coalesce_media_sources,
    _finalize_answer,
    _source_ref_id,
)


def _context(citation_id, ref_id, source_type):
    return {
        "citation_id": citation_id,
        "content": f"content-{citation_id}",
        "source": {
            "ref_id": ref_id,
            "source_type": source_type,
            "asset_url": "",
            "file_name": f"sample.{source_type}",
        },
    }


@pytest.mark.parametrize("source_type, marker", [
    ("audio", "[audio:{ref}]"),
    ("video", "[video:{ref}]"),
    ("image", "![](ref://{ref})"),
])
def test_missing_media_marker_is_deduplicated_by_ref_id(source_type, marker):
    ref = f"{source_type}_fixture_s0000"
    contexts = [_context(1, ref, source_type), _context(2, ref, source_type)]

    answer, _ = _finalize_answer("第一段 [1]。第二段 [2]。", contexts)

    expected = marker.format(ref=ref)
    assert answer.count(expected) == 1


def test_distinct_media_refs_are_both_kept():
    contexts = [
        _context(1, "audio_a_s0000", "audio"),
        _context(2, "audio_b_s0000", "audio"),
    ]

    answer, _ = _finalize_answer("第一段 [1]。第二段 [2]。", contexts)

    assert answer.count("[audio:audio_a_s0000]") == 1
    assert answer.count("[audio:audio_b_s0000]") == 1


def test_media_contexts_are_grouped_before_top_k():
    first = _context(1, "audio_fixture_s0000", "audio")
    first["content"] = "part-1"
    first["score"] = 0.9
    second = _context(2, "audio_fixture_s0000", "audio")
    second["content"] = "part-2"
    second["score"] = 0.8
    other = _context(3, "audio_other_s0001", "audio")
    other["content"] = "other-segment"
    other["score"] = 0.7

    merged = _coalesce_media_sources([first, second, other], top_k=2)

    assert len(merged) == 2
    assert merged[0]["content"] == "part-1\npart-2"
    assert merged[0]["score"] == 0.9
    assert merged[0]["citation_id"] == 1
    assert merged[1]["content"] == "other-segment"
    assert merged[1]["citation_id"] == 2


def test_media_parts_are_merged_in_part_index_order():
    def context(part_index, content, score):
        return {
            "citation_id": 0,
            "content": content,
            "score": score,
            "source": {
                "ref_id": "audio_fixture_s0000",
                "source_type": "audio",
                "metadata": {"part_index": part_index, "part_total": 3},
            },
        }

    merged = _coalesce_media_sources([
        context(2, "part-2", 0.9),
        context(0, "part-0", 0.8),
        context(1, "part-1", 0.7),
    ], top_k=5)

    assert len(merged) == 1
    assert merged[0]["content"] == "part-0\npart-1\npart-2"


def test_image_split_parts_keep_stable_ref_id():
    doc = Document(
        page_content="# 标题\n\n图片证据：images/page.jpg 图片描述：一只猫",
        metadata={"source": "paper.md"},
    )
    _annotate_image_evidence([doc])
    first_ref = doc.metadata["ref_id"]

    split_part_metadata = dict(doc.metadata)
    second_ref = _source_ref_id(
        split_part_metadata,
        "图片描述续段：另一只猫在窗边",
    )

    assert first_ref.startswith("mm_img_")
    assert second_ref == first_ref
