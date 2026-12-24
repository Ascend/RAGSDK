"""Regression tests for splitting oversized documents before ingestion."""

import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from jianghuai_app import ingestion_service
from jianghuai_app.documents import (
    _annotate_media_documents,
    _looks_like_base64_payload,
    _prepare_texts_and_metadata,
)
from jianghuai_app.ingestion_service import _split_long_documents
from mx_rag.graphrag.config_manager import DEFAULT_EMBEDDING_CONFIG, _VALIDATORS

TEST_SPLIT_LIMIT = 450


class LongDocumentSplitTests(unittest.TestCase):
    def test_long_single_line_is_hard_split_and_reconstructable(self):
        original = "|" + ("x" * 1256) + "|"
        doc = Document(page_content=original, metadata={"source": "long.pdf"})

        docs, split_count = _split_long_documents([doc], TEST_SPLIT_LIMIT)

        self.assertEqual(split_count, 1)
        self.assertGreater(len(docs), 1)
        self.assertTrue(all(len(item.page_content) <= TEST_SPLIT_LIMIT for item in docs))
        self.assertEqual("".join(item.page_content for item in docs), original)
        self.assertEqual([item.metadata["part_index"] for item in docs], list(range(len(docs))))
        self.assertTrue(all(item.metadata["part_total"] == len(docs) for item in docs))
        self.assertTrue(all(item.metadata["source"] == "long.pdf" for item in docs))

    def test_multiline_text_splits_on_line_boundaries_when_possible(self):
        line = "a" * 300
        original = line + "\n" + line + "\n" + line
        doc = Document(page_content=original, metadata={"source": "table.md"})

        docs, split_count = _split_long_documents([doc], TEST_SPLIT_LIMIT)

        self.assertEqual(split_count, 1)
        self.assertEqual("\n".join(item.page_content for item in docs), original)
        self.assertTrue(all(len(item.page_content) <= TEST_SPLIT_LIMIT for item in docs))

    def test_short_document_is_unchanged(self):
        doc = Document(page_content="short content", metadata={"source": "short.txt"})

        docs, split_count = _split_long_documents([doc], TEST_SPLIT_LIMIT)

        self.assertEqual(split_count, 0)
        self.assertEqual(len(docs), 1)
        self.assertIs(docs[0], doc)

    def test_zero_limit_disables_secondary_split(self):
        doc = Document(page_content="x" * 1000, metadata={"source": "long.txt"})

        docs, split_count = _split_long_documents([doc], 0)

        self.assertEqual(split_count, 0)
        self.assertEqual(docs, [doc])
        self.assertIs(docs[0], doc)

    def test_embedding_max_input_chars_defaults_to_disabled_and_is_validated(self):
        self.assertEqual(DEFAULT_EMBEDDING_CONFIG["max_input_chars"], 0)
        self.assertTrue(_VALIDATORS["max_input_chars"](0))
        self.assertTrue(_VALIDATORS["max_input_chars"](16000))
        self.assertFalse(_VALIDATORS["max_input_chars"](-1))
        self.assertFalse(_VALIDATORS["max_input_chars"](True))

    def test_configured_embedding_limit_is_used(self):
        doc = Document(page_content="x" * 1000, metadata={"source": "long.txt"})
        with patch.object(
            ingestion_service._config_manager,
            "get_embedding_config",
            return_value={"max_input_chars": 120},
        ):
            docs, split_count = _split_long_documents([doc])

        self.assertEqual(split_count, 1)
        self.assertGreater(len(docs), 1)
        self.assertTrue(all(len(item.page_content) <= 120 for item in docs))

    def test_zero_configured_limit_disables_split(self):
        doc = Document(page_content="x" * 1000, metadata={"source": "long.txt"})
        with patch.object(
            ingestion_service._config_manager,
            "get_embedding_config",
            return_value={"max_input_chars": 0},
        ):
            docs, split_count = _split_long_documents([doc])

        self.assertEqual(split_count, 0)
        self.assertIs(docs[0], doc)

    def test_unconfigured_embedding_defaults_to_disabled_split(self):
        doc = Document(page_content="x" * 1000, metadata={"source": "long.txt"})
        with patch.object(
            ingestion_service._config_manager,
            "get_embedding_config",
            return_value={},
        ):
            docs, split_count = _split_long_documents([doc])

        self.assertEqual(split_count, 0)
        self.assertIs(docs[0], doc)

    def test_heading_context_is_repeated_on_continuation_parts(self):
        doc = Document(
            page_content="## 章节\n\n" + "a" * 1200,
            metadata={"source": "section.md"},
        )

        docs, split_count = _split_long_documents([doc], 300)

        self.assertEqual(split_count, 1)
        self.assertGreater(len(docs), 1)
        self.assertTrue(all(len(item.page_content) <= 300 for item in docs))
        self.assertTrue(all(item.page_content.startswith("## 章节") for item in docs))

    def test_image_evidence_context_is_repeated_on_continuation_parts(self):
        doc = Document(
            page_content="# 标题\n\n图片证据：images/page.jpg 图片描述：" + "长" * 1200,
            metadata={
                "source": "paper.md",
                "type": "image",
                "source_type": "image",
                "image_reference": "images/page.jpg",
                "ref_id": "mm_img_demo",
            },
        )

        docs, split_count = _split_long_documents([doc], 300)

        self.assertEqual(split_count, 1)
        self.assertGreater(len(docs), 1)
        self.assertTrue(all(len(item.page_content) <= 300 for item in docs))
        self.assertTrue(all("图片证据" in item.page_content for item in docs))

    def test_split_metadata_tracks_parent_and_part_order(self):
        docs = [
            Document(page_content="a" * 600, metadata={"source": "a.txt"}),
            Document(page_content="short", metadata={"source": "middle.txt"}),
            Document(page_content="b" * 600, metadata={"source": "b.txt"}),
        ]

        split_docs, split_count = _split_long_documents(docs, 300)

        self.assertEqual(split_count, 2)
        split_parts = [item for item in split_docs if "original_chunk_index" in item.metadata]
        self.assertEqual({item.metadata["original_chunk_index"] for item in split_parts}, {0, 2})
        first_parts = [item for item in split_parts if item.metadata["original_chunk_index"] == 0]
        self.assertEqual([item.metadata["part_index"] for item in first_parts],
                         list(range(len(first_parts))))
        self.assertTrue(all(item.metadata["part_total"] == len(first_parts) for item in first_parts))

    def test_atomic_base64_image_is_not_split(self):
        base64_payload = "A" * 2000
        doc = Document(
            page_content=base64_payload,
            metadata={
                "source": "photo.jpg",
                "type": "image",
                "source_type": "image",
                "content_kind": "image_base64",
                "split_policy": "atomic",
            },
        )

        docs, split_count = _split_long_documents([doc], 450)

        self.assertEqual(split_count, 0)
        self.assertEqual(docs, [doc])
        self.assertTrue(_looks_like_base64_payload(base64_payload))
        self.assertFalse(_looks_like_base64_payload("这是一段正常的中文描述，不是 base64。"))

    def test_image_document_fallback_is_marked_atomic(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "photo.jpg"
            image_path.write_bytes(b"fake-image-bytes")
            doc = Document(
                page_content=base64.b64encode(b"x" * 1000).decode("ascii"),
                metadata={"source": image_path.name, "type": "image"},
            )

            _annotate_media_documents([doc], str(image_path))

        self.assertEqual(doc.metadata["content_kind"], "image_base64")
        self.assertEqual(doc.metadata["split_policy"], "atomic")
        self.assertTrue(doc.metadata["ref_id"].startswith("image_"))

    def test_prepare_texts_uses_split_docs_consistently(self):
        original = "b" * 1000
        doc = Document(page_content=original, metadata={"source": "long.md"})
        docs, _ = _split_long_documents([doc], TEST_SPLIT_LIMIT)

        texts, metadata = _prepare_texts_and_metadata(docs)

        self.assertEqual(texts, [item.page_content for item in docs])
        self.assertEqual(len(texts), len(metadata))
        self.assertEqual([item["part_index"] for item in metadata], list(range(len(docs))))


if __name__ == "__main__":
    unittest.main()
