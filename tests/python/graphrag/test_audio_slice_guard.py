"""Regression tests for audio slice step and overlap guards."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mx_rag.document.loader.audio_loader import AudioLoader
from mx_rag.graphrag.config_manager import ConfigManager


class AudioSliceGuardTests(unittest.TestCase):
    def _loader(self, segment_duration, overlap_duration, max_audio_chunks=None):
        return AudioLoader(
            "dummy.wav",
            vlm=None,
            segment_duration=segment_duration,
            overlap_duration=overlap_duration,
            max_audio_chunks=max_audio_chunks,
        )

    def _slice(self, loader, audio):
        with patch.object(
                AudioLoader, "convert_audio_to_np",
                new=lambda *args: (audio, 16000),
        ):
            return loader.slice_audio_file()

    def test_overlap_equal_segment_is_rejected(self):
        with self.assertRaises(ValueError):
            self._slice(self._loader(10.0, 10.0), np.zeros(16000, dtype=np.float32))

    def test_overlap_greater_than_segment_is_rejected(self):
        with self.assertRaises(ValueError):
            self._slice(self._loader(1.0, 300.0), np.zeros(16000, dtype=np.float32))

    def test_tiny_negative_overlap_is_rejected_before_decoding(self):
        loader = self._loader(10.0, -0.00001)
        with patch.object(
                AudioLoader, "convert_audio_to_np",
                side_effect=AssertionError("invalid config must be rejected before decoding"),
        ):
            with self.assertRaises(ValueError):
                loader.slice_audio_file()

    def test_invalid_segment_duration_is_rejected_before_decoding(self):
        loader = self._loader(0.0, 0.0)
        with patch.object(
                AudioLoader, "convert_audio_to_np",
                side_effect=AssertionError("invalid config must be rejected before decoding"),
        ):
            with self.assertRaises(ValueError):
                loader.slice_audio_file()

    def test_integer_truncation_can_make_step_zero(self):
        with self.assertRaises(ValueError):
            self._slice(self._loader(10.00001, 10.0), np.zeros(16000, dtype=np.float32))

    def test_tiny_step_is_capped(self):
        audio = np.zeros(16000, dtype=np.float32)
        loader = self._loader(10.0, 9.99999, max_audio_chunks=1000)
        with self.assertRaises(ValueError) as raised:
            self._slice(loader, audio)
        message = str(raised.exception)
        self.assertIn("1000", message)
        self.assertIn("音频时长", message)

    def test_estimated_chunks_rejected_before_decoding(self):
        loader = self._loader(1.0, 0.0, max_audio_chunks=10000)
        with patch.object(
                AudioLoader, "_probe_audio_duration_seconds", return_value=10800.0
        ), patch.object(
                AudioLoader, "convert_audio_to_np",
                side_effect=AssertionError("must fail before decoding"),
        ):
            with self.assertRaises(ValueError) as raised:
                loader.slice_audio_file()
        message = str(raised.exception)
        self.assertIn("10800.00", message)
        self.assertIn("10000", message)
        self.assertIn("步长", message)

    def test_precheck_allows_configured_limit(self):
        loader = self._loader(1.0, 0.0, max_audio_chunks=20000)
        with patch.object(
                AudioLoader, "_probe_audio_duration_seconds", return_value=10800.0
        ), patch.object(
                AudioLoader, "convert_audio_to_np",
                new=lambda *args: (np.zeros(16000, dtype=np.float32), 16000),
        ):
            chunks = loader.slice_audio_file()
        self.assertEqual(len(chunks), 1)

    def test_env_configures_chunk_limit(self):
        loader = self._loader(1.0, 0.0)
        with patch.dict(os.environ, {"MX_RAG_MAX_AUDIO_CHUNKS": "5000"}), patch.object(
                AudioLoader, "_probe_audio_duration_seconds", return_value=10800.0
        ), patch.object(
                AudioLoader, "convert_audio_to_np",
                side_effect=AssertionError("must fail before decoding"),
        ):
            with self.assertRaises(ValueError) as raised:
                loader.slice_audio_file()
        self.assertIn("5000", str(raised.exception))

    def test_invalid_max_audio_chunks_is_rejected(self):
        loader = self._loader(10.0, 2.0, max_audio_chunks=0)
        with self.assertRaises(ValueError):
            loader.slice_audio_file()

    def test_default_config_slices_normally(self):
        chunks = self._slice(
            self._loader(10.0, 2.0),
            np.zeros(32000, dtype=np.float32),
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(chunks[0][0]), 32000)
        self.assertEqual(chunks[0][1], 16000)

    def test_config_rejects_overlap_not_less_than_segment(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = ConfigManager(work_dir=directory)
            with self.assertRaises(ValueError):
                manager.save_runtime_config("audio", {
                    "enabled": True,
                    "service_url": "http://127.0.0.1:8000/v1/chat/completions",
                    "model_name": "asr",
                    "segment_duration": 1.0,
                    "overlap_duration": 300.0,
                })

    def test_config_validates_and_persists_max_audio_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = ConfigManager(work_dir=directory)
            base_config = {
                "enabled": True,
                "service_url": "http://127.0.0.1:8000/v1/chat/completions",
                "model_name": "asr",
            }
            with self.assertRaises(ValueError):
                manager.save_runtime_config("audio", {**base_config, "max_audio_chunks": 0})
            manager.save_runtime_config("audio", {**base_config, "max_audio_chunks": 20000})
            self.assertEqual(manager.get_audio_config()["max_audio_chunks"], 20000)


if __name__ == "__main__":
    unittest.main()
