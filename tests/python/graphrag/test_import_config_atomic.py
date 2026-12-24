"""Regression tests for atomic import_config.

背景：import_config 原本按 section 逐个调用 save_runtime_config，每存一段就写一次盘。
若中途某段校验失败（例如 audio.overlap_duration >= segment_duration），
前面已写入的段会保留 -> 出现「音频配置被拒、LLM 配置却已生效」的部分生效混合态。

本测试确保：任一段非法时，磁盘上一个字节都不改动。
"""

import json
import os
import tempfile
import unittest

from mx_rag.graphrag.config_manager import ConfigManager


class ImportRuntimeConfigAtomicTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = self._tmp.name
        self.cm = ConfigManager(work_dir=self.work_dir)
        # reset 会删除配置文件；先做一次合法保存以建立「已存在旧配置」的基线
        self.cm.save_runtime_config("audio", {
            "enabled": True,
            "service_url": "http://127.0.0.1:18995/v1/chat/completions",
            "model_name": "whisper",
            "segment_duration": 10,
            "overlap_duration": 2,
        })
        self.cfg_file = self.cm._config_file
        self.baseline = self._disk_bytes()

    def tearDown(self):
        self._tmp.cleanup()

    def _disk_bytes(self):
        with open(self.cfg_file, "rb") as f:
            return f.read()

    def _disk_json(self):
        return json.loads(self._disk_bytes().decode("utf-8"))

    def _bad_audio(self):
        return {
            "enabled": True,
            "service_url": "http://127.0.0.1:18995/v1/chat/completions",
            "model_name": "whisper",
            "segment_duration": 10,
            "overlap_duration": 30,  # >= segment_duration，非法
        }

    def _good_llm(self):
        return [{
            "base_url": "http://10.2.19.123:18999/v1/chat/completions",
            "model_name": "qwen3-atomic-probe",
            "max_tokens": 1024,
            "temperature": 0.1,
            "top_p": 0.9,
            "timeout": 180,
        }]

    # ---- 原子性核心断言 ----

    def test_one_bad_section_leaves_disk_untouched(self):
        """LLM 段合法 + audio 段非法 -> 磁盘零改动，合法段也不得写入。"""
        with self.assertRaises(ValueError) as ctx:
            self.cm.import_runtime_config({
                "llm": self._good_llm(),
                "audio": self._bad_audio(),
            })

        self.assertIn("audio", str(ctx.exception))
        self.assertIn("overlap_duration", str(ctx.exception))
        # 关键：磁盘字节与基线完全一致
        self.assertEqual(self._disk_bytes(), self.baseline)
        # 合法段也没有落地
        self.assertNotIn("qwen3-atomic-probe", self._disk_bytes().decode("utf-8"))

    def test_bad_section_does_not_mutate_cache(self):
        """校验失败后，内存 cache 也不能被污染。"""
        before = self.cm.load_runtime_config()
        with self.assertRaises(ValueError):
            self.cm.import_runtime_config({"audio": self._bad_audio()})
        after = self.cm.load_runtime_config()

        self.assertEqual(
            before["audio"]["overlap_duration"],
            after["audio"]["overlap_duration"],
        )
        self.assertLess(after["audio"]["overlap_duration"], after["audio"]["segment_duration"])

    def test_all_valid_sections_are_written_once(self):
        """全部合法 -> 一次性写入，各段都生效。"""
        updated = self.cm.import_runtime_config({
            "llm": self._good_llm(),
            "audio": {**self._bad_audio(), "overlap_duration": 2},
        })

        self.assertEqual(updated["llm"][0]["model_name"], "qwen3-atomic-probe")
        self.assertEqual(updated["audio"]["overlap_duration"], 2)
        on_disk = self._disk_json()
        self.assertEqual(on_disk["audio"]["overlap_duration"], 2)
        self.assertEqual(on_disk["llm"][0]["model_name"], "qwen3-atomic-probe")

    # ---- 顺序无关：不合法段排在前面/后面结果一致 ----

    def test_rejection_is_order_independent(self):
        """dict 顺序不应影响结果——两种顺序都必须整份拒绝。"""
        for payload in (
            {"audio": self._bad_audio(), "llm": self._good_llm()},
            {"llm": self._good_llm(), "audio": self._bad_audio()},
        ):
            with self.subTest(order=list(payload.keys())):
                with self.assertRaises(ValueError):
                    self.cm.import_runtime_config(payload)
                self.assertEqual(self._disk_bytes(), self.baseline)

    # ---- 预校验不落盘 ----

    def test_validate_does_not_write(self):
        """validate_runtime_config 只校验，绝不写盘。"""
        self.cm.validate_runtime_config({"llm": self._good_llm()})
        self.assertEqual(self._disk_bytes(), self.baseline)

        with self.assertRaises(ValueError):
            self.cm.validate_runtime_config({"audio": self._bad_audio()})
        self.assertEqual(self._disk_bytes(), self.baseline)


class ValidateChunkConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cm = ConfigManager(work_dir=self._tmp.name)
        self._chunk_file = self.cm._chunk_config_file

    def tearDown(self):
        self._tmp.cleanup()

    def test_validate_chunk_config_does_not_write(self):
        existed = os.path.exists(self._chunk_file)
        before = open(self._chunk_file, "rb").read() if existed else None

        self.cm.validate_chunk_config({"通用文档": {"chunk_size": 800}})

        if existed:
            self.assertEqual(open(self._chunk_file, "rb").read(), before)
        else:
            self.assertFalse(os.path.exists(self._chunk_file))

    def test_overlap_not_less_than_size_is_rejected(self):
        with self.assertRaises(ValueError):
            self.cm.validate_chunk_config(
                {"通用文档": {"chunk_size": 100, "chunk_overlap": 100}}
            )


if __name__ == "__main__":
    unittest.main()
