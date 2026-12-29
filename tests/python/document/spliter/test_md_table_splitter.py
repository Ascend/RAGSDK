#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

RAGSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import unittest

from mx_rag.document.splitter import MarkdownTableSplitter


class MarkdownTableSplitterOverlapTest(unittest.TestCase):
    HEADER = "| c |\n| --- |"

    def _table(self, row_count):
        # 每行固定 10 个字符，便于精确统计相邻分片的字符重叠量
        rows = [f"|{index:08d}|" for index in range(row_count)]
        return "\n".join([self.HEADER] + rows), rows

    @staticmethod
    def _data_rows(chunk):
        return chunk.splitlines()[2:]

    def _max_adjacent_overlap_chars(self, chunks):
        max_overlap = 0
        for previous, current in zip(chunks, chunks[1:]):
            prev_rows = self._data_rows(previous)
            cur_rows = self._data_rows(current)
            for size in range(1, min(len(prev_rows), len(cur_rows)) + 1):
                if prev_rows[-size:] == cur_rows[:size]:
                    max_overlap = max(
                        max_overlap, sum(len(row) for row in prev_rows[-size:])
                    )
        return max_overlap

    def test_chunk_overlap_is_a_character_budget(self):
        text, _ = self._table(30)
        splitter = MarkdownTableSplitter(chunk_size=100, chunk_overlap=2)
        chunks = splitter.split_text(text)
        self.assertGreater(len(chunks), 1)
        # chunk_overlap 是字符数，相邻分片重复的字符不应超过该预算
        self.assertLessEqual(
            self._max_adjacent_overlap_chars(chunks), splitter.chunk_overlap
        )

    def test_zero_overlap_does_not_duplicate_rows(self):
        text, rows = self._table(30)
        splitter = MarkdownTableSplitter(chunk_size=100, chunk_overlap=0)
        chunks = splitter.split_text(text)
        seen = []
        for chunk in chunks:
            seen.extend(self._data_rows(chunk))
        self.assertEqual(sorted(seen), sorted(rows))
        self.assertEqual(len(seen), len(set(seen)))

    def test_overlap_larger_than_row_does_not_duplicate_tail_rows(self):
        text, rows = self._table(30)
        splitter = MarkdownTableSplitter(chunk_size=100, chunk_overlap=20)
        chunks = splitter.split_text(text)
        # 数据已全部消费时不应再回退生成纯重复的尾部分片
        tail_rows = self._data_rows(chunks[-1])
        self.assertTrue(tail_rows)
        self.assertNotEqual(set(tail_rows), set(self._data_rows(chunks[-2])))
        # 所有数据行仍完整出现，且不存在整片重复
        seen = []
        for chunk in chunks:
            seen.extend(self._data_rows(chunk))
        self.assertEqual(sorted(set(seen)), sorted(rows))
        self.assertEqual(len(chunks), len({tuple(self._data_rows(c)) for c in chunks}))


if __name__ == "__main__":
    unittest.main()
