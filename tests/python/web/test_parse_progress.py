#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the RAGSDK project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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
from unittest.mock import patch

from jianghuai_app import ingest
from jianghuai_app.parse_progress import (
    PARSE_HIGH_AUTO,
    PARSE_HIGH_SESSION,
    ParseProgressTracker,
)


def make_record(total_files=1, percent=0.02, status='processing'):
    return {
        'status': status,
        'stage': '保存文件',
        'percent': percent,
        'current_file': '',
        'message': '',
        'total_files': total_files,
        'completed_files': 0,
        'failed_files': 0,
        'updated_at': 0,
    }


class ParseProgressTrackerTests(unittest.TestCase):
    def setUp(self):
        self.records = {'p1': make_record()}
        self.enter = patch.dict(ingest._TASK_PROGRESS, self.records, clear=True)
        self.enter.start()
        self.tracker = ParseProgressTracker('p1')
        self.record = self.records['p1']

    def tearDown(self):
        self.enter.stop()

    def test_single_file_progress_is_monotonic_and_bounded(self):
        events = [
            {'type': 'mineru_submitted', 'input_file': '/tmp/样例.pdf'},
            {'type': 'mineru_status', 'input_file': '/tmp/样例.pdf', 'elapsed': 12},
            {'type': 'caption_start', 'file_path': '/tmp/样例.pdf', 'completed': 0, 'total': 4},
            {'type': 'caption_progress', 'file_path': '/tmp/样例.pdf',
             'completed': 2, 'total': 4, 'loops': 1},
            {'type': 'caption_done', 'file_path': '/tmp/样例.pdf'},
        ]
        percents = [self.record['percent']]
        for event in events:
            self.tracker.on_event(event)
            percents.append(self.record['percent'])
        self.assertEqual(percents, sorted(percents))
        self.assertGreaterEqual(min(percents), 0.02)
        self.assertLessEqual(max(percents), PARSE_HIGH_SESSION)
        self.assertAlmostEqual(percents[1], 0.068)
        self.assertAlmostEqual(percents[-1], 0.884)

        self.tracker.file_done('/tmp/样例.pdf')
        self.assertAlmostEqual(self.record['percent'], PARSE_HIGH_SESSION)
        self.assertEqual(self.record['stage'], '整理图片描述')
        self.assertEqual(self.record['message'], '图片描述完成：样例.pdf')

    def test_caption_message_matches_configured_loops(self):
        self.tracker.on_event({
            'type': 'caption_progress', 'file_path': '/tmp/样例.pdf',
            'completed': 6, 'total': 12, 'loops': 2,
            'round_index': 2, 'round_completed': 3, 'round_total': 6,
        })
        self.assertEqual(self.record['message'], '生成图片描述：样例.pdf（第 2/2 轮，3/6）')
        self.assertEqual(self.record['stage'], '生成图片描述')

    def test_current_file_does_not_expose_server_path(self):
        self.tracker.on_event({
            'type': 'mineru_submitted', 'input_file': '/srv/private/docs/样例.pdf',
        })
        self.assertEqual(self.record['current_file'], '样例.pdf')

    def test_caption_done_distinguishes_skip_and_failure(self):
        for status, action in (('skipped', '跳过'), ('failed', '失败')):
            with self.subTest(status=status):
                self.tracker.on_event({
                    'type': 'caption_done', 'file_path': '/tmp/样例.pdf', 'status': status,
                })
                self.assertEqual(self.record['message'], f'图片描述{action}：样例.pdf')

    def test_auto_mode_reserves_ingest_range(self):
        auto = ParseProgressTracker('p1', parse_high=PARSE_HIGH_AUTO)
        auto.on_event({'type': 'mineru_submitted', 'input_file': '/tmp/a.pdf'})
        auto.file_done('/tmp/a.pdf')
        self.assertAlmostEqual(self.record['percent'], PARSE_HIGH_AUTO)
        self.assertLessEqual(self.record['percent'], 0.05)

    def test_out_of_order_files_and_duplicate_settlement(self):
        self.record.update(make_record(total_files=2))
        r = self.record
        self.tracker.on_event({'type': 'mineru_submitted', 'input_file': '/tmp/b.pdf'})
        self.tracker.file_done('/tmp/b.pdf')
        first = r['percent']
        self.tracker.file_done('/tmp/b.pdf')
        self.assertEqual(r['percent'], first)
        self.tracker.on_event({'type': 'mineru_submitted', 'input_file': '/tmp/a.pdf'})
        self.assertGreaterEqual(r['percent'], first)
        self.tracker.file_done('/tmp/a.pdf')
        self.assertAlmostEqual(r['percent'], 0.98)

    def test_zero_total_keeps_percent(self):
        self.record.update(make_record(total_files=0))
        self.tracker.on_event({'type': 'mineru_submitted', 'input_file': '/tmp/a.pdf'})
        self.assertAlmostEqual(self.record['percent'], 0.02)

    def test_low_event_does_not_regress_external_progress(self):
        self.record['percent'] = 0.9
        self.tracker.on_event({'type': 'mineru_submitted', 'input_file': '/tmp/a.pdf'})
        self.assertAlmostEqual(self.record['percent'], 0.9)

    def test_total_increase_does_not_regress(self):
        self.tracker.file_done('/tmp/a.pdf')
        self.assertAlmostEqual(self.record['percent'], 0.98)
        self.record['total_files'] = 3
        self.tracker.on_event({'type': 'mineru_submitted', 'input_file': '/tmp/b.pdf'})
        self.assertAlmostEqual(self.record['percent'], 0.98)

    def test_terminal_record_ignores_late_events(self):
        self.record.update(make_record(status='complete'))
        self.tracker.on_event({'type': 'caption_progress', 'file_path': '/tmp/a.pdf',
                               'completed': 1, 'total': 2})
        self.tracker.file_done('/tmp/a.pdf')
        self.assertEqual(self.record['stage'], '保存文件')
        self.assertAlmostEqual(self.record['percent'], 0.02)

    def test_broken_event_is_swallowed(self):
        self.tracker.on_event({'type': 'caption_progress', 'file_path': '/tmp/a.pdf',
                               'completed': 1, 'total': 'not-a-number'})
        self.assertAlmostEqual(self.records['p1']['percent'], 0.02)


if __name__ == '__main__':
    unittest.main()
