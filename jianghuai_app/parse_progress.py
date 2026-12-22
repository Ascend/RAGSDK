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

import os
import threading
import time

from loguru import logger

from jianghuai_app import ingest

_PARSE_LOW = 0.02
PARSE_HIGH_SESSION = 0.98
PARSE_HIGH_AUTO = 0.05
_MINERU_START = 0.05
_MINERU_DONE = 0.50
_CAPTION_START = 0.55
_CAPTION_END = 0.90


class ParseProgressTracker:
    """把第一阶段的真实解析事件聚合为单调的任务百分比。"""

    def __init__(self, progress_id: str, parse_high: float = PARSE_HIGH_SESSION):
        self._progress_id = progress_id
        high = float(parse_high)
        self._high = min(max(high, _PARSE_LOW), PARSE_HIGH_SESSION)
        self._lock = threading.Lock()
        self._active = {}
        self._finished = set()

    def on_event(self, event: dict) -> None:
        """接收 MinerU / 图片描述事件；任何异常都不影响解析主流程。"""
        try:
            self._handle_event(event or {})
        except Exception as exc:
            logger.warning("更新解析进度失败，不影响解析：{}", exc)

    def file_done(self, file_key: str) -> None:
        """标记单个文件解析结束（成功、失败或跳过），重复调用幂等。"""
        try:
            if file_key:
                self._mark_file_done(str(file_key))
        except Exception as exc:
            logger.warning("更新解析文件进度失败，不影响解析：{}", exc)

    def _handle_event(self, event: dict) -> None:
        event_type = str(event.get("type") or "")
        file_path = str(event.get("file_path") or event.get("input_file") or "")
        if not file_path:
            return
        filename = str(event.get("filename") or os.path.basename(file_path))
        if event_type == "mineru_submitted":
            self._update(file_path, _MINERU_START, "MinerU 解析",
                         f"MinerU 解析：{filename}（已提交，等待处理）")
        elif event_type == "mineru_status":
            elapsed = float(event.get("elapsed") or 0.0)
            self._update(file_path, _MINERU_START, "MinerU 解析",
                         f"MinerU 解析：{filename}（已等待 {elapsed:.0f} 秒）")
        elif event_type == "mineru_failed":
            error = str(event.get("error") or "未知错误")
            self._update(file_path, _MINERU_DONE, "MinerU 解析",
                         f"MinerU 解析失败：{filename}（{error}）")
        elif event_type == "mineru_completed":
            self._update(file_path, _MINERU_DONE, "MinerU 解析",
                         f"MinerU 解析完成：{filename}")
        elif event_type in ("caption_start", "caption_progress"):
            total = max(int(event.get("total") or 0), 0)
            completed = max(int(event.get("completed") or 0), 0)
            if total > 0:
                completed = min(completed, total)
                fraction = _CAPTION_START + (_CAPTION_END - _CAPTION_START) * completed / total
            else:
                fraction = _CAPTION_START
            self._update(file_path, fraction, "生成图片描述",
                         self._caption_message(filename, event, completed, total))
        elif event_type == "caption_done":
            status = str(event.get("status") or "success")
            messages = {
                "success": f"图片描述完成：{filename}",
                "skipped": f"图片描述跳过：{filename}",
                "failed": f"图片描述失败：{filename}",
            }
            self._update(file_path, _CAPTION_END, "整理图片描述",
                         messages.get(status, f"图片描述结束：{filename}"))

    @staticmethod
    def _caption_message(filename: str, event: dict, completed: int, total: int) -> str:
        loops = int(event.get("loops") or 1)
        if loops > 1:
            round_index = int(event.get("round_index") or 1)
            round_completed = int(event.get("round_completed") or 0)
            round_total = int(event.get("round_total") or 0)
            return (f"生成图片描述：{filename}（第 {round_index}/{loops} 轮，"
                    f"{round_completed}/{round_total}）")
        return f"生成图片描述：{filename}（{completed}/{total}）"

    def _update(self, file_key: str, fraction: float, stage: str, message: str) -> None:
        with self._lock:
            if file_key in self._finished:
                return
            bounded = min(max(float(fraction), 0.0), 1.0)
            self._active[file_key] = max(self._active.get(file_key, 0.0), bounded)
            self._write_progress(stage, message, os.path.basename(file_key))

    def _mark_file_done(self, file_key: str) -> None:
        with self._lock:
            if file_key in self._finished:
                return
            self._finished.add(file_key)
            self._active.pop(file_key, None)
            self._write_progress(None, None, None)

    def _write_progress(self, stage, message, current_file) -> None:
        with ingest._TASK_PROGRESS_LOCK:
            record = ingest._TASK_PROGRESS.get(self._progress_id)
            if not record or record.get("status") in ("complete", "error"):
                return
            if stage is not None:
                record["stage"] = stage
            if current_file is not None:
                record["current_file"] = current_file
            if message is not None:
                record["message"] = message
            total = int(record.get("total_files", 0) or 0)
            if total > 0:
                units = len(self._finished) + sum(self._active.values())
                overall = min(max(float(units), 0.0), float(total)) / total
                candidate = _PARSE_LOW + (self._high - _PARSE_LOW) * overall
                current = float(record.get("percent", 0.0) or 0.0)
                record["percent"] = min(max(current, candidate), 0.99)
            record["updated_at"] = time.time()
