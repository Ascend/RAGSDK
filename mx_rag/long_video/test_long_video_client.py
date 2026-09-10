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

Unit tests for the long-video client component (httpx.MockTransport, offline).
"""

import asyncio

import httpx
import pytest

from mx_rag.long_video.client import LongVideoServiceClient
from mx_rag.long_video.config import LongVideoConfig
from mx_rag.long_video.errors import (
    LongVideoBadRequestError,
    LongVideoConcurrencyError,
    LongVideoError,
    LongVideoServiceUnavailableError,
    LongVideoTimeoutError,
)
from mx_rag.long_video.paths import resolve_frame_paths, resolve_under_root, to_relpath


def _config(tmp_path, **kw) -> LongVideoConfig:
    params = dict(
        service_url="http://127.0.0.1:8090",
        shared_root=str(tmp_path),
        poll_interval_sec=0.01,
        max_wait_sec=1.0,
    )
    params.update(kw)
    return LongVideoConfig(**params)


def _client(tmp_path, handler, **kw) -> LongVideoServiceClient:
    return LongVideoServiceClient(_config(tmp_path, **kw), transport=httpx.MockTransport(handler))


def _json_response(status: int, payload: dict) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _run(coro):
    return asyncio.run(coro)


class TestConfig:
    def test_valid(self, tmp_path):
        cfg = _config(tmp_path)
        assert cfg.is_active
        assert cfg.to_request_defaults() == {
            "target_segment_duration": 25.0,
            "dedup_diff_threshold": 0.05,
            "max_frames_per_segment": 8,
        }

    def test_inactive_when_url_empty(self):
        cfg = LongVideoConfig(service_url="", shared_root="")
        assert not cfg.is_active

    def test_bad_url(self):
        with pytest.raises(ValueError, match="http"):
            LongVideoConfig(service_url="ftp://x", shared_root="")

    def test_trailing_slash_stripped(self, tmp_path):
        cfg = LongVideoConfig(service_url="http://x:8090/", shared_root=str(tmp_path))
        assert cfg.service_url == "http://x:8090"

    def test_shared_root_must_be_abs_when_active(self):
        with pytest.raises(ValueError, match="绝对路径"):
            LongVideoConfig(service_url="http://x", shared_root="relative/path")

    @pytest.mark.parametrize(
        "kw",
        [
            {"target_segment_duration": 0},
            {"dedup_diff_threshold": 1.0},
            {"max_frames_per_segment": 25},
            {"poll_interval_sec": 0},
            {"describe_concurrency": 0},
            {"token": "x" * 129},
        ],
    )
    def test_field_ranges(self, tmp_path, kw):
        with pytest.raises(ValueError):
            _config(tmp_path, **kw)


class TestPaths:
    def test_resolve_ok(self, tmp_path):
        resolved = resolve_under_root(str(tmp_path), "videos/a.mp4")
        assert resolved.endswith("a.mp4")

    @pytest.mark.parametrize("bad", ["", "/abs/a.mp4", "C:/a.mp4", "../a.mp4", "a\x00.mp4"])
    def test_resolve_rejects(self, tmp_path, bad):
        with pytest.raises(LongVideoBadRequestError):
            resolve_under_root(str(tmp_path), bad)

    def test_resolve_frame_paths(self, tmp_path):
        out = resolve_frame_paths(str(tmp_path), ["kts_cache/f/f1.jpg", "kts_cache/f/f2.jpg"])
        assert len(out) == 2 and all("f" in p for p in out)

    def test_to_relpath_roundtrip(self, tmp_path):
        target = tmp_path / "videos" / "a.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
        rel = to_relpath(str(tmp_path), str(target))
        assert rel == "videos/a.mp4"
        assert resolve_under_root(str(tmp_path), rel)


class TestSubmit:
    def test_submit_202(self, tmp_path):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["json"] = request.read() and __import__("json").loads(request.read())
            return _json_response(202, {"task_id": "lv_abc123", "status": "PENDING"})

        task_id = _run(_client(tmp_path, handler).submit("videos/a.mp4"))
        assert task_id == "lv_abc123"
        assert captured["json"]["video_relpath"] == "videos/a.mp4"
        assert captured["json"]["target_segment_duration"] == 25.0

    def test_submit_400(self, tmp_path):
        client = _client(tmp_path, lambda r: _json_response(400, {"error": {"message": "不支持"}}))
        with pytest.raises(LongVideoBadRequestError, match="不支持"):
            _run(client.submit("a.mkv"))

    def test_submit_429(self, tmp_path):
        client = _client(tmp_path, lambda r: _json_response(429, {"error": {"message": "并发已达上限"}}))
        with pytest.raises(LongVideoConcurrencyError):
            _run(client.submit("a.mp4"))

    def test_submit_503(self, tmp_path):
        client = _client(tmp_path, lambda r: _json_response(503, {"error": {"message": "down"}}))
        with pytest.raises(LongVideoServiceUnavailableError):
            _run(client.submit("a.mp4"))

    def test_submit_connect_error(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with pytest.raises(LongVideoServiceUnavailableError):
            _run(_client(tmp_path, handler).submit("a.mp4"))


class TestWait:
    def _payload(self, status, result=None, error=None, stage="embedding"):
        return {
            "task_id": "lv_x",
            "status": status,
            "progress": {"stage": stage, "done_frames": 1, "total_frames": 2, "elapsed_sec": 0.1},
            "result": result,
            "error": error,
        }

    def test_wait_success_with_progress(self, tmp_path):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] < 3:
                return _json_response(200, self._payload("RUNNING"))
            return _json_response(200, self._payload("SUCCESS", result={"total_segments": 2}))

        progress_seen = []

        async def on_progress(p):
            progress_seen.append(p)

        result = _run(_client(tmp_path, handler).wait("lv_x", on_progress=on_progress))
        assert result == {"total_segments": 2}
        assert len(progress_seen) == 2

    def test_wait_failed_bad_request(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return _json_response(200, self._payload("FAILED", error={"code": "FORMAT_UNSUPPORTED", "message": "F1"}))

        with pytest.raises(LongVideoBadRequestError, match="F1"):
            _run(_client(tmp_path, handler).wait("lv_x"))

    def test_wait_failed_timeout(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return _json_response(200, self._payload("FAILED", error={"code": "TIMEOUT", "message": "超时"}))

        with pytest.raises(LongVideoTimeoutError):
            _run(_client(tmp_path, handler).wait("lv_x"))

    def test_wait_failed_unavailable(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return _json_response(200, self._payload("FAILED", error={"code": "EMBED_UNAVAILABLE", "message": "down"}))

        with pytest.raises(LongVideoServiceUnavailableError):
            _run(_client(tmp_path, handler).wait("lv_x"))

    def test_wait_cancelled(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return _json_response(200, self._payload("CANCELLED"))

        with pytest.raises(LongVideoError, match="取消"):
            _run(_client(tmp_path, handler).wait("lv_x"))

    def test_wait_exceeds_max_wait(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return _json_response(200, self._payload("RUNNING"))

        with pytest.raises(LongVideoTimeoutError):
            _run(_client(tmp_path, handler, max_wait_sec=0.05).wait("lv_x"))


class TestCancelAndHealth:
    def test_cancel(self, tmp_path):
        client = _client(tmp_path, lambda r: _json_response(200, {"cancelled": True}))
        assert _run(client.cancel("lv_x")) is True

    def test_cancel_404(self, tmp_path):
        client = _client(tmp_path, lambda r: _json_response(404, {"error": {"message": "nope"}}))
        with pytest.raises(LongVideoServiceUnavailableError):
            _run(client.cancel("lv_x"))

    def test_health(self, tmp_path):
        payload = {"status": "ok", "checks": {"service": True, "shared_root": True, "embedding": True}}
        client = _client(tmp_path, lambda r: _json_response(200, payload))
        out = _run(client.health())
        assert out["status"] == "ok" and out["_http_status"] == 200

    def test_health_connect_error(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with pytest.raises(LongVideoServiceUnavailableError):
            _run(_client(tmp_path, handler).health())
