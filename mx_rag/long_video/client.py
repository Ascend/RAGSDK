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

Async HTTP client of the LV-Service task API (RFC §5.1~§5.3).

Dependency-light by design (httpx only): no graphrag/multimodal heavy
chains are pulled in, so the component stays importable and unit-testable
on any machine. All status-code mapping follows RFC §5.2 (RAG side
semantics: 400/502/504/429).
"""

import asyncio
import time
from typing import Any, Awaitable, Callable, Dict, Optional

import httpx

from .config import LongVideoConfig
from .errors import (
    LongVideoBadRequestError,
    LongVideoConcurrencyError,
    LongVideoError,
    LongVideoServiceUnavailableError,
    LongVideoTimeoutError,
)

_TERMINAL_STATES = ("SUCCESS", "FAILED", "CANCELLED")
_TASK_FAILED_CODES_BAD_REQUEST = ("VIDEO_INVALID", "FORMAT_UNSUPPORTED")
_TASK_FAILED_CODES_UNAVAILABLE = ("EMBED_UNAVAILABLE", "OOM", "INTERNAL")


class LongVideoServiceClient:
    """Client of the LV-Service long-video understanding service."""

    def __init__(self, config: LongVideoConfig, transport: Optional[httpx.AsyncBaseTransport] = None):
        if not isinstance(config, LongVideoConfig):
            raise TypeError("config must be a LongVideoConfig")
        if not config.is_active:
            raise ValueError("service_url 未配置，长视频链路不可用")
        self._config = config
        self._transport = transport

    # ------------------------------------------------------------------ #
    # plumbing
    # ------------------------------------------------------------------ #
    def _new_client(self) -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {self._config.token}"} if self._config.token else {}
        return httpx.AsyncClient(
            base_url=self._config.service_url,
            timeout=httpx.Timeout(30.0),
            headers=headers,
            transport=self._transport,
        )

    @staticmethod
    def _error_message(resp: httpx.Response) -> str:
        try:
            payload = resp.json()
            error = payload.get("error") or {}
            return str(error.get("message") or resp.text[:200])
        except ValueError:
            return resp.text[:200]

    # ------------------------------------------------------------------ #
    # task API
    # ------------------------------------------------------------------ #
    async def submit(self, video_relpath: str, **overrides: Any) -> str:
        """Submits a segmentation task; returns the task id (202).

        Raises:
            LongVideoBadRequestError: 400 from the service (invalid input/format).
            LongVideoConcurrencyError: 429, service gate full.
            LongVideoServiceUnavailableError: 5xx or connection failure.
        """
        body: Dict[str, Any] = {"video_relpath": video_relpath}
        body.update(self._config.to_request_defaults())
        body.update(overrides)
        try:
            async with self._new_client() as client:
                resp = await client.post("/v1/long_video/segment", json=body)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务不可达：{exc}") from exc
        except httpx.HTTPError as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务请求失败：{exc}") from exc

        if resp.status_code == 202:
            task_id = resp.json().get("task_id", "")
            if not task_id:
                raise LongVideoServiceUnavailableError("长视频服务响应缺少 task_id")
            return task_id
        if resp.status_code == 400:
            raise LongVideoBadRequestError(self._error_message(resp))
        if resp.status_code == 429:
            raise LongVideoConcurrencyError(self._error_message(resp) or "并发任务数已达上限，请稍后重试")
        if resp.status_code in (502, 503, 504):
            raise LongVideoServiceUnavailableError(self._error_message(resp))
        raise LongVideoError(f"长视频服务返回异常状态码 {resp.status_code}：{self._error_message(resp)}")

    async def poll(self, task_id: str) -> Dict[str, Any]:
        """Fetches the task detail payload once."""
        try:
            async with self._new_client() as client:
                resp = await client.get(f"/v1/long_video/tasks/{task_id}")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务不可达：{exc}") from exc
        except httpx.HTTPError as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务请求失败：{exc}") from exc
        if resp.status_code == 404:
            raise LongVideoServiceUnavailableError(f"任务不存在或服务状态异常：{task_id}")
        if resp.status_code != 200:
            raise LongVideoServiceUnavailableError(f"查询任务失败（{resp.status_code}）")
        return resp.json()

    async def wait(
        self,
        task_id: str,
        on_progress: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        """Polls until the task reaches a terminal state; returns the result payload.

        Raises:
            LongVideoBadRequestError: task FAILED with VIDEO_INVALID/FORMAT_UNSUPPORTED.
            LongVideoTimeoutError: task FAILED with TIMEOUT, or max_wait_sec exceeded.
            LongVideoServiceUnavailableError: task FAILED with service-side codes.
            LongVideoError: task CANCELLED.
        """
        started = time.monotonic()
        while True:
            detail = await self.poll(task_id)
            status = detail.get("status", "")
            if on_progress is not None and status not in _TERMINAL_STATES:
                await on_progress(detail.get("progress") or {})
            if status == "SUCCESS":
                result = detail.get("result")
                if not isinstance(result, dict):
                    raise LongVideoServiceUnavailableError("任务成功但响应缺少 result")
                return result
            if status == "FAILED":
                self._raise_task_failed(detail.get("error") or {})
            if status == "CANCELLED":
                raise LongVideoError(f"任务已取消：{task_id}")
            if time.monotonic() - started > self._config.max_wait_sec:
                raise LongVideoTimeoutError(f"等待长视频分段任务超时（>{self._config.max_wait_sec:.0f}s）：{task_id}")
            await asyncio.sleep(self._config.poll_interval_sec)

    @staticmethod
    def _raise_task_failed(error: Dict[str, Any]) -> None:
        code = str(error.get("code", ""))
        message = str(error.get("message", "任务失败"))
        if code in _TASK_FAILED_CODES_BAD_REQUEST:
            raise LongVideoBadRequestError(message)
        if code == "TIMEOUT":
            raise LongVideoTimeoutError(message)
        if code in _TASK_FAILED_CODES_UNAVAILABLE:
            raise LongVideoServiceUnavailableError(message)
        raise LongVideoError(f"[{code}] {message}")

    async def cancel(self, task_id: str) -> bool:
        """Cancels a task; returns True when it actually transitioned to CANCELLED."""
        try:
            async with self._new_client() as client:
                resp = await client.delete(f"/v1/long_video/tasks/{task_id}")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务不可达：{exc}") from exc
        except httpx.HTTPError as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务请求失败：{exc}") from exc
        if resp.status_code == 404:
            raise LongVideoServiceUnavailableError(f"任务不存在或服务状态异常：{task_id}")
        if resp.status_code != 200:
            raise LongVideoServiceUnavailableError(f"取消任务失败（{resp.status_code}）")
        return bool(resp.json().get("cancelled"))

    async def health(self) -> Dict[str, Any]:
        """Aggregated health payload of the service (self + shared_root + embedding)."""
        try:
            async with self._new_client() as client:
                resp = await client.get("/v1/long_video/health")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务不可达：{exc}") from exc
        except httpx.HTTPError as exc:
            raise LongVideoServiceUnavailableError(f"长视频服务请求失败：{exc}") from exc
        payload = resp.json()
        payload["_http_status"] = resp.status_code
        return payload
