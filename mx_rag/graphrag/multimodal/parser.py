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

import os
import queue
import threading
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import requests
from loguru import logger
from tqdm import tqdm

from mx_rag.graphrag.multimodal.multimodal_config import MultimodalConfig
from mx_rag.utils.mineru_results import MineruResultStore


class DocumentParser:
    # 单次 result_queue.get 的轮询秒数：超时后重新校验队列与 worker 存活状态，
    # 而不是直接判定整批失败（同一 worker 可能还在处理排队中的后续文件）。
    _QUEUE_POLL_SECONDS = 5.0

    def __init__(self, config: MultimodalConfig,
                 on_event: Optional[Callable[[Dict[str, object]], None]] = None):
        self._config = config
        self._on_event = on_event
        self._batch_size = config.batch_size
        self._K = config.num_workers_per_server
        self.parser_server = config.parser_server
        self.parser_servers = config.parser_servers or [config.parser_server]
        self._output_folder = config.output_folder
        os.makedirs(self._output_folder, exist_ok=True)
        logger.info("DocumentParser SERVERS: {}", str(self.parser_servers))

    def _emit(self, event: Dict[str, object]) -> None:
        """上报真实解析事件；进度回调异常不得影响解析结果。"""
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception as exc:
            logger.warning("MinerU progress callback failed: {}", exc)

    def parse(self, file_list: List[str]) -> Tuple[List[str], List[str]]:
        results = list(self.parse_stream(file_list))
        if not results:
            return [], []
        md_files = [result["md_file"] for result in results if result.get("md_file")]
        md_files = self._collect_markdown_files()
        image_files = self._collect_image_files()
        logger.info("Parsed {} markdown files, {} image files", len(md_files), len(image_files))
        return md_files, image_files

    def parse_stream(self, file_list: List[str]) -> Iterator[Dict[str, str]]:
        valid_files = self._validate_files(file_list)
        if not valid_files:
            logger.warning("No valid files to parse")
            return
        logger.info("Parsing {} files with Mineru", len(valid_files))
        yield from self._batch_infer_stream(valid_files)

    def _validate_files(self, file_list: List[str]) -> List[str]:
        valid = []
        for f in file_list:
            if not os.path.isfile(f):
                logger.warning("File not found: {}", f)
                continue
            valid.append(f)
        return valid

    def _collect_markdown_files(self) -> List[str]:
        output_path = Path(self._output_folder)
        return [str(p) for p in output_path.rglob("*.md")]

    def _collect_image_files(self) -> List[str]:
        output_path = Path(self._output_folder)
        images = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.PNG"]:
            images.extend([str(p) for p in output_path.rglob(ext)])
        return images

    def _parse_one_file(self, server: str, input_file: str) -> Dict[str, str]:
        base_url = server.rstrip("/")
        result = {
            "input_file": input_file,
            "server": server,
            "task_id": "",
            "md_file": "",
            "output_dir": "",
            "error": "",
            "zip_file": "",
            "zip_record_id": "",
        }
        task_id = None
        start_time = time.time()
        try:
            # Step 1: submit parse task via POST /tasks
            with open(input_file, "rb") as f:
                files = {"files": (os.path.basename(input_file), f)}
                data = {
                    "backend": "vlm-engine",
                    "return_md": "true",
                    "return_images": "true",
                    "response_format_zip": "true",
                }
                resp = requests.post(
                    f"{base_url}/tasks",
                    files=files,
                    data=data,
                    timeout=self._config.timeout,
                    # todo 暂时
                    verify=False
                )
                resp.raise_for_status()
                submit_result = resp.json()
                task_id = submit_result.get("task_id")
                result["task_id"] = task_id or ""
                if not task_id:
                    logger.error("No task_id returned for {}", input_file)
                    result["error"] = "No task_id returned"
                    return result
            logger.debug("Task {} submitted for {} on {}", task_id, input_file, server)
            self._emit({
                "type": "mineru_submitted",
                "input_file": input_file,
                "task_id": task_id,
                "server": server,
                "elapsed": round(time.time() - start_time, 1),
            })

            # Step 2: poll GET /tasks/{task_id} until completed or failed
            # 任务级 deadline：单次 HTTP timeout 无法约束"任务一直 running"，
            # 没有该上限时轮询循环永不退出。
            poll_deadline = time.monotonic() + self._config.max_wait
            last_status = None
            while True:
                resp = requests.get(
                    f"{base_url}/tasks/{task_id}",
                    timeout=self._config.timeout,
                )
                resp.raise_for_status()
                task_status = resp.json()
                current_status = task_status.get("status")
                if current_status != last_status:
                    logger.debug("Task {} status: {}", task_id, current_status)
                    last_status = current_status
                self._emit({
                    "type": "mineru_status",
                    "input_file": input_file,
                    "task_id": task_id,
                    "status": str(current_status),
                    "elapsed": round(time.time() - start_time, 1),
                })
                if current_status == "completed":
                    break
                elif current_status == "failed":
                    error = task_status.get("error", "unknown error")
                    logger.error("Task {} failed for {}: {}", task_id, input_file, error)
                    result["error"] = str(error)
                    self._emit({
                        "type": "mineru_failed",
                        "input_file": input_file,
                        "task_id": task_id,
                        "error": str(error),
                        "elapsed": round(time.time() - start_time, 1),
                    })
                    return result
                if time.monotonic() > poll_deadline:
                    result["error"] = (
                        f"MinerU task {task_id} timed out after {self._config.max_wait}s "
                        f"(last_status={last_status})"
                    )
                    logger.error(
                        "MinerU task timeout: input={}, server={}, task_id={}, elapsed={:.2f}s, last_status={}",
                        input_file, server, task_id, time.time() - start_time, last_status,
                    )
                    return result
                time.sleep(2)

            # Step 3: download result ZIP from GET /tasks/{task_id}/result
            resp = requests.get(
                f"{base_url}/tasks/{task_id}/result",
                timeout=self._config.timeout,
                # todo 暂时
                verify=False
            )
            resp.raise_for_status()

            # Retain the exact response before extraction (including malformed ZIPs).
            if self._config.save_mineru_zip:
                try:
                    store = MineruResultStore(self._config.mineru_zip_dir)
                    # 记录解析开始时间（提交任务前），供记录页展示耗时
                    started_iso = datetime.fromtimestamp(
                        start_time, timezone.utc).isoformat()
                    record_id, zip_path = store.save(
                        resp.content, input_file, server, task_id, started_at=started_iso)
                    result.update(zip_file=zip_path, zip_record_id=record_id)
                    logger.info("MinerU ZIP saved: input={}, task_id={}, path={}",
                                input_file, task_id, zip_path)
                except Exception as exc:
                    logger.warning("MinerU ZIP save failed: input={}, task_id={}, error={}",
                                   input_file, task_id, exc)

            # Step 4: extract ZIP to output folder
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
                tmp.write(resp.content)
                tmp_path = tmp.name
            try:
                with zipfile.ZipFile(tmp_path, "r") as zf:
                    zip_names = zf.namelist()
                    task_output = Path(self._output_folder) / f"task_{task_id}"
                    task_output.mkdir(parents=True, exist_ok=True)
                    zf.extractall(task_output)
                    result["output_dir"] = str(task_output)
            finally:
                os.unlink(tmp_path)

            md_files = [
                str(task_output / name)
                for name in zip_names
                if name.lower().endswith(".md")
            ]
            expected_md_name = Path(input_file).stem + ".md"
            matched = [p for p in md_files if Path(p).name == expected_md_name]
            if matched:
                result["md_file"] = matched[0]
            elif md_files:
                result["md_file"] = md_files[0]
                logger.warning(
                    "Task {} completed but no md matched {}, using {}",
                    task_id,
                    expected_md_name,
                    result["md_file"],
                )
            else:
                result["error"] = "No markdown file in MinerU result"
            logger.info(
                "Task {} completed on {}, elapsed={:.2f}s, result extracted for {}",
                task_id,
                server,
                time.time() - start_time,
                input_file,
            )
            return result

        except requests.RequestException as e:
            logger.error(
                "HTTP error for {} on {} (task_id={}, elapsed={:.2f}s): {}",
                input_file,
                server,
                task_id,
                time.time() - start_time,
                e,
            )
            result["error"] = str(e)
            return result
        except Exception as e:
            logger.error(
                "Unexpected error for {} on {} (task_id={}, elapsed={:.2f}s): {}",
                input_file,
                server,
                task_id,
                time.time() - start_time,
                e,
            )
            result["error"] = str(e)
            return result

        finally:
            if result["zip_record_id"]:
                try:
                    store.finish(result["zip_record_id"], result["error"])
                except Exception as exc:
                    logger.warning("MinerU ZIP metadata update failed: record={}, error={}",
                                   result["zip_record_id"], exc)

    def _server_inference(self, server: str, work_queue, progress_bar, progress_lock, result_queue):
        while True:
            try:
                input_file = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                result_queue.put(self._parse_one_file(server, input_file))
            finally:
                with progress_lock:
                    progress_bar.update(1)
                work_queue.task_done()

    def _batch_infer(self, inputs: List[str]):
        for _ in self._batch_infer_stream(inputs):
            pass

    def _batch_infer_stream(self, inputs: List[str]) -> Iterator[Dict[str, str]]:
        work_queue = queue.Queue()
        result_queue = queue.Queue()
        for input_file in inputs:
            work_queue.put(input_file)

        workers = max(1, len(self.parser_servers) * self._K)
        progress_lock = threading.Lock()
        with tqdm(total=len(inputs), desc="Mineru parsing tasks") as pbar:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = []
                for server in self.parser_servers:
                    for _ in range(self._K):
                        futures.append(
                            executor.submit(self._server_inference, server, work_queue, pbar, progress_lock, result_queue)
                        )
                completed = 0
                received = set()
                while completed < len(inputs):
                    try:
                        result = result_queue.get(timeout=self._QUEUE_POLL_SECONDS)
                    except queue.Empty:
                        # worker 的 put 发生在 _server_inference 返回之前，因此
                        # "所有 future 完成"是"不会再有新结果"的充要条件。必须先
                        # 确认这一点再排空队列，否则会在 get 超时与投递之间误判。
                        if not all(future.done() for future in futures):
                            continue
                        # 全部 worker 已结束，此后的 put 不可能再发生，队列快照即终态
                        while True:
                            try:
                                item = result_queue.get_nowait()
                            except queue.Empty:
                                break
                            completed += 1
                            received.add(item.get("input_file"))
                            yield item
                        if completed >= len(inputs):
                            break
                        # 仍有文件从未投递结果：说明某个 worker 在 _parse_one_file
                        # 之外异常终止，必须补 error 结果并退出，否则
                        # while completed < len(inputs) 永不收敛。
                        missing = [
                            item for item in inputs
                            if item not in received
                        ]
                        logger.error(
                            "MinerU batch stalled: {}/{} results received, marking {} file(s) as failed",
                            completed, len(inputs), len(missing),
                        )
                        for item in missing:
                            completed += 1
                            yield {
                                "input_file": item,
                                "server": "",
                                "task_id": "",
                                "md_file": "",
                                "output_dir": "",
                                "error": "MinerU worker terminated before returning a result",
                                "zip_file": "",
                                "zip_record_id": "",
                            }
                        break
                    completed += 1
                    received.add(result.get("input_file"))
                    yield result
                for future in futures:
                    # worker 内部异常已在 result 上体现为 error；这里只回收异常，
                    # 避免 future.result() 二次抛出掩盖已产出的失败结果。
                    exc = future.exception()
                    if exc is not None:
                        logger.warning("MinerU worker exited with exception: {}", exc)

    @staticmethod
    def _batch_generator(lst, batch_size: int):
        for i in range(0, len(lst), batch_size):
            yield lst[i:i + batch_size]
