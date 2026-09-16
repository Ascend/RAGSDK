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

import hashlib
import json
import os
import tempfile
from pathlib import Path


class ExtractionCheckpoint:
    """Persist successful documents without changing extractor task scheduling.

    A checkpoint belongs to one graph, prompt/language configuration and caller
    namespace. Change the namespace when changing models or extraction settings.
    The graph pipeline already requires callers to serialize builds per graph.
    """

    def __init__(self, path, context, interval=32, encrypt_fn=None, decrypt_fn=None):
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer")
        if bool(encrypt_fn) != bool(decrypt_fn):
            raise ValueError("checkpoints require both encrypt_fn and decrypt_fn, or neither")
        self.path = Path(path)
        self.interval = interval
        self.encrypt_fn = encrypt_fn
        self.decrypt_fn = decrypt_fn
        self.context = self._digest(context)
        self.records = {}
        self.dirty = 0
        if self.path.exists():
            payload = self.path.read_text(encoding="utf-8")
            if decrypt_fn:
                payload = decrypt_fn(payload)
            data = json.loads(payload)
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("Invalid extraction checkpoint format")
            if data.get("context") == self.context:
                records = data.get("records")
                if not isinstance(records, dict):
                    raise ValueError("Invalid extraction checkpoint records")
                for key, record in records.items():
                    if (not isinstance(record, dict)
                            or key != self._key(record.get("file_id"), record.get("raw_text"))
                            or not all(field in record for field in (
                                "entity_relations", "event_entity_relations", "event_relations",
                                "llm_output_entity_entity", "llm_output_event_entity",
                                "llm_output_event_event"))):
                        raise ValueError("Invalid extraction checkpoint record")
                self.records = records

    @staticmethod
    def _digest(value):
        serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def _key(cls, source, text):
        return cls._digest([str(source), text])

    def contains(self, doc):
        return self._key(doc.metadata["source"], doc.page_content) in self.records

    def results(self, docs):
        return [self.records[self._key(doc.metadata["source"], doc.page_content)]
                for doc in docs if self.contains(doc)]

    def add(self, record):
        self.records[self._key(record["file_id"], record["raw_text"])] = record
        self.dirty += 1
        if self.dirty >= self.interval:
            self.flush()

    def flush(self):
        if not self.dirty:
            return
        payload = json.dumps({"version": 1, "context": self.context, "records": self.records},
                             ensure_ascii=False)
        if self.encrypt_fn:
            payload = self.encrypt_fn(payload)
            if not isinstance(payload, str):
                raise ValueError("encrypt_fn must return a string")
        # A unique temporary file avoids truncating the last durable checkpoint.
        fd, temp_path = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, self.path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        self.dirty = 0

    def clear(self):
        self.path.unlink(missing_ok=True)
