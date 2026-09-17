"""Durable, independently addressable MinerU result archives."""

import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


class MineruResultStore:
    def __init__(self, directory):
        self.root = Path(directory).expanduser().resolve()

    def _path(self, record_id, filename):
        if not re.fullmatch(r"[0-9a-f]{32}", record_id):
            raise FileNotFoundError("Invalid MinerU result ID")
        directory = self.root / record_id
        path = directory / filename
        # Records and their files must not redirect outside the storage root.
        if directory.is_symlink() or path.is_symlink():
            raise FileNotFoundError("Invalid MinerU result path")
        if path.resolve().parent != directory or directory.parent != self.root:
            raise FileNotFoundError("Invalid MinerU result path")
        return path

    @staticmethod
    def _atomic_write(path, content):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = stream.name
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def save(self, content, input_file, server, task_id):
        record_id = uuid.uuid4().hex
        directory = self.root / record_id
        directory.mkdir(parents=True, exist_ok=False)
        self._atomic_write(directory / "result.zip", content)
        metadata = {
            "record_id": record_id,
            "file_name": Path(input_file).name,
            "input_file": str(input_file),
            "server": server,
            "task_id": task_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "size": len(content),
            "status": "downloaded",
            "error": "",
        }
        self._atomic_write(directory / "metadata.json", json.dumps(
            metadata, ensure_ascii=False, indent=2).encode("utf-8"))
        return record_id, str(directory / "result.zip")

    def get(self, record_id):
        path = self._path(record_id, "metadata.json")
        metadata = json.loads(path.read_text(encoding="utf-8"))
        required = ("file_name", "created_at", "server", "task_id", "status", "error")
        if (metadata.get("record_id") != record_id
                or any(not isinstance(metadata.get(key), str) for key in required)
                or not isinstance(metadata.get("size"), int)):
            raise ValueError("Invalid MinerU result metadata")
        return metadata

    def finish(self, record_id, error):
        metadata = self.get(record_id)
        metadata.update(status="error" if error else "parsed", error=error)
        self._atomic_write(self._path(record_id, "metadata.json"), json.dumps(
            metadata, ensure_ascii=False, indent=2).encode("utf-8"))

    def archive(self, record_id):
        metadata = self.get(record_id)
        path = self._path(record_id, "result.zip")
        if not path.is_file():
            raise FileNotFoundError("MinerU ZIP is missing")
        return metadata, path

    def list_records(self, query="", offset=0, limit=20):
        records = []
        if self.root.is_dir():
            for directory in self.root.iterdir():
                try:
                    metadata, _ = self.archive(directory.name)
                    if query.casefold() in metadata["file_name"].casefold():
                        # Do not expose server filesystem paths through the API.
                        records.append({k: v for k, v in metadata.items() if k != "input_file"})
                except (OSError, ValueError, TypeError, AttributeError):
                    continue  # Ignore incomplete, manually removed or damaged records.
        records.sort(key=lambda item: (item["created_at"], item["record_id"]), reverse=True)
        return {"items": records[offset:offset + limit], "total": len(records)}

    def delete(self, record_id):
        # Apply the same ID and symlink checks as downloads before removing a record.
        path = self._path(record_id, "result.zip")
        self._path(record_id, "metadata.json")
        shutil.rmtree(path.parent)
