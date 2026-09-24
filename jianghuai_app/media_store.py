"""视觉索引专用的知识库隔离、内容寻址媒体存储。"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .upload_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, upload_file_dir


_ASSET_KEY = re.compile(r"^[0-9a-f]{64}\.(?:jpg|jpeg|png|mp4|avi|mov|mkv|flv|wmv|webm)$")
_COPY_CHUNK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class StoredAsset:
    key: str
    path: Path
    sha256: str
    size: int
    created: bool


class MediaStoreError(RuntimeError):
    pass


class MediaAssetStore:
    """原始上传文件不会在这里被移动或修改；返回不可变副本的相对 key。"""

    def __init__(self, knowledge_name: str, root: str | Path | None = None):
        if not isinstance(knowledge_name, str) or not knowledge_name or len(knowledge_name) > 1024:
            raise ValueError("knowledge_name 不合法")
        self.upload_root = Path(root or upload_file_dir).resolve()
        digest = hashlib.sha256(knowledge_name.encode("utf-8")).hexdigest()[:24]
        self.asset_root = self.upload_root / "_visual_assets" / digest

    def _source(self, source_path: str | Path) -> Path:
        source = Path(source_path).resolve()
        if not source.is_relative_to(self.upload_root) or not source.is_file():
            raise MediaStoreError("原始媒体不在受控上传目录内")
        if source.is_relative_to(self.upload_root / "_visual_assets"):
            raise MediaStoreError("不能把视觉素材副本再次作为上传源")
        if source.suffix.lower() not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise MediaStoreError("仅允许保存独立上传的图片或视频")
        return source

    def resolve(self, key: str) -> Path:
        if not isinstance(key, str) or not _ASSET_KEY.fullmatch(key):
            raise MediaStoreError("媒体素材标识不合法")
        if not self.asset_root.resolve().is_relative_to(self.upload_root):
            raise MediaStoreError("视觉素材目录越界")
        path = (self.asset_root / key).resolve()
        if not path.is_relative_to(self.asset_root.resolve()) or not path.is_file():
            raise MediaStoreError("媒体素材不存在")
        return path

    def put_file(self, source_path: str | Path) -> StoredAsset:
        source = self._source(source_path)
        size = source.stat().st_size
        if size <= 0:
            raise MediaStoreError("原始媒体为空")
        asset_base = self.upload_root / "_visual_assets"
        if not asset_base.resolve().is_relative_to(self.upload_root):
            raise MediaStoreError("视觉素材目录越界")
        self.asset_root.mkdir(parents=True, exist_ok=True)
        if not self.asset_root.resolve().is_relative_to(self.upload_root):
            raise MediaStoreError("视觉素材目录越界")
        sha256 = self._sha256_file(source)
        key = f"{sha256}{source.suffix.lower()}"
        destination = self.asset_root / key
        if destination.exists():
            if not destination.resolve().is_relative_to(self.asset_root.resolve()):
                raise MediaStoreError("视觉素材路径越界")
            if destination.stat().st_size != size or self._sha256_file(destination) != sha256:
                raise MediaStoreError("已有同名视觉素材内容不一致")
            return StoredAsset(key, destination, sha256, size, False)
        if shutil.disk_usage(self.asset_root).free < size:
            raise MediaStoreError("视觉素材存储空间不足")
        fd, temporary = tempfile.mkstemp(prefix=".visual_", dir=self.asset_root)
        digest = hashlib.sha256()
        copied = 0
        try:
            with os.fdopen(fd, "wb") as target, source.open("rb") as original:
                while chunk := original.read(_COPY_CHUNK_BYTES):
                    copied += len(chunk)
                    if copied > size:
                        raise MediaStoreError("复制期间原始媒体发生变化")
                    digest.update(chunk)
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            if copied != size:
                raise MediaStoreError("复制期间原始媒体发生变化")
            if digest.hexdigest() != sha256:
                raise MediaStoreError("复制期间原始媒体发生变化")
            if destination.exists():
                if not destination.resolve().is_relative_to(self.asset_root.resolve()):
                    raise MediaStoreError("视觉素材路径越界")
                if destination.stat().st_size != copied or self._sha256_file(destination) != sha256:
                    raise MediaStoreError("已有同名视觉素材内容不一致")
                return StoredAsset(key, destination, sha256, copied, False)
            os.replace(temporary, destination)
            return StoredAsset(key, destination, sha256, copied, True)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def prune(self, referenced_keys: set[str]) -> list[str]:
        """删除本知识库不再被生效索引引用的素材，返回已删除 key。"""
        if not isinstance(referenced_keys, set) or any(
                not isinstance(key, str) or not _ASSET_KEY.fullmatch(key)
                for key in referenced_keys):
            raise MediaStoreError("引用素材标识不合法")
        if not self.asset_root.exists():
            return []
        root = self.asset_root.resolve()
        if not root.is_relative_to(self.upload_root / "_visual_assets"):
            raise MediaStoreError("视觉素材目录越界")
        removed = []
        for path in self.asset_root.iterdir():
            if not path.is_file() or path.name.startswith(".visual_"):
                continue
            if not _ASSET_KEY.fullmatch(path.name):
                continue
            if path.name not in referenced_keys:
                path.unlink()
                removed.append(path.name)
        try:
            self.asset_root.rmdir()
        except OSError:
            pass
        return removed

    def list_keys(self) -> list[str]:
        if not self.asset_root.exists():
            return []
        root = self.asset_root.resolve()
        if not root.is_relative_to(self.upload_root / "_visual_assets"):
            raise MediaStoreError("视觉素材目录越界")
        return sorted(path.name for path in root.iterdir()
                      if path.is_file() and _ASSET_KEY.fullmatch(path.name))

    def drop(self) -> None:
        """删除本知识库隔离的全部视觉素材，不影响其他知识库。"""
        if not self.asset_root.exists():
            return
        root = self.asset_root.resolve()
        if not root.is_relative_to(self.upload_root / "_visual_assets"):
            raise MediaStoreError("视觉素材目录越界")
        shutil.rmtree(root)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(_COPY_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
