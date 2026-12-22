"""上传流程共用的目录、文件类型与文件名处理规则。"""

import os
import uuid
from http import HTTPStatus
from pathlib import Path

from loguru import logger


class UploadError(Exception):
    """上传过程中可预期的错误，携带 HTTP 状态码与错误信息。"""
    def __init__(self, status_code: int, error_info: str):
        self.status_code = status_code
        self.error_info = error_info
        super().__init__(error_info)


# 上传文件白名单与大小限制
_UPLOAD_ALLOWED_EXTENSIONS = {
    ".txt", ".md", ".docx", ".pdf", ".pptx", ".xls", ".xlsx", ".csv",
    ".jpg", ".jpeg", ".png",
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    ".aac", ".acc", ".mp3", ".wav",
    ".zip", ".tar", ".gz", ".tgz",
}
_UPLOAD_MAX_FILE_SIZE = 50 * 1024 * 1024  # 非视频文件 50MB


def resolve_under(root, name, label: str = "file path"):
    """把不可信名字解析到 root 之下，越界即拒绝。

    与 `media_store.py` 的既有写法保持一致：
    - `Path.resolve()` 而非 `abspath(normpath())`：前者会解析符号链接，
      能把"看似在目录内、实际指向目录外"的路径拦下；
    - `is_relative_to()` 而非 `startswith()`：前者是路径段级比较，
      不会把 `/data/files_evil` 误判为 `/data/files` 的子路径。

    Raises:
        UploadError: 名字为空、含 NUL、或解析后超出 root 时。
    """
    if not isinstance(name, (str, os.PathLike)):
        raise UploadError(HTTPStatus.BAD_REQUEST, f"Invalid {label}")
    raw = os.fspath(name)
    if not raw or "\x00" in raw:
        raise UploadError(HTTPStatus.BAD_REQUEST, f"Invalid {label}")
    base = Path(root).resolve()
    candidate = (base / raw).resolve()
    if not candidate.is_relative_to(base):
        raise UploadError(HTTPStatus.BAD_REQUEST, f"Invalid {label}")
    return candidate


def _validate_upload_extension(filename: str) -> str:
    """校验文件扩展名，返回小写扩展名。"""
    file_ext = Path(filename).suffix.lower()
    # 诊断日志：打印文件名、解析出的扩展名、是否在白名单中
    logger.info(f"[DIAG] _validate_upload_extension: filename='{filename}', "
                f"file_ext='{file_ext}', in_whitelist={file_ext in _UPLOAD_ALLOWED_EXTENSIONS}, "
                f"whitelist_size={len(_UPLOAD_ALLOWED_EXTENSIONS)}, "
                f"whitelist_has_zip={'.zip' in _UPLOAD_ALLOWED_EXTENSIONS}")
    if file_ext not in _UPLOAD_ALLOWED_EXTENSIONS:
        raise UploadError(
            HTTPStatus.BAD_REQUEST,
            f"File type not allowed (ext='{file_ext}'). Allowed types: {', '.join(sorted(_UPLOAD_ALLOWED_EXTENSIONS))}",
        )
    return file_ext


# 上传文件存储目录：默认 /home/data/files（与 video.path_mapping.local_prefix对齐）
# 可通过环境变量 UPLOAD_FILE_DIR 覆盖
upload_file_dir = os.environ.get("UPLOAD_FILE_DIR", "/home/data/files")

# 图片文件扩展名集合，用于区分图片分支与文档分支
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# 视频文件扩展名集合，用于区分视频分支与文档/图片分支
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

# 音频文件扩展名集合（纯音频格式，走 ASR 语音转写分支）。
# 注意：.mp4 同时是视频容器格式，继续走视频解析分支以保持原有行为；
# .acc 为用户侧常见笔误扩展名（标准为 .aac），一并纳入兼容。
AUDIO_EXTENSIONS = {".aac", ".acc", ".mp3", ".wav"}

# 多模态解析后入库文档名变为 {stem}.md 的文件类型（与 _process_multimodal_upload
# 的转换规则一致：pdf/pptx/docx/xls/xlsx 走 MinerU、图片走 md 路径、音频走 ASR 转写稿）。
# 图片和 Excel 还可能按原文件名入库，查重时需兼容原文件名与 md 文件名。
MD_INGEST_EXTENSIONS = {".pdf", ".pptx", ".docx", ".xls", ".xlsx", ".jpg", ".jpeg", ".png",
                        ".aac", ".acc", ".mp3", ".wav"}

# 可合并进入一次 MinerU batch 的文档类型。图片、音频、视频和 CSV 仍走原链路。
MINERU_BATCH_EXTENSIONS = {".pdf", ".pptx", ".docx", ".xls", ".xlsx"}


def _archive_temp_path(filename: str) -> tuple:
    """为上传的压缩包分配临时目录与落盘路径，返回 (temp_dir, archive_path)。

    临时目录由服务端命名（uuid），文件名保留原始 basename：
    单文件 .gz 上传的兜底解压靠 `Path(archive_path).stem` 推导内层文件名
    （report.txt.gz → report.txt），若改成固定名会解出无扩展名的 `upload`
    并被上传白名单当作非法类型跳过，造成静默丢数据。

    basename 仍经 `resolve_under()` 做归属校验，因此不能越出临时目录。
    """
    archive_ext = _validate_upload_extension(filename)
    archive_name = Path(filename).name or f"upload{archive_ext}"
    temp_dir = os.path.join(upload_file_dir, "_temp_archive", uuid.uuid4().hex)
    # 先校验 basename 再建目录：resolve_under 抛错时不能留下空临时目录。
    archive_path = str(resolve_under(temp_dir, archive_name, label="archive name"))
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir, archive_path


def _is_audio_file(file_path):
    """判断文件是否为音频文件（ASR 语音转写分支）"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in AUDIO_EXTENSIONS


def _is_image_file(file_path):
    """判断文件是否为独立图片文件（非文档中嵌入的图片）"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in IMAGE_EXTENSIONS


def _is_video_file(file_path: str) -> bool:
    """判断文件是否为支持的视频格式"""
    file_ext = Path(file_path).suffix.lower()
    return file_ext in VIDEO_EXTENSIONS


def _repair_filename_encoding(filename: str) -> str:
    """修复 multipart 上传时中文文件名编码错误。

    问题：requests 库在前端将中文文件名编码为 GBK 字节放入 Content-Disposition 头，
    python-multipart 在后端按 latin-1/CP437 解码，导致乱码。

    修复策略：尝试多种 src→dst 编码路径，若结果包含中文字符则视为修复成功。
    """
    if not filename or filename.isascii():
        return filename
    # 已经是正常中文（直接可读），无需修复
    if any('\u4e00' <= c <= '\u9fff' for c in filename):
        return filename
    # 尝试多种编码修复路径
    for src_enc, dst_enc in [
        ('latin-1', 'utf-8'),
        ('latin-1', 'gbk'),
        ('cp437', 'gbk'),
        ('cp437', 'utf-8'),
        ('cp1252', 'gbk'),
    ]:
        try:
            repaired = filename.encode(src_enc).decode(dst_enc)
            # 验证结果是否包含常见中文字符
            if any('\u4e00' <= c <= '\u9fff' for c in repaired):
                logger.info(f"filename encoding repaired: {src_enc}→{dst_enc}, "
                            f"'{filename}' → '{repaired}'")
                return repaired
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            continue
    # 无法修复，返回原始文件名
    logger.warning(f"filename encoding repair failed for: {filename}")
    return filename
