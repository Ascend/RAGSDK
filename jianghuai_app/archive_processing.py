"""压缩包格式识别、文件名修复与安全递归解压。"""

import os
import stat
import tarfile
import zipfile
from http import HTTPStatus
from pathlib import Path
from typing import List

from loguru import logger

from .upload_utils import UploadError, _validate_upload_extension


# 压缩包扩展名集合，用于区分压缩包分支与普通文件分支
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz"}
# 压缩包安全限制：文件数上限、解压后总大小上限、嵌套深度
MAX_ARCHIVE_FILE_COUNT = 500
MAX_ARCHIVE_TOTAL_SIZE = 2 * 1024 * 1024 * 1024  # 2GB
MAX_ARCHIVE_DEPTH = 3  # 嵌套压缩包最大解压层数（防 zip bomb 递归）


def _is_archive_file(filename: str) -> bool:
    """判断文件是否为压缩包格式（zip/tar/gz/tgz）。

    .gz 可能是 .tar.gz（tar 压缩包）或普通 gzip 单文件，
    统一视为压缩包，由 _extract_archive 内部判断解压方式。
    """
    file_ext = Path(filename).suffix.lower()
    result = file_ext in ARCHIVE_EXTENSIONS
    logger.info(f"[DIAG] _is_archive_file: filename='{filename}', file_ext='{file_ext}', "
                f"is_archive={result}, ARCHIVE_EXTENSIONS={sorted(ARCHIVE_EXTENSIONS)}")
    return result


def _repair_archive_filename(name: str) -> str:
    """修复 zip 内非 UTF-8 编码的文件名（Windows 压缩的 GBK 中文名）。

    Python zipfile 对未设置 UTF-8 flag（0x800）的条目按 CP437 解码文件名，
    GBK 中文会变成乱码（如 药品清单.jpg → ╥⌐╞╖╟σ╡Ñ.jpg，日志中表现为 ????）。
    尝试 CP437 字节还原后按 GBK / UTF-8 重新解码，成功且含中文字符则返回修复名，
    否则原样返回（ASCII 名或已正确解码的名不受影响）。
    """
    if not name or name.isascii():
        return name
    try:
        raw = name.encode("cp437")
    except UnicodeEncodeError:
        return name
    for enc in ("gbk", "utf-8"):
        try:
            fixed = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if any('\u4e00' <= c <= '\u9fff' for c in fixed):
            return fixed
    return name


def _is_safe_member_path(name: str, dest_dir: str) -> bool:
    """判断压缩包成员名解析后是否仍在解压目录内。

    用 resolve() + is_relative_to() 而非 normpath + startswith：
    前者是路径段级比较，后者会把 dest_evil 误判为 dest 的子路径。
    """
    if not name or "\x00" in name:
        return False
    base = Path(dest_dir).resolve()
    try:
        candidate = (base / name).resolve()
    except (OSError, ValueError):
        return False
    return candidate.is_relative_to(base)


def _zip_member_role(info: zipfile.ZipInfo) -> str:
    """根据 external_attr 判断 zip 条目类型：link / dir / file。

    zipfile 没有 islink()，符号链接靠 Unix 模式位标识（高 16 位）。
    """
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode and stat.S_ISLNK(mode):
        return "link"
    if info.is_dir():
        return "dir"
    return "file"


def _safe_extract_zip(archive_path: str, dest_dir: str, stats: dict = None):
    """安全解压 ZIP：校验文件数、总大小（跨层累计）、防路径穿越。

    嵌套压缩包成员同样提取（不再跳过），由 _recursive_extract 递归解压。
    解压前修复非 UTF-8（GBK）编码的中文文件名，避免乱码贯穿解析/入库/预览全流程。
    stats: 跨层累计统计 {"file_count": int, "total_size": int}，None 时本层独立校验。
    """
    stats = stats or {"file_count": 0, "total_size": 0}
    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.infolist()
        if stats["file_count"] + len(members) > MAX_ARCHIVE_FILE_COUNT:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                f"压缩包文件数超限（>{MAX_ARCHIVE_FILE_COUNT}）",
            )
        total_size = sum(m.file_size for m in members)
        if stats["total_size"] + total_size > MAX_ARCHIVE_TOTAL_SIZE:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                "压缩包解压后总大小超限（>2GB）",
            )
        stats["file_count"] += len(members)
        stats["total_size"] += total_size
        for member in members:
            # 修复非 UTF-8 文件名（Windows GBK zip；UTF-8 flag 已设置的条目不受影响）
            if not (member.flag_bits & 0x800):
                fixed = _repair_archive_filename(member.filename)
                if fixed != member.filename:
                    logger.info(f"zip member filename repaired: {member.filename} → {fixed}")
                    member.filename = fixed
            # 解压前先剔除非普通文件：符号链接/硬件链接成员的名字可能完全正常，
            # 但指向目录外；只查 .. 和绝对路径拦不住。
            if _zip_member_role(member) == "link":
                logger.warning(f"跳过链接类压缩包成员: {member.filename}")
                continue
            if not _is_safe_member_path(member.filename, dest_dir):
                logger.warning(f"跳过可疑路径的压缩包成员: {member.filename}")
                continue
            zf.extract(member, dest_dir)


def _safe_extract_tar(archive_path: str, dest_dir: str, stats: dict = None):
    """安全解压 TAR/TAR.GZ：校验文件数、总大小（跨层累计）、防路径穿越。

    嵌套压缩包成员同样提取（不再跳过），由 _recursive_extract 递归解压。
    stats: 跨层累计统计 {"file_count": int, "total_size": int}，None 时本层独立校验。
    """
    stats = stats or {"file_count": 0, "total_size": 0}
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        if stats["file_count"] + len(members) > MAX_ARCHIVE_FILE_COUNT:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                f"压缩包文件数超限（>{MAX_ARCHIVE_FILE_COUNT}）",
            )
        total_size = sum(m.size for m in members if m.isfile())
        if stats["total_size"] + total_size > MAX_ARCHIVE_TOTAL_SIZE:
            raise UploadError(
                HTTPStatus.BAD_REQUEST,
                "压缩包解压后总大小超限（>2GB）",
            )
        stats["file_count"] += len(members)
        stats["total_size"] += total_size
        for member in members:
            # 解压前先剔除非普通文件：tar 符号链接成员的名字可以是正常相对路径，
            # 但指向任意位置；后续普通成员再以它为前缀写入即绕过名字检查。
            if member.issym() or member.islnk():
                logger.warning(f"跳过链接类压缩包成员: {member.name}")
                continue
            if not (member.isfile() or member.isdir()):
                logger.warning(f"跳过非普通文件压缩包成员: {member.name}")
                continue
            if not _is_safe_member_path(member.name, dest_dir):
                logger.warning(f"跳过可疑路径的压缩包成员: {member.name}")
                continue
            try:
                tf.extract(member, dest_dir)
            except Exception as e:
                logger.warning(f"解压成员 {member.name} 失败: {e}")


def _recursive_extract(archive_path: str, dest_dir: str, depth: int = 0, stats: dict = None):
    """递归解压压缩包：支持嵌套压缩包与目录结构，安全限制跨层累计生效。

    - 解压后扫描新出现的压缩包文件，逐个递归解压到其所在目录（保持目录结构），
      递归完成后删除嵌套压缩包文件，避免其被当作普通文件收集
    - stats["seen"] 记录已处理过的压缩包绝对路径：外层压缩包自身常驻解压目录，
      内层扫描会再次发现它（同一路径的副本），命中 seen 直接删除跳过，防互相发现死循环
    - 深度上限 MAX_ARCHIVE_DEPTH 兜底（如不同路径的深层嵌套）
    - stats: 跨层累计 {"file_count", "total_size", "seen"}，各层共享同一统计
    """
    stats = stats or {"file_count": 0, "total_size": 0, "seen": set()}
    if depth > MAX_ARCHIVE_DEPTH:
        raise UploadError(
            HTTPStatus.BAD_REQUEST,
            f"压缩包嵌套层级过深（>{MAX_ARCHIVE_DEPTH} 层），已停止解压",
        )
    stats["seen"].add(os.path.abspath(archive_path))
    archive_ext = Path(archive_path).suffix.lower()
    if archive_ext == ".zip":
        _safe_extract_zip(archive_path, dest_dir, stats)
    elif archive_ext in (".tar", ".tgz"):
        _safe_extract_tar(archive_path, dest_dir, stats)
    elif archive_ext == ".gz":
        # .gz 可能是 .tar.gz 或普通 gzip 单文件
        try:
            _safe_extract_tar(archive_path, dest_dir, stats)
        except tarfile.ReadError:
            logger.info(f"not a tar.gz, trying plain gzip decompress: {archive_path}")
            import gzip
            inner_name = Path(archive_path).stem  # 去掉 .gz 后缀
            inner_path = os.path.join(dest_dir, inner_name)
            with gzip.open(archive_path, "rb") as gz_f:
                with open(inner_path, "wb") as out_f:
                    out_f.write(gz_f.read())
            stats["file_count"] += 1
            stats["total_size"] += os.path.getsize(inner_path)
            if stats["total_size"] > MAX_ARCHIVE_TOTAL_SIZE:
                raise UploadError(HTTPStatus.BAD_REQUEST, "压缩包解压后总大小超限（>2GB）")
    else:
        raise UploadError(HTTPStatus.BAD_REQUEST, f"不支持的压缩包格式: {archive_ext}")

    # 扫描解压目录中的压缩包文件，逐个递归解压（保持目录结构）；
    # 已处理过的（含当前压缩包自身及其同路径副本）由 seen 机制删除跳过
    nested_archives = []
    for root, dirs, files in os.walk(dest_dir):
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            if _is_archive_file(fname):
                nested_archives.append(fpath)
    for nested_path in nested_archives:
        if os.path.abspath(nested_path) in stats["seen"]:
            # 已处理过的压缩包（自身副本/外层包被内层扫描再次发现），删除避免误收集
            if os.path.exists(nested_path):
                os.remove(nested_path)
            continue
        _recursive_extract(nested_path, os.path.dirname(nested_path), depth + 1, stats)
        # 解压完成后删除嵌套压缩包，避免其被当作普通文件收集
        if os.path.exists(nested_path):
            os.remove(nested_path)


def _plan_archive_parse(extracted_files: List[str]) -> tuple:
    """压缩包内文件解析规划：内容去重（跨嵌套层/跨目录）+ 目标文件名预分配。

    背景：嵌套压缩包解压后，外层与内层可能出现同内容文件（同一批文件被重复打包），
    逐一解析会造成预览/入库重复；不同目录的同名文件（内容不同）直接拷贝同名会互相覆盖。

    本函数在解析前（单线程）完成两类处理，消除并行解析阶段的重名竞态：
      1. 内容去重：按文件内容 md5，同内容只保留第一个，其余记入 skipped
      2. 目标文件名预分配：同名（内容不同）文件追加序号（a.pdf → a_1.pdf），
         每个源文件对应唯一目标文件名，_parse_one 拷贝时不再做检查-改名

    Returns:
        (parse_plans, skipped_files)
        parse_plans: List[(源路径, 目标文件名)] —— 每个计划对应一次解析
        skipped_files: 跳过的文件记录（扩展名不合规 / 内容重复）
    """
    import hashlib

    parse_plans = []
    skipped_files = []
    seen_hashes = set()   # 已纳入解析的内容 md5
    used_names = set()    # 已分配的目标文件名（小写不敏感，兼容 Windows 文件系统）
    for fpath in extracted_files:
        fname = os.path.basename(fpath)
        try:
            _validate_upload_extension(fname)
        except UploadError as e:
            skipped_files.append({
                "file": fname,
                "info": None,
                "error_info": f"压缩包内文件跳过: {e.error_info}",
            })
            continue
        # 内容去重：跨嵌套层/跨目录的同内容文件只保留第一个
        h = hashlib.md5()
        with open(fpath, "rb") as f:
            while True:
                block = f.read(1024 * 1024)
                if not block:
                    break
                h.update(block)
        file_hash = h.hexdigest()
        if file_hash in seen_hashes:
            skipped_files.append({
                "file": fname,
                "info": None,
                "error_info": "压缩包内重复文件已跳过（内容与已解析文件相同）",
            })
            continue
        seen_hashes.add(file_hash)
        # 目标文件名预分配：同名（内容不同）追加序号，保证每个源文件目标唯一
        dest_fn = fname
        if dest_fn.lower() in used_names:
            stem, suffix = os.path.splitext(fname)
            seq = 1
            while f"{stem}_{seq}{suffix}".lower() in used_names:
                seq += 1
            dest_fn = f"{stem}_{seq}{suffix}"
        used_names.add(dest_fn.lower())
        parse_plans.append((fpath, dest_fn))
    return parse_plans, skipped_files
