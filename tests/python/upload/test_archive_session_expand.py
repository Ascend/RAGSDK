"""压缩包在两阶段（流式会话）上传流程中的展开逻辑测试。

背景：`/upload_file_session` 曾直接拒绝压缩包（"流水线解析暂不支持压缩包"），
但页面文案声明支持 zip/tar/gz/tgz，属于功能缺失。修复后压缩包会被解压并展开为
多个候选文件，与普通文件一同进入「并行解析 → 逐文件确认入库」流程；
包内不受支持的类型（如 .json/.tsv）忽略即可，不应导致整体失败。

本测试不依赖 FastAPI/Streamlit，直接抽取 `_expand_archive_to_candidates` 执行。
"""
import ast
import asyncio
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from typing import Optional
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / 'jianghuai_app' / 'upload_service.py'


def _allocate_unique_name(dest_fn, used_names):
    """与 upload_service._allocate_unique_name 同语义的替身。"""
    candidate = dest_fn
    if candidate.lower() in used_names:
        stem, suffix = os.path.splitext(dest_fn)
        seq = 1
        while f'{stem}_{seq}{suffix}'.lower() in used_names:
            seq += 1
        candidate = f'{stem}_{seq}{suffix}'
    used_names.add(candidate.lower())
    return candidate


def _load_expand_func(upload_dir):
    """抽取 _expand_archive_to_candidates 并注入最小依赖。"""
    sys.path.insert(0, str(SOURCE.parents[1]))
    from jianghuai_app import archive_processing as ap
    from jianghuai_app.upload_utils import UploadError

    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    node = next(n for n in tree.body
                if isinstance(n, ast.AsyncFunctionDef)
                and n.name == '_expand_archive_to_candidates')
    async def _fake_stream(file, dest_path, max_size=None):
        """替身：复刻 _save_upload_file_stream 的流式写入语义。"""
        total = 0
        with open(dest_path, 'wb') as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if max_size is not None and total > max_size:
                    raise ValueError(f'File size exceeds limit ({max_size} bytes)')
                f.write(chunk)
        return total

    namespace = {
        'os': os, 'shutil': shutil, 'uuid': __import__('uuid'), 'Path': Path,
        'List': list, 'Optional': Optional, 'UploadFile': object,
        'logger': __import__('logging').getLogger('test'),
        'UploadError': UploadError,
        'HTTPStatus': __import__('http').HTTPStatus,
        'upload_file_dir': upload_dir,
        'MAX_ARCHIVE_TOTAL_SIZE': ap.MAX_ARCHIVE_TOTAL_SIZE,
        '_recursive_extract': ap._recursive_extract,
        '_plan_archive_parse': ap._plan_archive_parse,
        '_is_archive_file': ap._is_archive_file,
        '_progress_step': lambda *a, **k: None,
        '_save_upload_file_stream': _fake_stream,
        '_allocate_unique_name': _allocate_unique_name,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['_expand_archive_to_candidates']


class FakeUpload:
    """模拟 FastAPI UploadFile：read(size) 分块读取，与真实接口一致。"""

    def __init__(self, path, name):
        self.filename = name
        self.file = open(path, 'rb')
        self.size = os.path.getsize(path)

    async def read(self, size=-1):
        return self.file.read(size)


class ArchiveSessionExpandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.upload_dir = os.path.join(self.tmp, 'uploads')
        os.makedirs(self.upload_dir, exist_ok=True)
        self.expand = _load_expand_func(self.upload_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_zip(self, entries):
        path = os.path.join(self.tmp, 'pkg.zip')
        with zipfile.ZipFile(path, 'w') as z:
            for name, content in entries.items():
                z.writestr(name, content)
        return path

    def _run(self, archive_path, name='pkg.zip'):
        return asyncio.run(self.expand(FakeUpload(archive_path, name), 0))

    def test_supported_files_expanded_and_unsupported_ignored(self):
        """支持类型展开为候选，.json/.tsv 等不支持类型被忽略且不报错。"""
        zip_path = self._make_zip({
            'doc/a.md': '# 标题\n正文内容',
            'doc/b.txt': '纯文本内容',
            'doc/c.json': '{"k": 1}',
            'doc/d.tsv': 'a\tb\n1\t2',
        })
        candidates, skipped, error = self._run(zip_path)

        self.assertIsNone(error)
        names = sorted(c['filename'] for c in candidates)
        self.assertEqual(names, ['a.md', 'b.txt'])
        skipped_names = sorted(s['file'] for s in skipped)
        self.assertEqual(skipped_names, ['c.json', 'd.tsv'])
        for c in candidates:
            self.assertTrue(os.path.exists(c['file_path']), '候选文件必须已落盘')
            self.assertEqual(c['from_archive'], 'pkg.zip')

    def test_nested_directories_are_flattened(self):
        """多级目录下的文件都能被收集，不因目录层级丢失。"""
        zip_path = self._make_zip({
            'l1/l2/l3/deep.md': '# deep',
            'l1/top.txt': 'top',
        })
        candidates, _skipped, error = self._run(zip_path)
        self.assertIsNone(error)
        self.assertEqual(sorted(c['filename'] for c in candidates), ['deep.md', 'top.txt'])

    def test_duplicate_content_deduplicated(self):
        """同内容文件只保留一份，避免重复入库。"""
        zip_path = self._make_zip({
            'x/same.md': '相同内容',
            'y/same_copy.md': '相同内容',
        })
        candidates, skipped, error = self._run(zip_path)
        self.assertIsNone(error)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(len(skipped), 1)

    def test_same_name_different_content_renamed(self):
        """同名不同内容文件追加序号，避免并行写盘互相覆盖。"""
        zip_path = self._make_zip({
            'a/report.md': '内容A',
            'b/report.md': '内容B',
        })
        candidates, _skipped, error = self._run(zip_path)
        self.assertIsNone(error)
        names = sorted(c['filename'] for c in candidates)
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2, '同名文件必须被重命名区分')

    def test_archive_without_supported_files_returns_error(self):
        """包内全是 unsupported 类型时返回明确错误，而不是静默成功。"""
        zip_path = self._make_zip({'only.json': '{}', 'only.tsv': 'a\tb'})
        candidates, skipped, error = self._run(zip_path)
        self.assertEqual(candidates, [])
        self.assertEqual(len(skipped), 2)
        self.assertIsNotNone(error)
        self.assertIn('无可支持的文件', error)

    def test_nested_archive_expanded(self):
        """嵌套压缩包会被递归解压，内层支持类型同样入库。"""
        inner = os.path.join(self.tmp, 'inner.zip')
        with zipfile.ZipFile(inner, 'w') as z:
            z.writestr('inner.md', '# 内层文档')
        outer = os.path.join(self.tmp, 'outer.zip')
        with zipfile.ZipFile(outer, 'w') as z:
            z.write(inner, 'inner.zip')
            z.writestr('outer.txt', '外层文本')

        candidates, _skipped, error = self._run(outer)
        self.assertIsNone(error)
        names = sorted(c['filename'] for c in candidates)
        self.assertIn('inner.md', names)
        self.assertIn('outer.txt', names)

    def test_temp_dir_cleaned_up(self):
        """临时解压目录必须清理，避免磁盘残留。"""
        zip_path = self._make_zip({'a.md': '# a'})
        self._run(zip_path)
        temp_root = os.path.join(self.upload_dir, '_temp_archive')
        leftovers = os.listdir(temp_root) if os.path.isdir(temp_root) else []
        self.assertEqual(leftovers, [], '临时解压目录应被清理')

    def test_gz_single_file_keeps_original_name(self):
        """`.gz` 单文件解压后必须保留原始文件名与扩展名。

        回归场景：若把压缩包统一存成 `archive.gz`，解压产物会变成没有扩展名的
        `archive`，后续扩展名校验必然失败，用户看到「不支持的文件类型」。
        """
        import gzip
        gz_path = os.path.join(self.tmp, 'notes.md.gz')
        with gzip.open(gz_path, 'wb') as f:
            f.write('# gzip 内文档'.encode('utf-8'))

        candidates, _skipped, error = self._run(gz_path, 'notes.md.gz')
        self.assertIsNone(error, f'解压失败: {error}')
        names = [c['filename'] for c in candidates]
        self.assertEqual(names, ['notes.md'],
                         f'应保留原始文件名 notes.md，实际 {names}')

    def test_archive_name_with_path_is_sanitized(self):
        """压缩包文件名含路径分隔符时只取 basename，不能逃出临时目录。"""
        zip_path = self._make_zip({'a.md': '# a'})
        # 模拟客户端传入带路径的文件名
        upload = FakeUpload(zip_path, '../../evil/pkg.zip')
        candidates, _skipped, error = asyncio.run(
            self.expand(upload, 0))
        self.assertIsNone(error, f'解压失败: {error}')
        self.assertEqual(len(candidates), 1)

    def test_index_is_globally_unique(self):
        """展开后的候选序号必须全局唯一，避免与同批普通文件撞号。"""
        zip_path = self._make_zip({'a.md': '# a', 'b.txt': 'b'})
        candidates, _skipped, error = self._run(zip_path)
        self.assertIsNone(error)
        indexes = [c['index'] for c in candidates]
        self.assertEqual(len(indexes), len(set(indexes)), f'序号重复: {indexes}')

    def test_stream_write_avoids_full_read(self):
        """压缩包应流式写盘，不能一次性 read() 整个文件。"""
        zip_path = self._make_zip({'a.md': '# a'})

        class ChunkedUpload(FakeUpload):
            def __init__(self, path, name):
                super().__init__(path, name)
                self.read_sizes = []

            async def read(self, size=-1):
                self.read_sizes.append(size)
                return self.file.read(size)

        upload = ChunkedUpload(zip_path, 'pkg.zip')
        asyncio.run(self.expand(upload, 0))
        self.assertTrue(all(s > 0 for s in upload.read_sizes),
                        f'应以固定块大小读取，实际: {upload.read_sizes}')

    def test_candidates_include_upload_index(self):
        """展开候选应与普通候选一致包含 _upload_index 字段。"""
        zip_path = self._make_zip({'a.md': '# a', 'b.txt': 'b'})
        candidates, _skipped, error = self._run(zip_path)
        self.assertIsNone(error)
        for c in candidates:
            self.assertIn('_upload_index', c)
            self.assertEqual(c['_upload_index'], c['index'])

    def test_reserved_names_avoid_overwrite(self):
        """跨压缩包/与普通文件同名时，后写入应改名避让而非覆盖。"""
        zip_path = self._make_zip({'a.md': '# from zip'})
        upload = FakeUpload(zip_path, 'pkg.zip')
        candidates, _skipped, error = asyncio.run(
            self.expand(upload, 0, reserved_names={'a.md'}))
        self.assertIsNone(error)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]['filename'], 'a_1.md')

    def test_two_archives_same_name_not_overwritten(self):
        """同批两个压缩包含同名文件时，第二个应改名，不覆盖第一个内容。"""
        zip1 = self._make_zip({'a.md': '# first'})
        zip2 = os.path.join(self.tmp, 'pkg2.zip')
        with zipfile.ZipFile(zip2, 'w') as z:
            z.writestr('a.md', '# second')
        c1, _s1, e1 = asyncio.run(self.expand(FakeUpload(zip1, 'pkg1.zip'), 0))
        self.assertIsNone(e1)
        reserved = {os.path.basename(c['filename']).lower() for c in c1}
        c2, _s2, e2 = asyncio.run(
            self.expand(FakeUpload(zip2, 'pkg2.zip'), len(c1), reserved_names=reserved))
        self.assertIsNone(e2)
        self.assertEqual(c2[0]['filename'], 'a_1.md')
        self.assertNotEqual(c1[0]['file_path'], c2[0]['file_path'])
        with open(c1[0]['file_path'], encoding='utf-8') as f:
            self.assertEqual(f.read(), '# first')
        with open(c2[0]['file_path'], encoding='utf-8') as f:
            self.assertEqual(f.read(), '# second')


if __name__ == '__main__':
    unittest.main()
