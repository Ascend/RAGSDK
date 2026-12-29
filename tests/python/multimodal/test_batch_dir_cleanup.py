"""batch_parse_* 中间目录清理的回归测试。

MinerU 批量解析会为每批创建 `batch_parse_<hex>` 目录存放解压产物与图片资产。
原实现只创建、从不清理，导致：

1. 磁盘持续增长（含解压出的图片）；
2. 异常退出（进程被杀、消费侧超时放弃）留下的残留目录，会让后续批次误判
   文件已解析，从而回退到普通 Loader，图表内容丢失且用户无感知。

修复后：正常流程在批次结束时删除自己的目录；启动时按修改时间清理过期残留。
"""
import ast
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[3]
          / 'jianghuai_app' / 'multimodal_processing.py')


class _SilentLogger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


def _load_cleanup():
    """抽取 _cleanup_stale_batch_dirs、_rmtree_checked 与阈值常量执行。"""
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    nodes = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef)
            and n.name in ('_cleanup_stale_batch_dirs', '_rmtree_checked'))
        or (isinstance(n, ast.Assign)
            and getattr(n.targets[0], 'id', '') == '_STALE_BATCH_DIR_SECONDS')
    ]
    assert len(nodes) == 3, f'未找到目标定义: {[getattr(n, "name", "?") for n in nodes]}'
    namespace = {'os': os, 'time': time, 'shutil': shutil, 'logger': _SilentLogger()}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['_cleanup_stale_batch_dirs'], namespace['_STALE_BATCH_DIR_SECONDS']


def _load_batch_stream_helpers():
    """抽取批次收尾会用到的辅助函数（删除、图片资产持久化）执行。"""
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ('_rmtree_checked', '_persist_batch_image_assets')
    ]
    assert len(nodes) == 2, f'未找到目标定义: {[getattr(n, "name", "?") for n in nodes]}'
    namespace = {
        'os': os, 'shutil': shutil, 'logger': _SilentLogger(),
        'Path': Path, '_BATCH_IMAGE_SUFFIXES': {'.jpg', '.jpeg', '.png', '.gif', '.webp'},
        '__name__': 'jianghuai_app.multimodal_processing',
        '__package__': 'jianghuai_app',
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['_rmtree_checked'], namespace['_persist_batch_image_assets']


class StaleBatchDirCleanupTests(unittest.TestCase):
    def setUp(self):
        self.cleanup, self.threshold = _load_cleanup()
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _make_dir(self, name, age_seconds=0):
        path = os.path.join(self.root, name)
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, 'artifact.md'), 'w', encoding='utf-8') as f:
            f.write('x')
        if age_seconds:
            stamp = time.time() - age_seconds
            os.utime(path, (stamp, stamp))
        return path

    def test_expired_batch_dir_removed(self):
        old = self._make_dir('batch_parse_old00001', self.threshold + 3600)
        self.cleanup(self.root)
        self.assertFalse(os.path.exists(old), '过期 batch 目录应被删除')

    def test_recent_batch_dir_kept(self):
        """正在使用的批次目录不能被误删。"""
        recent = self._make_dir('batch_parse_new00002', 60)
        self.cleanup(self.root)
        self.assertTrue(os.path.exists(recent), '新 batch 目录必须保留')

    def test_non_batch_dir_untouched(self):
        other = self._make_dir('mineru_assets', self.threshold + 3600)
        self.cleanup(self.root)
        self.assertTrue(os.path.exists(other), '非 batch 目录不得删除')

    def test_batch_file_not_dir_ignored(self):
        """同名普通文件不应被当作目录处理。"""
        path = os.path.join(self.root, 'batch_parse_file.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('x')
        stamp = time.time() - self.threshold - 3600
        os.utime(path, (stamp, stamp))
        self.cleanup(self.root)
        self.assertTrue(os.path.exists(path))

    def test_missing_folder_is_noop(self):
        self.cleanup('')
        self.cleanup(os.path.join(self.root, 'not-exists'))

    def test_multiple_expired_dirs_all_removed(self):
        paths = [self._make_dir(f'batch_parse_{i:08x}', self.threshold + 60)
                 for i in range(3)]
        self.cleanup(self.root)
        for path in paths:
            self.assertFalse(os.path.exists(path))

    def test_rmtree_checked_reports_failure(self):
        """删除失败不能被静默吞掉，也不应返回成功。"""
        rmtree_checked, _ = _load_batch_stream_helpers()
        target = self._make_dir('batch_parse_fail0001')
        original_rmtree = shutil.rmtree

        def _boom(path, *a, **k):
            raise OSError('permission denied')

        shutil.rmtree = _boom
        try:
            self.assertFalse(rmtree_checked(target), '删除失败应返回 False')
            self.assertTrue(os.path.exists(target), '删除失败时目录应保留')
        finally:
            shutil.rmtree = original_rmtree
        self.assertTrue(rmtree_checked(target), '正常删除应返回 True')
        self.assertFalse(os.path.exists(target))

    def test_batch_end_removes_dir_only_when_producer_done(self):
        """批次收尾清理必须受 producer_task.done() 门控。"""
        source = SOURCE.read_text(encoding='utf-8')
        tree = ast.parse(source)
        func = next(
            n for n in tree.body
            if isinstance(n, ast.AsyncFunctionDef)
            and n.name == '_process_mineru_batch_to_markdown_stream'
        )
        # 收尾清理位于 finally 块中，且以 producer_task.done() 作为前置条件
        finally_blocks = [n for n in ast.walk(func) if isinstance(n, ast.Try)
                          and n.finalbody]
        self.assertTrue(finally_blocks, '批次收尾清理应放在 try/finally 中')
        cleanup_calls = [
            n for n in ast.walk(func)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == '_rmtree_checked'
        ]
        self.assertTrue(cleanup_calls, '批次结束应调用 _rmtree_checked 清理目录')
        guards = [
            n for n in ast.walk(func)
            if isinstance(n, ast.If)
            and 'producer_task.done()' in ast.unparse(n.test)
        ]
        self.assertTrue(guards, '清理前应以 producer_task.done() 门控')


class BatchImageAssetPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.rmtree_checked, self.persist = _load_batch_stream_helpers()
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_images_persisted_before_batch_dir_removed(self):
        """删除 batch 目录前应把 images/* 复制到 _multimodal_assets，保证引用可解析。"""
        batch_dir = os.path.join(self.root, 'batch_parse_abc12345')
        images_dir = os.path.join(batch_dir, 'task1', 'images')
        os.makedirs(images_dir, exist_ok=True)
        with open(os.path.join(images_dir, 'chart.png'), 'wb') as f:
            f.write(b'png-bytes')

        upload_dir = os.path.join(self.root, 'uploads')
        os.makedirs(upload_dir, exist_ok=True)

        # _persist_batch_image_assets 内部从 upload_utils 读取 upload_file_dir；
        # 用模块替身避免测试环境缺少 loguru 等重依赖。
        import sys
        import types

        fake_pkg = types.ModuleType('jianghuai_app')
        fake_utils = types.ModuleType('jianghuai_app.upload_utils')
        fake_utils.upload_file_dir = upload_dir
        saved_pkg = sys.modules.get('jianghuai_app')
        saved_utils = sys.modules.get('jianghuai_app.upload_utils')
        sys.modules['jianghuai_app'] = fake_pkg
        sys.modules['jianghuai_app.upload_utils'] = fake_utils
        try:
            copied = self.persist(None, os.path.join(batch_dir, 'task1'), batch_dir)
            self.assertEqual(copied, 1)
            persisted = os.path.join(
                upload_dir, '_multimodal_assets', 'batch_parse_abc12345',
                'images', 'chart.png',
            )
            self.assertTrue(os.path.isfile(persisted), '图片应被持久化到 _multimodal_assets')
            self.assertTrue(self.rmtree_checked(batch_dir))
            self.assertFalse(os.path.exists(batch_dir))
            self.assertTrue(os.path.isfile(persisted), '删除 batch 目录后持久化图片仍应存在')
        finally:
            if saved_pkg is None:
                sys.modules.pop('jianghuai_app', None)
            else:
                sys.modules['jianghuai_app'] = saved_pkg
            if saved_utils is None:
                sys.modules.pop('jianghuai_app.upload_utils', None)
            else:
                sys.modules['jianghuai_app.upload_utils'] = saved_utils


if __name__ == '__main__':
    unittest.main()
