"""路径穿越防护回归用例（issue #144）。

覆盖四类写入点的判定逻辑：
1. `resolve_under()` —— 上传目录归属；
2. `_is_safe_member_path()` / 链接成员过滤 —— 压缩包成员；
3. `_validate_graph_name()` / `_graph_snapshot_path()` —— 图谱名拼接；
4. 合法输入不被误伤（文件夹上传、中文名、含空格名）。

Run with pytest; no service, model, or database is required.
"""
import importlib.util
import os
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]


def load_module(monkeypatch, name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def upload_utils(monkeypatch):
    """加载 upload_utils，避开 jianghuai_app 包的其余依赖。"""
    package = types.ModuleType('jianghuai_app')
    package.__path__ = [str(ROOT / 'jianghuai_app')]
    monkeypatch.setitem(sys.modules, 'jianghuai_app', package)
    module = load_module(monkeypatch, 'jianghuai_app.upload_utils',
                         'jianghuai_app/upload_utils.py')
    monkeypatch.setattr(package, 'upload_utils', module, raising=False)
    return module


@pytest.fixture
def archive_module(monkeypatch, upload_utils):
    return load_module(monkeypatch, 'jianghuai_app.archive_processing',
                       'jianghuai_app/archive_processing.py')


# ---------------------------------------------------------------- resolve_under

@pytest.mark.parametrize('name', [
    '../evil.txt',
    '../../evil.txt',
    'sub/../../evil.txt',
    '/etc/passwd',
])
def test_resolve_under_rejects_traversal(upload_utils, tmp_path, name):
    with pytest.raises(upload_utils.UploadError):
        upload_utils.resolve_under(tmp_path, name)


def test_resolve_under_backslash_is_platform_dependent(upload_utils, tmp_path):
    """反斜杠不是 POSIX 分隔符，行为随平台变化，不能写成通用穿越用例。

    Windows 上 `\\` 是分隔符，`..\\evil.txt` 构成穿越，应拒绝；
    POSIX 上 `\\` 只是普通字符，整串是一个合法文件名，不构成穿越。
    两种结果都不越界，用例按平台分别断言，避开 Linux CI 上的假失败。
    """
    name = '..\\evil.txt'
    if os.name == 'nt':
        with pytest.raises(upload_utils.UploadError):
            upload_utils.resolve_under(tmp_path, name)
    else:
        resolved = upload_utils.resolve_under(tmp_path, name)
        assert resolved.is_relative_to(tmp_path.resolve())
        assert resolved.name == '..\\evil.txt'


def test_resolve_under_rejects_sibling_prefix_bypass(upload_utils, tmp_path):
    """上传根为 <tmp>/files 时，<tmp>/files_evil 必须被拒绝。

    这是原实现 `startswith(upload_dir_abs)` 的核心缺陷。
    """
    upload_root = tmp_path / 'files'
    upload_root.mkdir()
    with pytest.raises(upload_utils.UploadError):
        upload_utils.resolve_under(upload_root, '../files_evil/x.txt')


def test_resolve_under_rejects_symlink_escape(upload_utils, tmp_path):
    """目录内符号链接指向目录外时必须拒绝。

    `abspath(normpath())` 不解析链接，会放行；`resolve()` 能识别真实位置。
    """
    upload_root = tmp_path / 'files'
    upload_root.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    link = upload_root / 'link'
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('当前平台不支持创建符号链接')
    with pytest.raises(upload_utils.UploadError):
        upload_utils.resolve_under(upload_root, 'link/evil.txt')


@pytest.mark.parametrize('name', [
    'plain.txt',
    'subdir/file.txt',
    '中文文件.md',
    'with space.txt',
    'a.b.c.md',
])
def test_resolve_under_accepts_legitimate_names(upload_utils, tmp_path, name):
    resolved = upload_utils.resolve_under(tmp_path, name)
    assert resolved.is_relative_to(tmp_path.resolve())


def test_resolve_under_rejects_empty_and_nul(upload_utils, tmp_path):
    for name in ('', 'a\x00b.txt', None, 123):
        with pytest.raises(upload_utils.UploadError):
            upload_utils.resolve_under(tmp_path, name)


# --------------------------------------------------------- archive member checks

def test_safe_member_rejects_traversal(archive_module, tmp_path):
    for name in ('../evil.txt', '../../evil.txt', '/etc/passwd'):
        assert archive_module._is_safe_member_path(name, str(tmp_path)) is False


def test_safe_member_rejects_sibling_prefix(archive_module, tmp_path):
    """解压目录为 <tmp>/dest 时，<tmp>/dest_evil 必须被拒绝。"""
    dest = tmp_path / 'dest'
    dest.mkdir()
    assert archive_module._is_safe_member_path('../dest_evil/x', str(dest)) is False


def test_safe_member_accepts_legitimate(archive_module, tmp_path):
    dest = tmp_path / 'dest'
    dest.mkdir()
    for name in ('a.txt', 'sub/b.md', '中文/文件.png'):
        assert archive_module._is_safe_member_path(name, str(dest)) is True


def test_tar_symlink_member_is_skipped(archive_module, tmp_path):
    """tar 符号链接成员不得被解压，后续以它为前缀的成员也不得落地。"""
    outside = tmp_path / 'outside'
    outside.mkdir()
    archive = tmp_path / 'evil.tar'
    payload = b'pwned'
    with tarfile.open(archive, 'w') as tf:
        link = tarfile.TarInfo('link')
        link.type = tarfile.SYMTYPE
        link.linkname = str(outside)
        tf.addfile(link)
        # 名字完全正常，只是以符号链接为前缀
        victim = tarfile.TarInfo('link/evil.txt')
        victim.size = len(payload)
        import io
        tf.addfile(victim, io.BytesIO(payload))

    dest = tmp_path / 'dest'
    dest.mkdir()
    archive_module._safe_extract_tar(str(archive), str(dest))

    assert not (outside / 'evil.txt').exists(), '符号链接逃逸未被阻止'


def test_tar_hardlink_member_is_skipped(archive_module, tmp_path):
    """硬链接成员同样要被拒绝。"""
    archive = tmp_path / 'hard.tar'
    with tarfile.open(archive, 'w') as tf:
        link = tarfile.TarInfo('hardlink')
        link.type = tarfile.LNKTYPE
        link.linkname = '/etc/passwd'
        tf.addfile(link)

    dest = tmp_path / 'dest'
    dest.mkdir()
    archive_module._safe_extract_tar(str(archive), str(dest))

    assert not (dest / 'hardlink').exists()


def test_zip_symlink_entry_is_skipped(archive_module, tmp_path):
    """zip 符号链接条目（external_attr 模式位）必须被拒绝。

    链接条目跳过后，同名的普通成员会被当成普通文件解压——此时它落在解压
    目录内，不构成逃逸。关键断言是"链接本身未被创建"。
    """
    archive = tmp_path / 'evil.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        info = zipfile.ZipInfo('link')
        info.external_attr = (0o120777 << 16)  # S_IFLNK
        zf.writestr(info, '/etc/passwd')

    dest = tmp_path / 'dest'
    dest.mkdir()
    archive_module._safe_extract_zip(str(archive), str(dest))

    assert not (dest / 'link').exists(), '符号链接条目未被阻止'
    assert not (dest / 'link').is_symlink()


def test_zip_traversal_member_is_skipped(archive_module, tmp_path):
    archive = tmp_path / 'trav.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('../evil.txt', 'pwned')

    dest = tmp_path / 'dest'
    dest.mkdir()
    archive_module._safe_extract_zip(str(archive), str(dest))

    assert not (tmp_path / 'evil.txt').exists()


def test_archive_legitimate_content_still_extracts(archive_module, tmp_path):
    """正常压缩包不受影响（含子目录与中文名）。"""
    archive = tmp_path / 'ok.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr('a.txt', 'hello')
        zf.writestr('sub/中文.md', '# 标题')

    dest = tmp_path / 'dest'
    dest.mkdir()
    archive_module._safe_extract_zip(str(archive), str(dest))

    assert (dest / 'a.txt').read_text(encoding='utf-8') == 'hello'
    assert (dest / 'sub' / '中文.md').exists()


def test_plain_gzip_keeps_inner_extension(archive_module, tmp_path):
    """单文件 .gz 必须解出带原扩展名的内层文件。

    回归：落盘名若被改成固定名（如 `upload.gz`），.gz 兜底分支会用
    `Path(archive_path).stem` 解出无扩展名的 `upload`，随后被上传白名单
    当作非法类型跳过，导致静默丢数据。
    """
    import gzip

    archive = tmp_path / 'report.txt.gz'
    with gzip.open(archive, 'wb') as gz:
        gz.write(b'hello gzip')

    dest = tmp_path / 'dest'
    dest.mkdir()
    archive_module._recursive_extract(str(archive), str(dest), 0)

    inner = dest / 'report.txt'
    assert inner.exists(), f'内层文件名错了，实际：{sorted(p.name for p in dest.iterdir())}'
    assert inner.read_bytes() == b'hello gzip'


def test_archive_temp_name_preserves_basename(upload_utils, tmp_path, monkeypatch):
    """_archive_temp_path 必须保留原 basename 且不越出临时目录。

    临时目录用 uuid，但文件名要保留 `report.txt.gz`，否则 .gz 兜底分支会
    用 `Path(archive_path).stem` 解出无扩展名的 `upload` 并被白名单跳过。
    """
    monkeypatch.setattr(upload_utils, 'upload_file_dir', str(tmp_path / 'files'))
    temp_root = os.path.abspath(os.path.join(str(tmp_path / 'files'), '_temp_archive'))

    temp_dir, archive_path = upload_utils._archive_temp_path('report.txt.gz')
    assert os.path.basename(archive_path) == 'report.txt.gz'
    assert os.path.dirname(archive_path) == os.path.abspath(temp_dir)
    assert os.path.dirname(os.path.abspath(temp_dir)) == temp_root

    # 客户端带路径的名字只取 basename，不越出临时目录
    _, safe_path = upload_utils._archive_temp_path('../../escape.zip')
    assert os.path.basename(safe_path) == 'escape.zip'
    assert os.path.dirname(safe_path).startswith(temp_root + os.sep)

    # 绝对路径同样收敛到临时目录内
    _, abs_path = upload_utils._archive_temp_path('/tmp/abs.zip')
    assert os.path.basename(abs_path) == 'abs.zip'
    assert os.path.dirname(abs_path).startswith(temp_root + os.sep)

    # 不在白名单的扩展名被拒
    with pytest.raises(upload_utils.UploadError):
        upload_utils._archive_temp_path('evil.exe')


def test_archive_temp_rejects_nul_before_creating_temp_dir(upload_utils, tmp_path, monkeypatch):
    """非法 basename 必须在建目录前被拒，不能留下临时目录。"""
    monkeypatch.setattr(upload_utils, 'upload_file_dir', str(tmp_path / 'files'))
    with pytest.raises(upload_utils.UploadError):
        upload_utils._archive_temp_path('evil\x00.zip')
    assert not (tmp_path / 'files' / '_temp_archive').exists()


def test_extract_archive_rejects_bad_name_and_closes_file(
        upload_utils, tmp_path, monkeypatch):
    """_archive_temp_path 异常必须被 _extract_archive 捕获并关闭上传文件。"""
    import asyncio
    import io
    from fastapi import UploadFile

    upload_service = load_module(
        monkeypatch, 'jianghuai_app.upload_service',
        'jianghuai_app/upload_service.py')
    monkeypatch.setattr(upload_utils, 'upload_file_dir', str(tmp_path / 'files'))
    upload = UploadFile(file=io.BytesIO(b'not an archive'), filename='evil\x00.zip')

    results, pending = asyncio.run(upload_service._extract_archive(upload, 'kb'))

    assert pending == []
    assert len(results) == 1
    assert results[0]['error_info']
    assert upload.file.closed
    assert not (tmp_path / 'files' / '_temp_archive').exists()


# -------------------------------------------------------------- graph name guard

@pytest.fixture
def graph_module(monkeypatch, upload_utils):
    """只取 graph_management 里的纯函数，其余依赖整体打桩。"""
    for name in ('mx_rag', 'mx_rag.graphrag', 'mx_rag.graphrag.graphs',
                 'mx_rag.utils'):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__path__ = []
            monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setitem(sys.modules, 'mx_rag.graphrag.graphs.networkx_graph',
                        types.SimpleNamespace(NetworkxGraph=object))
    monkeypatch.setitem(sys.modules, 'mx_rag.utils.common',
                        types.SimpleNamespace(read_graph_file=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, 'mx_rag.utils',
                        types.SimpleNamespace(Lang=object))
    monkeypatch.setitem(sys.modules, 'jianghuai_app.pipelines',
                        types.SimpleNamespace(get_pipeline=lambda *a: None,
                                              remove_pipeline_cache=lambda *a: None))
    monkeypatch.setitem(sys.modules, 'jianghuai_app.resources',
                        types.SimpleNamespace(get_knowledge_db=lambda: None,
                                              get_knowledge_store=lambda: None))
    monkeypatch.setitem(sys.modules, 'jianghuai_app.subgraphs', types.SimpleNamespace(
        _match_file_in_relations=lambda *a: False,
        _remove_file_from_graph=lambda *a: 0,
        _remove_file_from_merged_graph=lambda *a: (0, 0),
        _resolve_safe_name=lambda *a: None,
        _safe_filename=lambda v: v,
    ))
    return load_module(monkeypatch, 'jianghuai_app.routes.graph_management',
                       'jianghuai_app/routes/graph_management.py')


@pytest.mark.parametrize('name', ['..', '../evil', '../../tmp/x', 'a/b', 'a\\b', '', 'x' * 129])
def test_graph_name_rejects_invalid(graph_module, name):
    with pytest.raises(ValueError):
        graph_module._validate_graph_name(name)


@pytest.mark.parametrize('name', [
    'merged_graph', 'kb-1', 'v26.3.0', 'a_b.c',
    # 历史数据里 `document_name` 可能是中文或带空格（list_merged_graphs 原样回传），
    # 收紧会让这些图谱无法删除。
    '测试图谱', '江淮_知识图谱.v2', '历史 图谱',
])
def test_graph_name_accepts_valid(graph_module, name):
    assert graph_module._validate_graph_name(name) == name


def test_graph_snapshot_path_stays_inside_subgraphs(graph_module, tmp_path):
    """快照路径必须落在 subgraphs 目录内。"""
    pipeline = types.SimpleNamespace(work_dir=str(tmp_path), graph_name='kb')
    path = graph_module._graph_snapshot_path(pipeline, 'merged_graph')
    assert Path(path).resolve().is_relative_to((tmp_path / 'subgraphs').resolve())
    assert path.endswith('merged_graph_subgraph.json')


def test_graph_snapshot_path_creates_no_directory(graph_module, tmp_path):
    """校验阶段不得产生任何目录：400 路径要求零副作用。"""
    pipeline = types.SimpleNamespace(work_dir=str(tmp_path), graph_name='kb')
    graph_module._graph_snapshot_path(pipeline, 'merged_graph')
    assert not (tmp_path / 'subgraphs').exists(), '校验阶段不应创建目录'


def test_graph_snapshot_path_blocks_escape(graph_module, tmp_path):
    """即使校验被绕过，路径归属检查仍要拦下越界。"""
    pipeline = types.SimpleNamespace(work_dir=str(tmp_path), graph_name='kb')
    with pytest.raises(ValueError):
        graph_module._graph_snapshot_path(pipeline, '../../escape')
