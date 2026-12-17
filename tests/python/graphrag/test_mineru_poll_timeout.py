"""MinerU 任务级超时回归用例。

覆盖 issue #141：任务停在 running 时轮询循环永不退出，以及批量路径上层
result_queue.get() 无超时导致整批上传挂死。

Run with pytest; no model, vector database, or live MinerU is required.
"""
import asyncio
import importlib.util
import io
import sys
import threading
import time
import types
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[3]


def load_module(monkeypatch, name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def load_app_module(monkeypatch):
    """加载 jianghuai_app.multimodal_processing，避开其重型依赖。

    该模块顶部 import 了 mx_rag.graphrag.multimodal、runtime（会拉 streamlit）
    与 upload_utils。本用例只需 _consumer_timeout，因此把这三项换成替身。
    """
    stubs = {
        'mx_rag.graphrag.multimodal': types.SimpleNamespace(MultimodalConfig=object),
        'jianghuai_app': types.ModuleType('jianghuai_app'),
        'jianghuai_app.runtime': types.SimpleNamespace(
            _config_manager=types.SimpleNamespace(get_multimodal_config=lambda: {}),
            _log_config_if_changed=lambda *a, **k: None,
        ),
        'jianghuai_app.upload_utils': types.SimpleNamespace(
            IMAGE_EXTENSIONS={'.jpg', '.jpeg', '.png'},
            MINERU_BATCH_EXTENSIONS={'.pdf', '.pptx', '.docx', '.xls', '.xlsx'},
            _is_audio_file=lambda path: False,
        ),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    package = sys.modules['jianghuai_app']
    package.__path__ = [str(ROOT / 'jianghuai_app')]
    spec = importlib.util.spec_from_file_location(
        'jianghuai_app.multimodal_processing', ROOT / 'jianghuai_app/multimodal_processing.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'jianghuai_app.multimodal_processing', module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def parser_modules(monkeypatch):
    """加载真实的 multimodal_config 与 parser，避开 GraphRAG 的 eager import。"""
    for name in ('mx_rag.graphrag', 'mx_rag.graphrag.multimodal'):
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / name.replace('.', '/'))]
        monkeypatch.setitem(sys.modules, name, package)
    config = load_module(monkeypatch, 'mx_rag.graphrag.multimodal.multimodal_config',
                         'mx_rag/graphrag/multimodal/multimodal_config.py')
    # SecDirCheck 要求 POSIX 绝对路径（以 "/" 开头），Windows 下无法构造
    # MultimodalConfig。本用例只关心轮询超时，目录安全检查不在范围内。
    config.SecDirCheck = lambda *args, **kwargs: types.SimpleNamespace(check=lambda: None)
    # parser 依赖 MineruResultStore，用轻量替身避免引入 utils 的其余依赖
    results = types.ModuleType('mx_rag.utils.mineru_results')

    class _Store:
        def __init__(self, *args, **kwargs):
            pass

        def save(self, content, input_file, server, task_id):
            return 'record', str(ROOT / 'unused.zip')

        def finish(self, *args, **kwargs):
            pass

    results.MineruResultStore = _Store
    monkeypatch.setitem(sys.modules, 'mx_rag.utils.mineru_results', results)
    parser = load_module(monkeypatch, 'mx_rag.graphrag.multimodal.parser',
                         'mx_rag/graphrag/multimodal/parser.py')
    return config, parser


@pytest.fixture
def fake_clock(monkeypatch, parser_modules):
    """把 parser 模块内的 time 换成假时钟：sleep 不真睡，monotonic 每次调用前进 1s。

    这样超时用例可以在毫秒级跑完，也不依赖真实等待。
    """
    _, parser_module = parser_modules
    state = {'now': 0.0}

    def _monotonic():
        state['now'] += 1.0
        return state['now']

    fake_time = types.SimpleNamespace(
        monotonic=_monotonic,
        sleep=lambda seconds: None,
        time=lambda: 1_700_000_000.0 + state['now'],
    )
    monkeypatch.setattr(parser_module, 'time', fake_time)
    return state


def make_config(config_module, tmp_path, **overrides):
    params = dict(
        parser_server='http://mineru',
        vlm_servers=[['http://vlm']],
        vlm_model_name='test',
        output_folder=str(tmp_path / 'out'),
        mineru_zip_dir=str(tmp_path / 'archives'),
        save_mineru_zip=False,
    )
    params.update(overrides)
    return config_module.MultimodalConfig(**params)


def zip_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('样例.md', b'original content')
    return buffer.getvalue()


def stub_requests(monkeypatch, parser_module, task_status):
    """按文件名分配独立 task_id，状态由 task_status(task_id) 决定。

    task_status 返回 'completed' 时给出可解压的 ZIP。

    task_id 由上传文件名派生而不是提交序号：worker 是并发提交的，按序号
    分配会因提交顺序不确定而产生偶发失败。
    同时一律走 monkeypatch.setattr：parser_module.requests 就是全局 requests
    模块，直接赋值会永久污染同 session 内的其它用例。
    """
    def _post(url, **kwargs):
        files = kwargs.get('files') or {}
        raw = files.get('files', ('', None))[0]
        resp = Mock()
        resp.json.return_value = {'task_id': f'task-{Path(raw).name}'}
        return resp

    download = Mock(content=zip_bytes())

    def _get(url, **kwargs):
        if url.endswith('/result'):
            return download
        task_id = url.rsplit('/', 1)[-1]
        if not task_id.startswith('task-'):
            raise AssertionError(f'unexpected poll url: {url}')
        resp = Mock()
        resp.json.return_value = {'status': task_status(task_id)}
        return resp

    monkeypatch.setattr(parser_module.requests, 'post', Mock(side_effect=_post))
    monkeypatch.setattr(parser_module.requests, 'get', Mock(side_effect=_get))


def test_max_wait_default_and_validation(parser_modules, tmp_path):
    config_module, _ = parser_modules
    assert config_module.MultimodalConfig(
        parser_server='http://mineru', vlm_servers=[['http://vlm']],
        vlm_model_name='test', output_folder=str(tmp_path / 'out'),
    ).max_wait == 1800
    for bad in (0, -1, 86401, True, 1.5, '900'):
        with pytest.raises(ValueError):
            make_config(config_module, tmp_path, max_wait=bad)


def test_poll_exceeding_max_wait_returns_error(parser_modules, fake_clock, tmp_path, monkeypatch):
    """任务始终 running 时，超时后返回 error 而不是挂起。"""
    config_module, parser_module = parser_modules
    config = make_config(config_module, tmp_path, max_wait=10)
    source = tmp_path / '样例.pdf'
    source.write_bytes(b'pdf')
    stub_requests(monkeypatch, parser_module, lambda task_id: 'running')

    result = list(parser_module.DocumentParser(config).parse_stream([str(source)]))[0]

    assert 'timed out' in result['error']
    assert 'last_status=running' in result['error']
    assert result['md_file'] == ''


def test_poll_completes_before_deadline(parser_modules, fake_clock, tmp_path, monkeypatch):
    """正常完成路径不受 deadline 影响。"""
    config_module, parser_module = parser_modules
    config = make_config(config_module, tmp_path, max_wait=600)
    source = tmp_path / '样例.pdf'
    source.write_bytes(b'pdf')
    stub_requests(monkeypatch, parser_module, lambda task_id: 'completed')

    result = list(parser_module.DocumentParser(config).parse_stream([str(source)]))[0]

    assert result['error'] == ''
    assert Path(result['md_file']).read_bytes() == b'original content'


def test_failed_status_still_reported(parser_modules, fake_clock, tmp_path, monkeypatch):
    """failed 分支仍优先于超时判断。"""
    config_module, parser_module = parser_modules
    config = make_config(config_module, tmp_path, max_wait=600)
    source = tmp_path / '样例.pdf'
    source.write_bytes(b'pdf')

    monkeypatch.setattr(
        parser_module.requests, 'post',
        Mock(return_value=Mock(json=Mock(return_value={'task_id': 'task-1'}))))
    monkeypatch.setattr(
        parser_module.requests, 'get',
        Mock(return_value=Mock(json=Mock(return_value={'status': 'failed', 'error': 'boom'}))))

    result = list(parser_module.DocumentParser(config).parse_stream([str(source)]))[0]

    assert result['error'] == 'boom'


def test_batch_isolates_timed_out_file(parser_modules, fake_clock, tmp_path, monkeypatch):
    """批内单个文件超时不影响另一个文件的正常返回。"""
    config_module, parser_module = parser_modules
    config = make_config(config_module, tmp_path, max_wait=600)
    stuck = tmp_path / 'stuck.pdf'
    stuck.write_bytes(b'pdf')
    ok = tmp_path / 'ok.pdf'
    ok.write_bytes(b'pdf')
    # 按文件名区分：stuck 永远 running，ok 正常完成。不依赖并发提交顺序。
    stub_requests(
        monkeypatch, parser_module,
        lambda task_id: 'running' if task_id.endswith('stuck.pdf') else 'completed',
    )

    results = list(parser_module.DocumentParser(config).parse_stream([str(stuck), str(ok)]))
    by_input = {item['input_file']: item for item in results}

    assert len(results) == 2
    assert 'timed out' in by_input[str(stuck)]['error']
    assert by_input[str(ok)]['error'] == ''
    assert Path(by_input[str(ok)]['md_file']).read_bytes() == b'original content'


def test_batch_stalled_worker_does_not_block(parser_modules, fake_clock, tmp_path, monkeypatch):
    """worker 在 _parse_one_file 之外终止（不 put 结果）时，批量循环仍能收敛。"""
    config_module, parser_module = parser_modules
    config = make_config(config_module, tmp_path, max_wait=600)
    source = tmp_path / '样例.pdf'
    source.write_bytes(b'pdf')

    parser_instance = parser_module.DocumentParser(config)
    # 模拟 worker 直接退出：既不做解析，也不投递结果
    monkeypatch.setattr(parser_instance, '_server_inference', lambda *args, **kwargs: None)
    monkeypatch.setattr(parser_module.DocumentParser, '_QUEUE_POLL_SECONDS', 0.01)

    results = list(parser_instance.parse_stream([str(source)]))

    assert len(results) == 1
    assert 'worker terminated' in results[0]['error']


def test_config_manager_defaults_and_validation(parser_modules, tmp_path, monkeypatch):
    """max_wait 有默认值，且保存越界值时被拒绝。"""
    module = load_module(monkeypatch, 'mineru_timeout_config_manager',
                         'mx_rag/graphrag/config_manager.py')
    manager = module.ConfigManager(str(tmp_path))
    assert manager.get_multimodal_config()['max_wait'] == 1800

    config = manager.get_multimodal_config()
    manager.save_runtime_config('multimodal', {**config, 'max_wait': 1200})
    assert module.ConfigManager(str(tmp_path)).get_multimodal_config()['max_wait'] == 1200

    for bad in (0, -1, 86401, True, 1.5, '900'):
        with pytest.raises(ValueError):
            manager.save_runtime_config('multimodal', {**config, 'max_wait': bad})


def test_consumer_timeout_covers_full_pipeline(parser_modules, tmp_path, monkeypatch):
    """消费侧预算必须覆盖提交/轮询/下载/caption 四段，而非 max_wait+60。"""
    app_module = load_app_module(monkeypatch)
    config_module, _ = parser_modules
    config = config_module.MultimodalConfig(
        parser_server='http://mineru', vlm_servers=[['http://vlm']],
        vlm_model_name='test', output_folder=str(tmp_path / 'out'),
        timeout=300, max_wait=1800,
    )
    timeout = app_module._consumer_timeout(config, 1)
    # 必须把 3 次 timeout 量级的 HTTP 往返和 caption 预算都包含在内
    assert timeout >= config.max_wait + config.timeout * 3


def test_consumer_timeout_scales_with_batch(parser_modules, tmp_path, monkeypatch):
    """同一配置下，文件越多 caption 预算越大。"""
    app_module = load_app_module(monkeypatch)
    config_module, _ = parser_modules
    config = config_module.MultimodalConfig(
        parser_server='http://mineru', vlm_servers=[['http://vlm']],
        vlm_model_name='test', output_folder=str(tmp_path / 'out'),
    )
    assert app_module._consumer_timeout(config, 20) > app_module._consumer_timeout(config, 1)


def test_batch_keeps_result_delivered_during_poll_race(parser_modules, tmp_path, monkeypatch):
    """get 超时后队列中已有结果时，必须先取结果而不是判定 worker 异常终止。

    回归 TOCTOU：若先排空再查 futures.done()，worker 可能在两步之间完成 put，
    已完成结果会被丢弃并误报 "worker terminated"。
    """
    config_module, parser_module = parser_modules
    config = make_config(config_module, tmp_path, max_wait=600)
    source = tmp_path / '样例.pdf'
    source.write_bytes(b'pdf')

    parser_instance = parser_module.DocumentParser(config)
    monkeypatch.setattr(parser_module.DocumentParser, '_QUEUE_POLL_SECONDS', 0.01)

    ok_result = {
        'input_file': str(source), 'server': 'http://mineru', 'task_id': 'task-1',
        'md_file': str(tmp_path / '样例.md'), 'output_dir': '', 'error': '',
        'zip_file': '', 'zip_record_id': '',
    }

    def delayed_worker(server, work_queue, pbar, lock, result_queue):
        # 故意晚于第一次 get 超时才投递（超过 _QUEUE_POLL_SECONDS），
        # 模拟“超时瞬间结果刚到”的竞态。
        work_queue.get_nowait()
        time.sleep(0.05)
        result_queue.put(ok_result)
        with lock:
            pbar.update(1)
        work_queue.task_done()

    monkeypatch.setattr(parser_instance, '_server_inference', delayed_worker)

    results = list(parser_instance.parse_stream([str(source)]))

    assert len(results) == 1
    assert results[0]['error'] == ''
    assert results[0]['md_file'] == ok_result['md_file']


async def _drain(agen):
    """把异步生成器收集成列表，便于在同步用例中断言。"""
    items = []
    async for item in agen:
        items.append(item)
    return items


def test_stalled_branch_does_not_wait_second_full_budget(parser_modules, tmp_path, monkeypatch):
    """stalled 分支收尾 producer 时不得再消耗一份完整预算。

    回归评审意见：原实现在 stalled 之后又
    `await wait_for(producer_task, timeout=per_item_timeout)`，让失败响应
    成倍延迟（默认配置下约 2×，从约 50 分钟变成约 100 分钟）。

    这里把单份预算设为 1s、收尾窗口设为 0.05s，并让 producer 永不完成：
    修复后总耗时应接近 1s；若回退成"再等一份完整预算"，耗时会到约 2s。
    producer 用纯协程替身而不是 to_thread，避免真实线程在
    asyncio.run 收尾时被 join 造成用例挂起。
    """
    config_module, _ = parser_modules
    app_module = load_app_module(monkeypatch)
    config = make_config(config_module, tmp_path, max_wait=600)

    # 固定一份预算为 1s、收尾窗口 0.05s，便于用墙钟区分两条路径
    monkeypatch.setattr(app_module, '_consumer_timeout', lambda *a, **k: 1)
    monkeypatch.setattr(app_module, '_STALLED_FINALIZE_SECONDS', 0.05)
    monkeypatch.setattr(app_module, '_get_multimodal_config', lambda: config)

    async def _never_finishes():
        await asyncio.Event().wait()

    monkeypatch.setattr(app_module.asyncio, 'to_thread', lambda fn, *a, **k: _never_finishes())

    candidate = {'file_path': str(tmp_path / '卡住.pdf'), 'filename': '卡住.pdf'}

    started = time.monotonic()
    results = asyncio.run(
        _drain(app_module._process_mineru_batch_to_markdown_stream([candidate]))
    )
    elapsed = time.monotonic() - started

    assert elapsed < 1.6, f"stalled 分支重复等待了完整预算: {elapsed:.2f}s"
    assert len(results) == 1
    assert 'timed out' in results[0]['error']
