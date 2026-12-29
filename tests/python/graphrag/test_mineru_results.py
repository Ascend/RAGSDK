"""Run with pytest; no model, vector database, or live MinerU is required."""
import importlib.util
import io
import json
import shutil
import sys
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import unquote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[3]


def load_module(monkeypatch, name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def storage_module(monkeypatch):
    import mx_rag
    package = types.ModuleType('mx_rag.utils')
    package.__path__ = [str(ROOT / 'mx_rag/utils')]
    monkeypatch.setitem(sys.modules, 'mx_rag.utils', package)
    monkeypatch.setattr(mx_rag, 'utils', package, raising=False)
    module = load_module(monkeypatch, 'mx_rag.utils.mineru_results', 'mx_rag/utils/mineru_results.py')
    monkeypatch.setattr(package, 'mineru_results', module, raising=False)
    monkeypatch.setattr(sys.modules[__name__], 'MineruResultStore', module.MineruResultStore, raising=False)


@pytest.fixture
def parser_modules(monkeypatch):
    # Avoid eager GraphRAG/model imports; load the real parser and config.
    for name in ('mx_rag.graphrag', 'mx_rag.graphrag.multimodal'):
        package = types.ModuleType(name)
        package.__path__ = [str(ROOT / name.replace('.', '/'))]
        monkeypatch.setitem(sys.modules, name, package)
    config = load_module(monkeypatch, 'mx_rag.graphrag.multimodal.multimodal_config',
                         'mx_rag/graphrag/multimodal/multimodal_config.py')
    parser = load_module(monkeypatch, 'mx_rag.graphrag.multimodal.parser',
                         'mx_rag/graphrag/multimodal/parser.py')
    return config, parser


def zip_bytes(markdown=True):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('样例.md' if markdown else 'image.png', b'original content')
    return buffer.getvalue()


def parse_case(tmp_path, monkeypatch, parser_modules, content, enabled=True, save_error=False,
               failed=False, on_event=None):
    config_module, parser_module = parser_modules
    output = tmp_path / 'temporary_output'
    output.mkdir()
    config = config_module.MultimodalConfig(
        parser_server='http://mineru', vlm_servers=[['http://vlm']], vlm_model_name='test',
        output_folder=str(output), mineru_zip_dir=str(tmp_path / 'archives'),
        save_mineru_zip=enabled)
    source = tmp_path / '样例.pdf'
    source.write_bytes(b'pdf')
    submit = Mock()
    submit.json.return_value = {'task_id': 'task-1'}
    poll = Mock()
    poll.json.return_value = {'status': 'failed' if failed else 'completed', 'error': 'failed'}
    download = Mock(content=content)
    monkeypatch.setattr(parser_module.requests, 'post', Mock(return_value=submit))
    monkeypatch.setattr(parser_module.requests, 'get', Mock(side_effect=[poll, download]))
    if save_error:
        monkeypatch.setattr(MineruResultStore, 'save', Mock(side_effect=OSError('disk full')))
    if on_event is None:
        parser = parser_module.DocumentParser(config)
    else:
        parser = parser_module.DocumentParser(config, on_event=on_event)
    result = list(parser.parse_stream([str(source)]))[0]
    return result, MineruResultStore(config.mineru_zip_dir), output


def test_exact_zip_survives_cleanup_and_store_restart(tmp_path, monkeypatch, parser_modules):
    content = zip_bytes()
    result, store, output = parse_case(tmp_path, monkeypatch, parser_modules, content)
    assert not result['error']
    assert Path(result['md_file']).read_bytes() == b'original content'
    assert Path(result['zip_file']).read_bytes() == content
    shutil.rmtree(output)
    restarted = MineruResultStore(str(store.root))
    metadata, archive = restarted.archive(result['zip_record_id'])
    assert archive.read_bytes() == content
    assert metadata['status'] == 'parsed'
    assert metadata['file_name'] == '样例.pdf'


def test_parser_emits_real_submit_and_status_events(tmp_path, monkeypatch, parser_modules):
    events = []
    result, _, _ = parse_case(tmp_path, monkeypatch, parser_modules, zip_bytes(),
                              on_event=events.append)
    assert not result['error']
    assert [event['type'] for event in events] == ['mineru_submitted', 'mineru_status']
    assert events[0]['task_id'] == 'task-1'
    assert events[0]['input_file'].endswith('样例.pdf')
    assert events[1]['status'] == 'completed'
    assert events[1]['elapsed'] >= 0


def test_parser_emits_failure_event(tmp_path, monkeypatch, parser_modules):
    events = []
    result, _, _ = parse_case(tmp_path, monkeypatch, parser_modules, zip_bytes(),
                              failed=True, on_event=events.append)
    assert result['error'] == 'failed'
    assert [event['type'] for event in events] == [
        'mineru_submitted', 'mineru_status', 'mineru_failed']
    assert events[-1]['error'] == 'failed'


def test_parser_callback_error_does_not_break_parse(tmp_path, monkeypatch, parser_modules):
    def broken(_event):
        raise RuntimeError('progress down')

    result, _, _ = parse_case(tmp_path, monkeypatch, parser_modules, zip_bytes(),
                              on_event=broken)
    assert not result['error']
    assert Path(result['md_file']).read_bytes() == b'original content'


@pytest.mark.parametrize('content,error_text', [(b'broken zip', 'zip'), (zip_bytes(False), 'markdown')])
def test_failed_extraction_retains_response(tmp_path, monkeypatch, parser_modules, content, error_text):
    result, store, _ = parse_case(tmp_path, monkeypatch, parser_modules, content)
    metadata, archive = store.archive(result['zip_record_id'])
    assert error_text in result['error'].lower()
    assert metadata['status'] == 'error'
    assert archive.read_bytes() == content


@pytest.mark.parametrize('enabled,save_error', [(False, False), (True, True)])
def test_disabled_or_failed_save_does_not_break_parse(tmp_path, monkeypatch, parser_modules,
                                                      enabled, save_error):
    result, store, _ = parse_case(tmp_path, monkeypatch, parser_modules, zip_bytes(), enabled, save_error)
    assert result['md_file'] and not result['error']
    assert result['zip_record_id'] == result['zip_file'] == ''
    assert store.list_records()['total'] == 0


def test_no_record_without_download(tmp_path, monkeypatch, parser_modules):
    result, store, _ = parse_case(tmp_path, monkeypatch, parser_modules, b'', failed=True)
    assert result['error'] == 'failed'
    assert not result['zip_record_id']
    assert store.list_records()['total'] == 0


def test_same_name_concurrent_results_and_pagination(tmp_path):
    store = MineruResultStore(tmp_path)
    def save(index):
        return store.save(str(index).encode(), '/input/same.pdf', 'http://mineru', 'same-task')
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(save, range(20)))
    assert len({record_id for record_id, _ in results}) == 20
    assert {Path(path).read_bytes() for _, path in results} == {str(i).encode() for i in range(20)}
    first = store.list_records('SAME', 0, 7)
    second = store.list_records('same', 7, 7)
    assert first['total'] == second['total'] == 20
    assert len(first['items']) == len(second['items']) == 7
    assert not ({r['record_id'] for r in first['items']} & {r['record_id'] for r in second['items']})
    assert store.list_records('other')['total'] == 0


@pytest.fixture
def api(tmp_path, monkeypatch):
    manager = Mock()
    manager.get_multimodal_config.return_value = {'mineru_zip_dir': str(tmp_path)}
    runtime = types.ModuleType('jianghuai_app.runtime')
    runtime._config_manager = manager
    monkeypatch.setitem(sys.modules, 'jianghuai_app.runtime', runtime)
    routes = load_module(monkeypatch, 'jianghuai_app.routes.mineru_results',
                         'jianghuai_app/routes/mineru_results.py')
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app), MineruResultStore(tmp_path)


def test_api_listing_chinese_download_and_deleted_record(api):
    client, store = api
    content = zip_bytes()
    record_id, path = store.save(content, '/input/中文.pdf', 'http://mineru', 'task')
    response = client.get('/mineru_results', params={'query': '中文', 'limit': 1})
    assert response.status_code == 200
    assert response.json()['total'] == 1
    assert 'input_file' not in response.json()['items'][0]
    response = client.get(f'/mineru_results/{record_id}/download')
    assert response.content == content
    assert response.headers['content-type'] == 'application/zip'
    assert '中文.pdf' in unquote(response.headers['content-disposition'])
    Path(path).unlink()
    assert client.get(f'/mineru_results/{record_id}/download').status_code == 404
    assert client.get('/mineru_results').json()['total'] == 0


@pytest.mark.parametrize('record_id', ['invalid', 'a' * 32, '..%2F..%2Fsecret'])
def test_download_rejects_invalid_ids(api, record_id):
    client, _ = api
    assert client.get(f'/mineru_results/{record_id}/download').status_code == 404


def test_pagination_validation(api):
    client, _ = api
    for params in ({'offset': -1}, {'limit': 0}, {'limit': 101}):
        assert client.get('/mineru_results', params=params).status_code == 422


def test_symlinks_and_incomplete_records_are_not_served(api, tmp_path):
    client, store = api
    record_id, path = store.save(b'zip', 'sample.pdf', 'http://mineru', 'task')
    external = tmp_path / 'external'
    external.write_bytes(b'secret')
    Path(path).unlink()
    Path(path).symlink_to(external)
    assert client.get(f'/mineru_results/{record_id}/download').status_code == 404
    (tmp_path / ('b' * 32)).mkdir()
    (tmp_path / ('c' * 32)).symlink_to(tmp_path / record_id, target_is_directory=True)
    assert client.get('/mineru_results').json()['total'] == 0


def test_config_persistence_and_validation(tmp_path, monkeypatch, parser_modules):
    module = load_module(monkeypatch, 'zip_test_config_manager', 'mx_rag/graphrag/config_manager.py')
    manager = module.ConfigManager(str(tmp_path))
    assert manager.get_multimodal_config()['save_mineru_zip'] is True
    config = manager.get_multimodal_config()
    config.update(save_mineru_zip=False, mineru_zip_dir=str(tmp_path / 'archives'))
    manager.save_runtime_config('multimodal', config)
    assert module.ConfigManager(str(tmp_path)).get_multimodal_config()['save_mineru_zip'] is False
    for field, value in [('save_mineru_zip', 'false'), ('mineru_zip_dir', '')]:
        with pytest.raises(ValueError):
            manager.save_runtime_config('multimodal', {**config, field: value})
    manager.reset_runtime_config('multimodal')
    restored = module.ConfigManager(str(tmp_path)).get_multimodal_config()
    assert restored['save_mineru_zip'] is True
    assert restored['mineru_zip_dir'] == './mineru_results'


def test_parse_duration_recorded_from_timestamps(tmp_path):
    """解析耗时由起止时间戳推导，供记录页展示「耗时时长(分钟)」。"""
    store = MineruResultStore(tmp_path)
    record_id, _ = store.save(b'zip', 'a.pdf', 'http://mineru', 'task',
                              started_at='2026-12-14T06:00:00+00:00')
    store.finish(record_id, '', finished_at='2026-12-14T07:15:23+00:00')
    metadata = store.get(record_id)
    assert metadata['parse_started_at'] == '2026-12-14T06:00:00+00:00'
    assert metadata['parse_finished_at'] == '2026-12-14T07:15:23+00:00'
    assert metadata['parse_duration_seconds'] == 4523.0
    assert metadata['status'] == 'parsed'
    # 列表接口需带上耗时字段，前端才能渲染
    assert store.list_records()['items'][0]['parse_duration_seconds'] == 4523.0


def test_parse_duration_missing_start_degrades_gracefully(tmp_path):
    """未传开始时间（如旧调用方）时耗时为 None，不应抛异常。"""
    store = MineruResultStore(tmp_path)
    record_id, _ = store.save(b'zip', 'a.pdf', 'http://mineru', 'task')
    store.finish(record_id, 'boom', finished_at='2026-12-14T07:15:23+00:00')
    metadata = store.get(record_id)
    assert metadata['parse_duration_seconds'] is None
    assert metadata['status'] == 'error'


@pytest.mark.parametrize('started,finished', [
    ('bad', '2026-12-14T07:15:23+00:00'),
    ('2026-12-14T07:15:23+00:00', 'bad'),
    ('2026-12-14T07:15:23+00:00', '2026-12-14T06:00:00+00:00'),  # 结束早于开始
])
def test_duration_seconds_rejects_invalid_input(tmp_path, started, finished):
    assert MineruResultStore._duration_seconds(started, finished) is None


@pytest.mark.parametrize('started,finished', [
    ('2026-12-14T06:00:00', '2026-12-14T07:15:23'),                      # 两端均为 naive
    ('2026-12-14T06:00:00', '2026-12-14T07:15:23+00:00'),                # naive + aware
    ('2026-12-14T06:00:00+00:00', '2026-12-14T07:15:23'),                # aware + naive
])
def test_duration_seconds_normalizes_naive_timestamps(tmp_path, started, finished):
    """naive/aware 混合时间戳应按 UTC 归一化后计算，避免 TypeError 丢耗时。"""
    assert MineruResultStore._duration_seconds(started, finished) == 4523.0


def test_legacy_record_without_duration_still_listed(tmp_path):
    """本次改动前保存的记录没有耗时字段，必须仍能正常列出与下载。"""
    store = MineruResultStore(tmp_path)
    legacy = tmp_path / ('d' * 32)
    legacy.mkdir()
    (legacy / 'result.zip').write_bytes(b'zip')
    (legacy / 'metadata.json').write_text(json.dumps({
        'record_id': 'd' * 32, 'file_name': 'old.pdf', 'input_file': '/in/old.pdf',
        'server': 'http://mineru', 'task_id': 't', 'created_at': '2026-12-01T00:00:00+00:00',
        'size': 3, 'status': 'parsed', 'error': '',
    }), encoding='utf-8')
    data = store.list_records()
    assert data['total'] == 1
    assert data['items'][0]['file_name'] == 'old.pdf'
    assert data['items'][0].get('parse_duration_seconds') is None


def test_parse_tuple_compatibility(tmp_path, monkeypatch, parser_modules):
    _, parser_module = parser_modules
    result, _, output = parse_case(tmp_path, monkeypatch, parser_modules, zip_bytes())
    parser = object.__new__(parser_module.DocumentParser)
    parser._output_folder = str(output)
    monkeypatch.setattr(parser, 'parse_stream', lambda files: iter([result]))
    md_files, images = parser.parse(['ignored'])
    assert md_files == [result['md_file']]
    assert images == []


def test_atomic_failure_never_advertises_partial_zip(tmp_path, monkeypatch):
    import mx_rag.utils.mineru_results as storage
    store = MineruResultStore(tmp_path)
    monkeypatch.setattr(storage.os, 'replace', Mock(side_effect=OSError('disk full')))
    with pytest.raises(OSError):
        store.save(b'zip', 'example.pdf', 'http://mineru', 'task')
    assert store.list_records()['total'] == 0
    assert list(tmp_path.rglob('result.zip')) == []
    assert all(path.is_dir() for path in tmp_path.rglob('*'))


def test_ui_listing_filtering_and_download(api, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from jianghuai_app import mineru_results_ui as ui
    client, store = api
    download_callbacks = {}
    original_button = ui.st.download_button
    def capture_download(*args, **kwargs):
        download_callbacks[kwargs['key']] = kwargs['data']
        return original_button(*args, **kwargs)
    monkeypatch.setattr(ui.st, 'download_button', capture_download)
    fetch = Mock(side_effect=lambda url, **kw: nullcontext(client.get(url)))
    monkeypatch.setattr(ui.requests, 'get', fetch)
    content = zip_bytes()
    record_id, _ = store.save(content, '中文.pdf', 'http://mineru', 'task')
    store.finish(record_id, 'No markdown file')
    calls = []
    def request(method, path, **kwargs):
        calls.append(path)
        kwargs.pop('timeout', None)
        response = client.request(method, path, **kwargs)
        return types.SimpleNamespace(ok=response.is_success, json=response.json,
                                     status_code=response.status_code, content=response.content)
    script = '''
import streamlit as st
from jianghuai_app.mineru_results_ui import render_mineru_results
render_mineru_results(st.session_state.test_request, lambda: "http://backend")
'''
    app = AppTest.from_string(script)
    app.session_state['test_request'] = request
    app.run()
    assert not app.exception
    app.button(key='mineru_archive_refresh').click().run()
    assert not app.exception
    assert len(app.expander) == 1
    assert app.warning[0].value == 'No markdown file'
    assert all('/download' not in path for path in calls)
    assert len(app.get('download_button')) == 1
    assert app.get('download_button')[0].label == '下载原始 ZIP'
    fetch.assert_not_called()
    assert download_callbacks[f'mineru_download_{record_id}']() == content
    assert all(button.label != '准备 ZIP 下载' for button in app.button)
    app.text_input(key='mineru_archive_query').set_value('missing').run()
    app.button(key='mineru_archive_refresh').click().run()
    assert len(app.expander) == 0
    assert '没有解析记录' in app.info[0].value

    app.text_input(key='mineru_archive_query').set_value('').run()
    app.button(key='mineru_archive_refresh').click().run()
    app.button(key=f'mineru_delete_{record_id}').click().run()
    assert not app.exception
    assert len(app.expander) == 0
    assert store.list_records()['total'] == 0
    assert not (store.root / record_id).exists()


def test_delete_only_target_record_and_repeat(api):
    client, store = api
    target, _ = store.save(b'zip', 'same.pdf', 'http://mineru', 'task')
    other, path = store.save(b'other', 'same.pdf', 'http://mineru', 'task')
    response = client.delete(f'/mineru_results/{target}')
    assert response.status_code == 200
    assert response.json() == {'record_id': target, 'deleted': True}
    assert not (store.root / target).exists()
    assert Path(path).read_bytes() == b'other'
    assert client.get(f'/mineru_results/{target}/download').status_code == 404
    assert client.delete(f'/mineru_results/{target}').status_code == 404
    assert store.list_records()['items'][0]['record_id'] == other


def test_delete_rejects_symlinks_and_invalid_ids(api, tmp_path):
    client, store = api
    record_id, path = store.save(b'zip', 'file.pdf', 'http://mineru', 'task')
    alias = 'd' * 32
    (store.root / alias).symlink_to(store.root / record_id, target_is_directory=True)
    for invalid in ('invalid', '..%2F..%2Fsecret', alias):
        assert client.delete(f'/mineru_results/{invalid}').status_code == 404
    assert Path(path).read_bytes() == b'zip'
    external = tmp_path / 'external'
    external.write_bytes(b'secret')
    Path(path).unlink()
    Path(path).symlink_to(external)
    assert client.delete(f'/mineru_results/{record_id}').status_code == 404
    assert external.read_bytes() == b'secret'


def test_delete_permission_failure(api, monkeypatch):
    client, store = api
    record_id, path = store.save(b'zip', 'file.pdf', 'http://mineru', 'task')
    monkeypatch.setattr(shutil, 'rmtree', Mock(side_effect=PermissionError('denied')))
    assert client.delete(f'/mineru_results/{record_id}').status_code == 500
    assert Path(path).read_bytes() == b'zip'


def test_deferred_download_returns_zip_and_propagates_failure(api, monkeypatch):
    from jianghuai_app import mineru_results_ui as ui
    client, store = api
    content = zip_bytes()
    record_id, _ = store.save(content, 'file.pdf', 'http://mineru', 'task')
    fetch = Mock(side_effect=lambda url, **kw: nullcontext(client.get(url)))
    monkeypatch.setattr(ui.requests, 'get', fetch)
    assert ui._download_zip('http://testserver', record_id) == content
    fetch.assert_called_once_with(
        f'http://testserver/mineru_results/{record_id}/download', timeout=300)
    client.delete(f'/mineru_results/{record_id}')
    import httpx
    with pytest.raises(httpx.HTTPStatusError):
        ui._download_zip('http://testserver', record_id)


def test_ui_delete_last_page_and_failure(api):
    from streamlit.testing.v1 import AppTest
    client, store = api
    for index in range(21):
        store.save(b'zip', f'{index}.pdf', 'http://mineru', 'task')
    fail_delete = True
    def request(method, path, **kwargs):
        if method == 'DELETE' and fail_delete:
            return types.SimpleNamespace(ok=False, status_code=500)
        response = client.request(method, path, **kwargs)
        return types.SimpleNamespace(ok=response.is_success, json=response.json,
                                     status_code=response.status_code)
    app = AppTest.from_string('''
import streamlit as st
from jianghuai_app.mineru_results_ui import render_mineru_results
render_mineru_results(st.session_state.test_request, lambda: "http://backend")
''')
    app.session_state['test_request'] = request
    app.run()
    app.number_input(key='mineru_archive_page').set_value(2).run()
    app.button(key='mineru_archive_refresh').click().run()
    assert len(app.expander) == 1
    record_id = app.session_state['mineru_archive_data']['items'][0]['record_id']
    app.button(key=f'mineru_delete_{record_id}').click().run()
    assert not app.exception
    assert '删除失败' in app.error[0].value
    assert store.list_records()['total'] == 21
    fail_delete = False
    app.button(key=f'mineru_delete_{record_id}').click().run()
    assert not app.exception
    assert app.number_input(key='mineru_archive_page').value == 1
    assert len(app.expander) == 20
    assert store.list_records()['total'] == 20
