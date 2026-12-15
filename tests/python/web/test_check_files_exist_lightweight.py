# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# RAGSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""重复性预检只依赖 SQLite 元数据，未配置 Embedding 时也应可用。"""

import asyncio
import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_NAME = "jianghuai_app.routes.ingestion"


class _FakeKnowledgeStore:
    def __init__(self, existing=(), knowledge_names=("test",)):
        self.existing = set(existing)
        self.knowledge_names = set(knowledge_names)
        self.calls = []

    def check_knowledge_exist(self, knowledge_name, user_id):
        return knowledge_name in self.knowledge_names

    def check_document_exist(self, knowledge_name, doc_name, user_id):
        self.calls.append((knowledge_name, doc_name, user_id))
        return doc_name in self.existing


def _stub(monkeypatch, name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def environment(monkeypatch, tmp_path):
    store = _FakeKnowledgeStore(existing={"既有.md"})

    # 重型/外部依赖全部隔离；被测路由与重复判定逻辑执行真实源码。
    _stub(
        monkeypatch,
        "jianghuai_app.ingest",
        _PENDING_INGEST={},
        _PENDING_INGEST_LOCK=threading.Lock(),
        _TASK_PROGRESS={},
        _TASK_PROGRESS_LOCK=threading.Lock(),
        _cleanup_stale_pending_ingest=lambda: None,
        _cleanup_stale_task_progress=lambda: None,
        _pending_snapshot=lambda _task_id: None,
        _partition_pending_files=lambda items: items,
        _progress_finish=lambda *_args, **_kwargs: None,
        _progress_init=lambda *_args, **_kwargs: None,
    )
    _stub(monkeypatch, "jianghuai_app.ingestion_service", _ingest_file=lambda *_args, **_kwargs: None)
    _stub(monkeypatch, "jianghuai_app.resources", get_knowledge_store=lambda: store)
    _stub(
        monkeypatch,
        "jianghuai_app.upload_utils",
        IMAGE_EXTENSIONS={".png", ".jpg", ".jpeg"},
        MD_INGEST_EXTENSIONS={".pdf", ".docx", ".pptx", ".xls", ".xlsx"},
        _repair_filename_encoding=lambda name: name,
        upload_file_dir=str(tmp_path),
    )

    package = types.ModuleType("jianghuai_app.routes")
    package.__path__ = [str(ROOT / "jianghuai_app" / "routes")]
    monkeypatch.setitem(sys.modules, "jianghuai_app.routes", package)

    spec = importlib.util.spec_from_file_location(MODULE_NAME, ROOT / "jianghuai_app/routes/ingestion.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, MODULE_NAME, module)
    spec.loader.exec_module(module)
    return module, store


def _check(module, knowledge_name, files):
    param = module.CheckFilesExistParam(
        knowledge_name=knowledge_name,
        files=[module.CheckFilesExistItem(filename=name, size=size) for name, size in files],
    )
    response = asyncio.run(module.check_files_exist(param))
    return __import__("json").loads(response.body)


def test_check_does_not_depend_on_knowledge_db_or_embedding_config(environment):
    module, store = environment
    # 回归保护：路由不再构造 KnowledgeDB（它会初始化向量库/Embedding 客户端）。
    assert not hasattr(module, "get_knowledge_db")

    payload = _check(module, "test", [("新文件.docx", 10)])

    assert payload["files"][0]["is_duplicate"] is False
    # 解析类文档按 {stem}.md 候选名查询（docx 入库名为解析后的 .md）。
    assert store.calls == [("test", "新文件.md", "knowledge_demo")]


def test_existing_document_is_reported_as_duplicate(environment):
    module, store = environment

    payload = _check(module, "test", [("既有.md", 10)])

    assert payload["files"][0]["db_exists"] is True
    assert payload["files"][0]["is_duplicate"] is True
    assert store.calls == [("test", "既有.md", "knowledge_demo")]


def test_unknown_knowledge_base_returns_404(environment):
    module, store = environment

    param = module.CheckFilesExistParam(
        knowledge_name="typo",
        files=[module.CheckFilesExistItem(filename="新文件.docx", size=10)],
    )
    response = asyncio.run(module.check_files_exist(param))

    payload = __import__("json").loads(response.body)
    assert response.status_code == 404
    assert "typo" in payload["error"]
    # 不应再用“全部不重复”掩盖知识库参数错误。
    assert store.calls == []
