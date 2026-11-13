"""阶段 3：执行真实问答区源码与 Streamlit 控件，后端响应使用测试替身。"""

import ast
import json
import subprocess
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[3]
WEB_SOURCE = (ROOT / "web.py").read_text(encoding="utf-8")


def _query_block(source):
    return next(node for node in ast.parse(source).body
                if isinstance(node, ast.With) and len(node.items) == 1
                and isinstance(node.items[0].context_expr, ast.Name)
                and node.items[0].context_expr.id == "tab_query")


def _harness():
    # 只执行实际问答区及原视觉渲染函数，避免其他页面初始化触发外部服务请求。
    render = next(node for node in ast.parse(WEB_SOURCE).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_render_visual_match")
    setup = '''
import streamlit as st
QUERY_TIMEOUT = 300
THEME = {"primary": "blue"}
tab_query = st.container()
def icon(*args): return ""
def api_base(): return "https://assets.example"
def get_knowledge_name(): return st.session_state.get("_knowledge", "知识库 A")
def _render_multimodal_response(answer, sources): st.markdown(answer)
def _render_source_item(item, index): st.write(item)
class Response:
    def __init__(self):
        self.status_code = st.session_state.get("_status", 200)
        self.text = "test response"
    def json(self):
        if st.session_state.get("_invalid_json"):
            raise ValueError("invalid JSON")
        return st.session_state.get("_body", {"answer_markdown": "原文字回答", "matches": []})
def request(method, path, **kwargs):
    captured = dict(kwargs)
    if "files" in kwargs:
        name, upload, mime = kwargs["files"]["file"]
        captured["files"] = {"file": (name, upload.read(), mime)}
    st.session_state["_calls"] = st.session_state.get("_calls", []) + [(method, path, captured)]
    if st.session_state.get("_no_response"):
        st.error("请求超时，请稍后重试。")
        return None
    return Response()
'''
    return (setup + "\n" + ast.get_source_segment(WEB_SOURCE, render) + "\n"
            + ast.get_source_segment(WEB_SOURCE, _query_block(WEB_SOURCE)))


def _app(body=None):
    app = AppTest.from_string(_harness(), default_timeout=10)
    if body is not None:
        app.session_state["_body"] = body
    app.run()
    assert not app.exception
    return app


def _media(app, filename="query.png"):
    mime = "video/mp4" if filename.endswith(".mp4") else "image/png"
    app.file_uploader[0].set_value((filename, b"media bytes", mime)).run()
    assert not app.exception


def _values(elements):
    return [element.value for element in elements]


def test_only_three_strategies_shared_upload_no_checkbox_and_empty_submit_disabled():
    app = _app()
    assert app.selectbox[0].options == ["图谱检索 (graph_query)", "普通检索 (normal_query)", "融合检索 (fusion_query)"]
    assert len(app.file_uploader) == 1 and not app.checkbox
    assert app.button[0].disabled
    assert ".png" in app.file_uploader[0].allowed_type and ".mp4" in app.file_uploader[0].allowed_type
    assert app.file_uploader[0].accept_multiple_files is False
    assert any("共用相似素材检索" in value for value in _values(app.caption))


@pytest.mark.parametrize("mode", ["normal_query", "graph_query", "fusion_query"])
def test_text_only_keeps_selected_endpoint_and_original_json(mode):
    app = _app()
    app.selectbox[0].set_value(mode)
    app.text_input[0].set_value("  原问题  ")
    app.slider[0].set_value(3)
    app.slider[1].set_value(0.7)
    app.slider[2].set_value(4)
    app.run()
    assert not app.button[0].disabled
    app.button[0].click().run()
    assert not app.exception
    method, path, kwargs = app.session_state["_calls"][-1]
    assert (method, path) == ("POST", f"/{mode}")
    assert kwargs == {"json": {"query": "原问题", "knowledge_name": "知识库 A", "retrieval_setting": {
        "top_k": 3, "score_threshold": 0.7, "subgraph_depth": 4}}, "timeout": 300}
    assert "原文字回答" in _values(app.markdown)


@pytest.mark.parametrize("mode", ["normal_query", "graph_query", "fusion_query"])
@pytest.mark.parametrize("filename", ["query.png", "query.mp4"])
def test_media_uses_auto_api_for_all_modes_without_answer_flag(mode, filename):
    app = _app({"intent": "search_similar", "answer_markdown": "", "matches": []})
    app.selectbox[0].set_value(mode).run()
    _media(app, filename)
    assert not app.button[0].disabled
    app.button[0].click().run()
    assert not app.exception
    method, path, kwargs = app.session_state["_calls"][-1]
    assert (method, path) == ("POST", "/multimodal_query_auto")
    assert kwargs["data"] == {"knowledge_name": "知识库 A", "query": "", "top_k": "5", "score_threshold": "0.5"}
    assert kwargs["files"]["file"][:2] == (filename, b"media bytes")
    assert "answer" not in kwargs["data"] and "json" not in kwargs
    assert not any(value.endswith("回答") for value in _values(app.markdown))
    assert any("未在知识库中找到" in value for value in _values(app.info))


def test_media_question_is_passed_and_file_can_be_reused_then_removed():
    app = _app({"intent": "answer", "answer_markdown": "这是一台设备", "answer_basis": "query_media", "matches": []})
    _media(app)
    app.text_input[0].set_value("  这是什么？  ").run()
    for _ in range(2):
        app.button[0].click().run()
        assert not app.exception
        assert app.session_state["_calls"][-1][2]["files"]["file"][1] == b"media bytes"
    assert app.session_state["_calls"][-1][2]["data"]["query"] == "这是什么？"
    assert "这是一台设备" in _values(app.markdown)
    assert any("仅依据本次上传" in value for value in _values(app.caption))
    app.file_uploader[0].clear().run()
    app.button[0].click().run()
    assert app.session_state["_calls"][-1][1] == "/graph_query"
    app.text_input[0].set_value("  ").run()
    assert app.button[0].disabled


def test_unsupported_shows_scope_without_no_match_or_answer_heading():
    app = _app({"intent": "unsupported", "answer_markdown": "当前只支持相似素材检索", "matches": []})
    _media(app)
    app.text_input[0].set_value("找相反颜色的图片").run()
    app.button[0].click().run()
    assert not app.exception
    assert _values(app.info) == ["当前只支持相似素材检索"]
    assert not any("视觉匹配结果" in value or value.endswith("回答") for value in _values(app.markdown))


@pytest.mark.parametrize("source_type", ["image", "video"])
def test_media_results_use_original_renderer_and_video_segment_information(source_type):
    match = {"id": "123", "source_file": "test.png" if source_type == "image" else "test.mp4",
             "source_type": source_type, "match_type": "visual", "score": 0.9,
             "asset_url": "/visual_asset/demo/123", "segment_index": 2, "start_time": 10.0, "end_time": 15.0}
    app = _app({"intent": "search_and_answer", "answer_markdown": "对比说明 [1]",
                "answer_basis": "visual_and_linked_context", "matches": [match]})
    _media(app)
    app.button[0].click().run()
    assert not app.exception
    assert "对比说明 [1]" in _values(app.markdown)
    assert any("视觉相似" in element.label for element in app.expander)
    if source_type == "video":
        assert len(app.get("video")) == 1
        assert "片段 3 · 10.00s - 15.00s" in _values(app.caption)
    else:
        assert len(app.get("image")) == 1
        assert app.get("image")[0].value == ["https://assets.example/visual_asset/demo/123"]


@pytest.mark.parametrize("failure", ["invalid_json", "invalid_shape", "null_json", "http", "no_response"])
def test_media_errors_do_not_show_false_empty_results(failure):
    app = _app()
    _media(app)
    if failure == "invalid_json":
        app.session_state["_invalid_json"] = True
    elif failure == "invalid_shape":
        app.session_state["_body"] = []
    elif failure == "null_json":
        app.session_state["_body"] = None
    elif failure == "http":
        app.session_state["_status"] = 503
        app.session_state["_body"] = {"error": "意图识别失败，请重试"}
    else:
        app.session_state["_no_response"] = True
    app.button[0].click().run()
    assert not app.exception and app.error
    assert not app.info
    if failure == "http":
        assert "意图识别失败" in app.error[0].value


def test_no_knowledge_does_not_submit():
    app = _app()
    _media(app)
    app.session_state["_knowledge"] = None
    app.button[0].click().run()
    assert "请选择" in app.error[0].value or "请先" in app.error[0].value
    assert "_calls" not in app.session_state


def test_switching_strategy_keeps_upload_and_media_routing():
    app = _app({"intent": "search_similar", "answer_markdown": "", "matches": []})
    _media(app)
    for mode in ["normal_query", "fusion_query"]:
        app.selectbox[0].set_value(mode).run()
        assert app.file_uploader[0].value.name == "query.png"
        app.button[0].click().run()
        assert not app.exception
        assert app.session_state["_calls"][-1][1] == "/multimodal_query_auto"
        assert app.session_state["_calls"][-1][2]["files"]["file"][1] == b"media bytes"


def test_changes_are_confined_to_query_and_media_filter_text_branch_is_identical():
    # Preserve fixes already present in the destination project as well as the
    # original text-only query branch. Keep the source baseline as history.
    baseline_path = ROOT / "docs/multimodal_migration_baseline.json"
    if not baseline_path.exists():
        baseline_path = ROOT / "docs/multimodal_integration_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    original = subprocess.check_output(["git", "show", f"{baseline['head']}:web.py"],
                                       cwd=ROOT, encoding="utf-8")
    old, new = _query_block(original), _query_block(WEB_SOURCE)
    for source, node in [(original, old), (WEB_SOURCE, new)]:
        lines = source.splitlines(keepends=True)
        outside = "".join(lines[:node.lineno - 1] + lines[node.end_lineno:])
        if source is original:
            original_outside = outside
        else:
            # Browser acceptance exposed registered MP4/audio URLs rendered as
            # Markdown images. Allow only this explicit filter outside the
            # query block; keep every other original UI line protected.
            media_filter = '\n        and item.get("source", {}).get("source_type") not in {"video", "audio"}'
            assert outside.count(media_filter) == 1
            assert outside.replace(media_filter, "", 1) == original_outside
    def text_branch(block):
        submit = next(node for node in block.body if isinstance(node, ast.If)
                      and isinstance(node.test, ast.Name) and node.test.id == "ask_btn")
        knowledge_check = next(node for node in submit.body if isinstance(node, ast.If))
        return ast.dump(ast.Module(body=knowledge_check.orelse[0].orelse, type_ignores=[]))
    assert text_branch(old) == text_branch(new)
