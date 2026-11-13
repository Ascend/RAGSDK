"""验证服务器验收脚本不会把错误意图、缺测或未部署误记为通过。"""

import importlib.util
import json
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("live_check_runner", ROOT / "script/check_multimodal_auto.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def _backend(*, wrong_intent=False, deployed=True, empty_text=False):
    def handler(request):
        endpoint = request.url.path
        if endpoint == "/openapi.json":
            paths = {name: {"post": {}} for name in ["/normal_query", "/graph_query", "/fusion_query", "/multimodal_query"]}
            if deployed:
                paths["/multimodal_query_auto"] = {"post": {}}
            return httpx.Response(200, json={"paths": paths})
        if endpoint.startswith("/visual_asset/"):
            return httpx.Response(200, content=b"indexed image")
        if endpoint in {"/normal_query", "/graph_query", "/fusion_query"}:
            return httpx.Response(200, json={"answer_markdown": "[1]" if empty_text else "正确回答 [1]", "sources": [{}]})
        is_video = b'filename="q.mp4"' in request.content
        match = {"id": "123", "match_type": "visual" if is_video else "exact",
                 "source_type": "video" if is_video else "image", "asset_url": "/visual_asset/test/123",
                 "segment_index": 0 if is_video else None, "start_time": 0.0 if is_video else None,
                 "end_time": 5.0 if is_video else None}
        result = {"matches": [match], "answer_markdown": ""}
        if endpoint == "/multimodal_query_auto":
            intent = "search_similar"
            for query, expected in [("这个画面主要展示了什么？", "answer"),
                                     ("找相似素材并说明区别", "search_and_answer"),
                                     ("找与这个画面相反颜色的图片", "unsupported")]:
                if query.encode() in request.content:
                    intent = expected
            if wrong_intent:
                intent = "search_similar"
            result["intent"] = intent
            result["answer_markdown"] = "" if intent == "search_similar" else "说明"
            if intent == "unsupported":
                result["matches"] = []
        return httpx.Response(200, json=result)
    return httpx.MockTransport(handler)


def _run(tmp_path, *, complete=True, **backend_options):
    image = tmp_path / "q.png"
    image.write_bytes(b"indexed image")
    video = tmp_path / "q.mp4"
    video.write_bytes(b"indexed video")
    with httpx.Client(transport=_backend(**backend_options)) as client:
        return runner.run_checks(client, api_base="http://test", knowledge="test", image=image,
                                 video=video if complete else None, text_query="已知问题" if complete else "")


def test_all_automated_cases_and_report_are_serializable(tmp_path):
    report = _run(tmp_path)
    assert report["status"] == "passed"
    assert all(case["status"] == "passed" for case in report["cases"])
    assert "manual_checks" in report
    assert "正确回答" not in json.dumps(report, ensure_ascii=False)


def test_wrong_real_model_intent_is_a_failure(tmp_path):
    report = _run(tmp_path, wrong_intent=True)
    assert report["status"] == "failed"
    assert any(case["status"] == "failed" and "intent" in case["name"] for case in report["cases"])


def test_missing_video_or_text_is_incomplete_not_passed(tmp_path):
    report = _run(tmp_path, complete=False)
    assert report["status"] == "incomplete"
    assert len([case for case in report["cases"] if case["status"] == "skipped"]) == 2


def test_undeployed_route_stops_before_media_queries(tmp_path):
    report = _run(tmp_path, deployed=False)
    assert report["status"] == "failed" and len(report["cases"]) == 1


def test_citation_only_legacy_answer_does_not_pass(tmp_path):
    report = _run(tmp_path, empty_text=True)
    assert report["status"] == "failed"
    assert len([case for case in report["cases"] if case["name"].startswith("text_") and case["status"] == "failed"]) == 3
