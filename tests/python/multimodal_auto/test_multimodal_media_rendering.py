"""Regression for the broken MP4 image found during real browser acceptance."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]


def render(markdown, sources):
    tree = ast.parse((ROOT / "web.py").read_text(encoding="utf-8"))
    node = next(item for item in tree.body
                if isinstance(item, ast.FunctionDef) and item.name == "_render_multimodal_answer")
    namespace = {"re": re, "API_BASE_DEFAULT": "http://server.example:52000",
                 "st": SimpleNamespace(session_state={})}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "web.py", "exec"), namespace)
    return namespace["_render_multimodal_answer"](markdown, sources)


@pytest.mark.parametrize("kind", ["video", "audio"])
@pytest.mark.parametrize("reference", [True, False])
def test_registered_video_and_audio_images_become_native_player_markers(kind, reference):
    ref = kind + "_fixture_s0000"
    asset = "/multimodal_asset/demo/" + ref
    url = "ref://" + ref if reference else "http://server.example:52000" + asset
    sources = [{"citation_id": 1, "source": {
        "ref_id": ref, "source_type": kind, "asset_url": asset,
        "file_name": "sample.mp4" if kind == "video" else "sample.wav",
    }}]
    result = render("红色汽车 [1]。\n\n![](" + url + ")", sources)
    assert "红色汽车 [1]。" in result
    assert "![" not in result
    assert result.count(f"[{kind}:{ref}]") == 1


@pytest.mark.parametrize("asset", ["/multimodal_asset/demo/image1", "https://assets.example/image.png"])
def test_registered_image_still_renders_once(asset):
    sources = [{"citation_id": 1, "source": {
        "ref_id": "image1", "source_type": "image", "asset_url": asset,
        "file_name": "sample.png",
    }}]
    result = render("图片 [1]。\n\n![](ref://image1)", sources)
    expected = "http://server.example:52000" + asset if asset.startswith("/") else asset
    assert result.count(f"![]({expected})") == 1


def test_mixed_citation_keeps_image_and_video_without_broken_or_unregistered_images():
    sources = [
        {"citation_id": 1, "source": {"ref_id": "image1", "source_type": "image",
                                     "asset_url": "/image.png", "file_name": "image.png"}},
        {"citation_id": 2, "source": {"ref_id": "video1", "source_type": "video",
                                     "asset_url": "/video.mp4", "file_name": "video.mp4"}},
    ]
    result = render("素材 [1,2]。\n![](ref://image1)\n![](ref://video1)\n![](https://unknown.example/a.png)", sources)
    assert result.count("![](http://server.example:52000/image.png)") == 1
    assert result.count("[video:video1]") == 1
    assert "![](http://server.example:52000/video.mp4)" not in result
    assert "unknown.example" not in result
