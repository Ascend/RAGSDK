"""Exercise the real caption helpers without importing the inference runtime."""

import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[3]
HELPER = "_replace_caption_preserving_image_reference"


def load_helpers():
    for relative in (
        "jianghuai_app/multimodal_processing.py",
        "mx_rag/graphrag/multimodal/extractor.py",
    ):
        path = ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name == HELPER]
        assert len(nodes) == 1, (relative, len(nodes))
        function = nodes[0]
        function.decorator_list = []
        namespace = {"re": re}
        # These pure helpers use only re; bypass model/database imports so the
        # regression test runs on a workstation without NPU dependencies.
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        yield relative, namespace[HELPER]


class CaptionLiteralReplacementTest(unittest.TestCase):
    def test_markdown_caption_preserves_literal_content(self):
        captions = (
            "普通图片说明",
            r"公式：\epsilon = \beta + \frac{1}{2}",
            r"反向引用文本：\1 和 \g<0>",
            r"路径 C:\new\test\file.png",
            "第一行\n第二行",
            "",
        )
        reference = "images/a[1].jpg"
        for source, replace in load_helpers():
            for caption in captions:
                with self.subTest(source=source, caption=caption):
                    original = f"before\n![figure]({reference})\nafter"
                    expected = f"before\n图片证据：{reference}\n图片描述：{caption}".rstrip("\n") + "\nafter"
                    self.assertEqual(replace(original, reference, caption), expected)

    def test_repeated_images_and_unrelated_images(self):
        for source, replace in load_helpers():
            with self.subTest(source=source):
                caption = r"\epsilon and \1"
                evidence = "图片证据：images/a.jpg\n图片描述：" + caption
                original = "![](images/a.jpg)\n![](images/b.jpg)\n![a]( images/a.jpg )"
                self.assertEqual(replace(original, "images/a.jpg", caption),
                                 evidence + "\n![](images/b.jpg)\n" + evidence)

    def test_fallback_no_match_and_empty_reference(self):
        for source, replace in load_helpers():
            with self.subTest(source=source):
                self.assertEqual(replace("text", "images/a.jpg", r"\epsilon"), "text")
                self.assertEqual(replace("text", "", r"\epsilon"), "text")
                self.assertEqual(replace("images/a.jpg", "images/a.jpg", r"\epsilon"),
                                 "图片证据：images/a.jpg\n图片描述：\\epsilon")


if __name__ == "__main__":
    unittest.main()
