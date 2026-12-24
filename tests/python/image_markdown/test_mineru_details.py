"""Standalone-image normalization, with real Markdown parsing and stubbed services.

Load the production functions without starting the application runtime or loading
GPU/embedding dependencies. Only external MinerU/VLM calls are stubbed below.
"""
import ast
import asyncio
import os
import re
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace, ModuleType
from typing import Optional
from unittest.mock import Mock, patch

from mx_rag.graphrag.multimodal.multimodal_config import DEFAULT_OUTPUT_FOLDER
from unstructured.partition.md import partition_md

SOURCE = Path(__file__).resolve().parents[3] / 'jianghuai_app/multimodal_processing.py'
NAMES = {
    '_mask_markdown_code', '_ImageDetailsScanner', '_unwrap_mineru_image_details',
    '_html_table_to_markdown', '_strip_chain_of_thought',
    '_looks_like_real_image_reference', '_remove_standalone_markdown_images',
    '_remove_mineru_flowchart_noise', '_process_image_via_mineru',
    '_configured_output_root', '_process_image_to_md',
    '_trim_image_semantic_description', '_normalize_image_semantic_description',
    '_generate_image_semantic_description',
}
TREE = ast.parse(SOURCE.read_text())
NAMESPACE = dict(re=re, HTMLParser=HTMLParser, Path=Path, os=os, asyncio=asyncio,
                 Optional=Optional, DEFAULT_OUTPUT_FOLDER=DEFAULT_OUTPUT_FOLDER,
                 IMAGE_SEMANTIC_DESCRIPTION_MAX_LEN=160, logger=Mock())
exec(compile(ast.Module(body=[node for node in TREE.body if
     isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
     and node.name in NAMES], type_ignores=[]), str(SOURCE), 'exec'), NAMESPACE)
unwrap = NAMESPACE['_unwrap_mineru_image_details']

CAPTION = "Close-up of a car's wheel assembly and suspension system on display at an exhibition."
WRAPPED = '<details>\n<summary>natural_image</summary>\n\n' + CAPTION + '\n</details>'


class TestMineruImageDetails(unittest.TestCase):
    def test_reported_caption_survives_real_partition(self):
        self.assertEqual(partition_md(text=WRAPPED), [])
        texts = [e.text for e in partition_md(text=unwrap(WRAPPED))]
        self.assertIn(CAPTION, '\n'.join(texts))

    def test_non_details_markdown_is_byte_for_byte_unchanged(self):
        samples = ['', '普通图片说明。', '# 标题\n\n正文 **加粗**',
                   '| 名称 | 数值 |\n| --- | --- |\n| 轮胎 | 42 |',
                   '<table><tr><td rowspan="2">A</td><td>B</td></tr></table>',
                   '![](images/wheel.png)\n[文档](manual.pdf)\n公式：\\alpha',
                   '<summary>普通标题</summary>', '&lt;details&gt;正文&lt;/details&gt;']
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(unwrap(sample), sample)

    def test_wrapped_tables_links_and_escapes_are_not_reserialized(self):
        body = ('# 轮胎\n\n| 名称 | 数值 |\n| --- | --- |\n| 轮胎 | 42 |\n\n'
                '<table><tr><td rowspan="2">A</td><td>B</td></tr></table>\n'
                '![](images/wheel.png)\n[文档](manual.pdf)\n公式：\\alpha &amp; B')
        result = unwrap('<details open><summary>技术参数</summary>' + body + '</details>')
        self.assertIn(body, result)
        self.assertIn('技术参数', result)

    def test_nested_case_insensitive_wrappers_and_quoted_attributes(self):
        result = unwrap('<DETAILS title="x > y"><SUMMARY>外层</SUMMARY>外文'
                        '<details><summary>内层</summary>内文</details></DETAILS>')
        self.assertNotRegex(result.lower(), r'</?(details|summary)\b')
        for text in ('外层', '外文', '内层', '内文'):
            self.assertIn(text, result)

    def test_comments_code_fences_inline_and_html_code_remain_literal(self):
        samples = ['<!-- <details><summary>标签</summary>注释</details> -->',
                   '```html\n<details><summary>标签</summary>代码</details>\n```',
                   '~~~~html\n<details>代码</details>\n~~~~',
                   '    <details>缩进代码</details>\n',
                   '`<details>` 和 ``<summary>代码</summary>``',
                   '<pre><code><details>代码</details></code></pre>']
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(unwrap(sample), sample)
                combined = sample + '\n\n' + WRAPPED
                self.assertTrue(unwrap(combined).startswith(sample))
                self.assertIn(CAPTION, unwrap(combined))

    def test_unclosed_details_keeps_caption(self):
        result = unwrap('<details><summary>图片</summary>\n' + CAPTION)
        self.assertIn(CAPTION, '\n'.join(e.text for e in partition_md(text=result)))

    def test_self_closing_tags_do_not_consume_following_content(self):
        result = unwrap('<details/><details><summary/>正文</details>结尾')
        self.assertIn('正文', result)
        self.assertTrue(result.endswith('结尾'))
        self.assertNotIn('<details', result)

    def test_existing_image_pipeline_writes_parseable_caption_and_table(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / '2.PNG'
            image.write_bytes(b'fake-image-service-input')
            source = root / 'mineru' / 'full_dump.md'
            source.parent.mkdir()
            (source.parent / "2.md").write_text("Stale caption from another task")
            table = '<table><tr><th>部件</th><th>数量</th></tr><tr><td>轮胎</td><td>4</td></tr></table>'
            source.write_text(WRAPPED + '\n' + table)
            parser_module = ModuleType('mx_rag.graphrag.multimodal.parser')
            parser_module.DocumentParser = lambda config: SimpleNamespace(
                parse_stream=lambda files: iter([{"input_file": files[0], "md_file": str(source)}]))
            description_configs = []

            async def description(_, multimodal_config=None):
                description_configs.append(multimodal_config)
                return ''  # MinerU caption alone must remain usable.
            config = SimpleNamespace(output_folder=str(source.parent))

            def _isolated_config(*args, **kwargs):
                self.assertEqual(kwargs.get('run_subfolder_prefix'), 'image_parse')
                return config

            values = dict(_get_multimodal_config=_isolated_config,
                          _config_manager=SimpleNamespace(get_multimodal_config=lambda: {}),
                          _generate_image_semantic_description=description)
            with patch.dict(NAMESPACE, values), patch.dict(sys.modules, {parser_module.__name__: parser_module}):
                output = asyncio.run(NAMESPACE['_process_image_via_mineru'](str(image)))
                self.assertTrue(output)
                with patch.object(parser_module, 'DocumentParser', return_value=SimpleNamespace(
                        parse_stream=lambda files: iter([{"input_file": files[0], "error": "failed"}]))):
                    self.assertIsNone(asyncio.run(NAMESPACE['_process_image_via_mineru'](str(image))))
            self.assertEqual(output, str(image.with_suffix('.md')))
            text = Path(output).read_text()
            elements = partition_md(text=text)
            self.assertIn(CAPTION, '\n'.join(e.text for e in elements))
            self.assertTrue(any(e.category == 'Table' and '轮胎' in e.text for e in elements))
            self.assertEqual(source.read_text(), WRAPPED + '\n' + table)
            self.assertEqual(description_configs, [config])

    def test_image_vlm_uses_isolated_config(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'standalone.png'
            image.write_bytes(b'fake-image')

            async def run(batch, idx=0):
                return ['整图语义描述']

            engine_module = ModuleType('mx_rag.graphrag.multimodal.vlm_inference')
            engine_module.VLMInferenceEngine = lambda config: SimpleNamespace(run=run)
            prompt_module = ModuleType('mx_rag.graphrag.prompts.multimodal_prompt')
            prompt_module.IMAGE_INIT_PROMPT_CN = 'init'
            prompt_module.IMAGE_FINE_PROMPT_CN = 'fine'

            calls = []

            def isolated_config(**kwargs):
                calls.append(kwargs)
                return SimpleNamespace(vlm_servers=[['http://vlm']])

            modules = {
                engine_module.__name__: engine_module,
                prompt_module.__name__: prompt_module,
            }
            with patch.dict(NAMESPACE, {'_get_multimodal_config': isolated_config}), \
                    patch.dict(sys.modules, modules):
                output = asyncio.run(NAMESPACE['_process_image_to_md'](str(image)))

            self.assertEqual(output, str(image.with_suffix('.md')))
            self.assertEqual(calls, [{'run_subfolder_prefix': 'image_vlm'}])

    def test_semantic_description_reuses_supplied_config_without_shared_scan(self):
        async def run(batch, idx=0):
            return ['整图语义描述']

        engine_module = ModuleType('mx_rag.graphrag.multimodal.vlm_inference')
        engine_module.VLMInferenceEngine = lambda config: SimpleNamespace(run=run)
        config = SimpleNamespace(vlm_servers=[['http://vlm']])
        get_config = Mock(side_effect=AssertionError('must not scan shared output root'))

        with patch.dict(NAMESPACE, {
            '_get_multimodal_config': get_config,
            '_config_manager': SimpleNamespace(get_multimodal_config=lambda: {}),
        }), patch.dict(sys.modules, {engine_module.__name__: engine_module}):
            description = asyncio.run(
                NAMESPACE['_generate_image_semantic_description'](
                    'dummy.png', multimodal_config=config
                )
            )

        self.assertEqual(description, '图片描述：整图语义描述')
        get_config.assert_not_called()

    def test_semantic_description_without_config_uses_isolated_dir(self):
        async def run(batch, idx=0):
            return ['整图语义描述']

        engine_module = ModuleType('mx_rag.graphrag.multimodal.vlm_inference')
        engine_module.VLMInferenceEngine = lambda config: SimpleNamespace(run=run)
        calls = []

        def isolated_config(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(vlm_servers=[['http://vlm']])

        with patch.dict(NAMESPACE, {'_get_multimodal_config': isolated_config}), \
                patch.dict(sys.modules, {engine_module.__name__: engine_module}):
            description = asyncio.run(
                NAMESPACE['_generate_image_semantic_description']('dummy.png')
            )

        self.assertEqual(description, '图片描述：整图语义描述')
        self.assertEqual(calls, [{'run_subfolder_prefix': 'image_vlm'}])


if __name__ == '__main__':
    unittest.main()
