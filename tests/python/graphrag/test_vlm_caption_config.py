"""Check caption request settings and bounded work against the real inference engine."""
import asyncio
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mx_rag.graphrag.multimodal.captioner import ImageCaptioner
from mx_rag.graphrag.multimodal.multimodal_config import MultimodalConfig
from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine


class CaptionConfigTest(unittest.TestCase):
    def config(self, directory, **kwargs):
        return MultimodalConfig(parser_server='http://localhost:8000',
                                vlm_servers=[['http://localhost:8001/v1/chat/completions']],
                                vlm_model_name='test-vlm', output_folder=directory, **kwargs)

    def test_web_settings_reach_caption_config(self):
        from jianghuai_app import multimodal_processing as processing
        with tempfile.TemporaryDirectory() as directory:
            settings = dict(enabled=True, parser_server='http://localhost:8000',
                            vlm_servers=[['http://localhost:8001/v1/chat/completions']],
                            vlm_model_name='test-vlm', output_folder=directory,
                            vlm_max_tokens=768, vlm_temperature=.2)
            with patch.object(processing._config_manager, 'get_multimodal_config', return_value=settings):
                config = processing._get_multimodal_config()
            self.assertEqual(config.vlm_max_tokens, 768)
            self.assertEqual(config.vlm_temperature, .2)

    def test_multimodal_run_subfolders_are_isolated(self):
        from jianghuai_app import multimodal_processing as processing
        with tempfile.TemporaryDirectory() as directory:
            settings = dict(enabled=True, parser_server='http://localhost:8000',
                            vlm_servers=[['http://localhost:8001/v1/chat/completions']],
                            vlm_model_name='test-vlm', output_folder=directory)

            def fake_config(**kwargs):
                return SimpleNamespace(output_folder=kwargs['output_folder'])

            with patch.object(processing._config_manager, 'get_multimodal_config',
                              return_value=settings), \
                    patch.object(processing, 'MultimodalConfig', side_effect=fake_config):
                first = processing._get_multimodal_config(run_subfolder_prefix='batch_parse')
                second = processing._get_multimodal_config(run_subfolder_prefix='batch_parse')
                image = processing._get_multimodal_config(
                    run_subfolder_prefix='image_parse',
                    output_root=os.path.join(directory, 'images'),
                )

            self.assertNotEqual(first.output_folder, second.output_folder)
            for config in (first, second):
                prefix = os.path.join(os.path.abspath(directory), 'batch_parse_')
                self.assertTrue(config.output_folder.startswith(prefix))
                self.assertTrue(os.path.isdir(config.output_folder))
            image_root = os.path.join(os.path.abspath(directory), 'images')
            self.assertTrue(image.output_folder.startswith(os.path.join(image_root, 'image_parse_')))

    def test_fresh_config_leaves_room_for_input(self):
        from mx_rag.graphrag.config_manager import DEFAULT_MULTIMODAL_CONFIG, DEFAULT_QUERY_LLM_CONFIG
        self.assertEqual(DEFAULT_MULTIMODAL_CONFIG['vlm_max_tokens'], 1024)
        self.assertEqual(DEFAULT_QUERY_LLM_CONFIG['max_tokens'], 1024)

    def test_custom_budget_reaches_model_request(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = VLMInferenceEngine(self.config(directory, vlm_max_tokens=768, vlm_temperature=.2))
            with patch('mx_rag.graphrag.multimodal.vlm_inference.OpenAIEmbedding.encode_image_to_base64', return_value='data:image/png;base64,AA=='):
                from unittest.mock import Mock
                client = Mock()
                client.chat.return_value = 'caption'
                self.assertEqual(engine._call_service(client, 'describe', 'image.png'), 'caption')
                config = client.chat.call_args.kwargs['llm_config']
                self.assertEqual(config.max_tokens, 768)
                self.assertEqual(config.temperature, .2)

    def test_image_requests_respect_worker_limit_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = VLMInferenceEngine(self.config(directory, num_workers_per_server=2))
            lock = threading.Lock()
            active = peak = 0
            def call(client, prompt, path):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(.01)
                with lock:
                    active -= 1
                return path
            engine._call_service = call
            paths = [str(i) for i in range(15)]
            result = asyncio.run(engine.run([['describe', path] for path in paths]))
            self.assertEqual(result, paths)
            self.assertEqual(peak, 2)

    def test_failed_probe_does_not_submit_entire_document(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = VLMInferenceEngine(self.config(directory))
            with patch.object(engine, '_call_service', return_value='') as call:
                self.assertEqual(asyncio.run(engine.run([['describe','1'],['describe','2']])), ['', ''])
                self.assertEqual(call.call_count, 1)

    def test_probe_and_each_image_report_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            done = []
            engine = VLMInferenceEngine(
                self.config(directory, num_workers_per_server=2),
                on_item_complete=lambda: done.append(None))
            engine._call_service = lambda *args: 'caption'
            paths = [str(i) for i in range(5)]
            result = asyncio.run(engine.run([['describe', path] for path in paths]))
            self.assertEqual(result, ['caption'] * 5)
            self.assertEqual(len(done), 5)

    def test_caption_reports_each_image(self):
        with tempfile.TemporaryDirectory() as directory:
            images = [str(Path(directory, f'{i}.png')) for i in range(3)]
            for image in images:
                Path(image).write_bytes(b'')
            events = []
            captioner = ImageCaptioner(self.config(directory), on_progress=events.append)
            captioner._generator._call_service = lambda *args: 'caption'
            captioner.set_vlm_result_dir(str(Path(directory, 'out')))
            captions = asyncio.run(captioner.caption(images))
            self.assertEqual([event['type'] for event in events],
                             ['caption_start'] + ['caption_progress'] * 3 + ['caption_done'])
            self.assertEqual(events[0]['total'], 3)
            self.assertEqual([event['completed'] for event in events[1:4]], [1, 2, 3])
            self.assertEqual(events[-1]['completed'], 3)
            self.assertEqual(events[-1]['status'], 'success')
            self.assertEqual(len(captions), 3)

    def test_caption_multi_loop_reports_all_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            images = [str(Path(directory, f'{i}.png')) for i in range(3)]
            for image in images:
                Path(image).write_bytes(b'')
            config = MultimodalConfig(
                parser_server='http://localhost:8000',
                vlm_servers=[['http://vlm-1'], ['http://vlm-2']],
                vlm_model_name='test-vlm', output_folder=directory)
            events = []
            captioner = ImageCaptioner(config, on_progress=events.append)
            captioner._generator._call_service = lambda *args: 'caption'
            captioner.set_vlm_result_dir(str(Path(directory, 'out')))
            asyncio.run(captioner.caption(images))
            self.assertEqual([event['type'] for event in events],
                             ['caption_start'] + ['caption_progress'] * 6 + ['caption_done'])
            self.assertEqual(events[0]['total'], 6)
            self.assertEqual([event['completed'] for event in events[1:7]], [1, 2, 3, 4, 5, 6])
            self.assertEqual([event['round_index'] for event in events[1:7]], [1, 1, 1, 2, 2, 2])

    def test_failed_probe_reports_caption_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            images = [str(Path(directory, f'{i}.png')) for i in range(2)]
            for image in images:
                Path(image).write_bytes(b'')
            events = []
            captioner = ImageCaptioner(self.config(directory), on_progress=events.append)
            captioner._generator._call_service = lambda *args: ''
            captioner.set_vlm_result_dir(str(Path(directory, 'out')))
            self.assertEqual(asyncio.run(captioner.caption(images)), [])
            self.assertEqual([event['type'] for event in events],
                             ['caption_start', 'caption_done'])
            self.assertEqual(events[-1]['completed'], 0)
            self.assertEqual(events[-1]['status'], 'skipped')

    def test_caption_exception_reports_failed_status(self):
        with tempfile.TemporaryDirectory() as directory:
            image = str(Path(directory, '0.png'))
            Path(image).write_bytes(b'')
            events = []
            captioner = ImageCaptioner(self.config(directory), on_progress=events.append)
            captioner.set_vlm_result_dir(str(Path(directory, 'out')))

            async def fail_run(*args, **kwargs):
                raise RuntimeError('VLM unavailable')

            captioner._generator.run = fail_run
            with self.assertRaisesRegex(RuntimeError, 'VLM unavailable'):
                asyncio.run(captioner.caption([image]))
            self.assertEqual(events[-1]['type'], 'caption_done')
            self.assertEqual(events[-1]['status'], 'failed')

    def test_caption_without_callback_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            images = [str(Path(directory, f'{i}.png')) for i in range(2)]
            for image in images:
                Path(image).write_bytes(b'')
            captioner = ImageCaptioner(self.config(directory))
            captioner._generator._call_service = lambda *args: 'caption'
            captioner.set_vlm_result_dir(str(Path(directory, 'out')))
            self.assertEqual(len(asyncio.run(captioner.caption(images))), 2)

if __name__ == '__main__':
    unittest.main()
