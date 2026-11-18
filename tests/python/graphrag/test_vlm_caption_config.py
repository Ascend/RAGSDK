"""Check caption request settings and bounded work against the real inference engine."""
import asyncio
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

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

if __name__ == '__main__':
    unittest.main()
