import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mx_rag.document.splitter import MarkdownTableSplitter
from mx_rag.graphrag.config_manager import ConfigManager, DEFAULT_CHUNK_CONFIG


class TableIngestDefaultsTest(unittest.TestCase):
    def test_small_padded_spreadsheet_does_not_expand_into_thousands_of_chunks(self):
        rows = [f'| company{i:<3} | ' + ('data ' * 30) + '|' for i in range(14)]
        table = '| company | notes |\n| --- | --- |\n' + '\n'.join(rows)
        chunks = MarkdownTableSplitter(**{k: DEFAULT_CHUNK_CONFIG['CSV'][k] for k in ('chunk_size', 'chunk_overlap')}).split_text(table)
        self.assertLessEqual(len(chunks), 14)
        for row in rows:
            self.assertEqual(sum(row in chunk for chunk in chunks), 1)

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            MarkdownTableSplitter(chunk_size=50, chunk_overlap=50)

    def test_partial_config_update_validates_merged_values(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = ConfigManager(work_dir=directory)
            with self.assertRaises(ValueError):
                manager.save_chunk_config({'CSV': {'chunk_overlap': 500}})
            self.assertEqual(manager.load_chunk_config()['CSV']['chunk_overlap'], 0)

    def test_audio_overlap_merges_only_boundary_text(self):
        from mx_rag.document.loader.audio_loader import AudioLoader
        merge = AudioLoader.merge_overlapping_transcript
        self.assertEqual(merge('介绍这三辆重磅全。', '这三辆重磅全尺寸SUV。'), '介绍这三辆重磅全尺寸SUV。')
        self.assertEqual(merge('那咱们先速览一下它的外观。', '先速览一下它的外观。'), '那咱们先速览一下它的外观。')
        self.assertEqual(merge('车身是白色。', '轮胎是黑色。'), '车身是白色。轮胎是黑色。')
        self.assertEqual(merge('非常好。', '好，非常好。'), '非常好。好，非常好。')

    def test_rejected_graph_input_does_not_write_or_delete_documents(self):
        from jianghuai_app import ingestion_service as service
        database = Mock()
        pipeline = Mock()
        pipeline.set_docs.side_effect = ValueError('too many chunks')
        parsed = dict(filename='test.xls', file_obj=Path('/tmp/test.xls'), texts=['text'],
                      meta_data=[{}], docs=[object()] * 1025, force_reprocess=True)
        with patch.object(service, 'get_embedding'), patch.object(service, 'get_knowledge_db', return_value=database), patch.object(service, 'get_pipeline', return_value=pipeline):
            result = asyncio.run(service._ingest_file(parsed, 'test'))
        self.assertIn('too many chunks', result['error_info'])
        database.add_file.assert_not_called()
        database.delete_file.assert_not_called()

if __name__ == '__main__':
    unittest.main()
