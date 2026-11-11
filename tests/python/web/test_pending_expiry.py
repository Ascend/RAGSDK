import unittest
from unittest.mock import patch

from jianghuai_app import ingest


class PendingExpiryTests(unittest.TestCase):
    def test_expiry_uses_last_parse_update_or_preview_read(self):
        records = {'viewed': {'created_at': 1}, 'idle': {'created_at': 1},
                   'parsing': {'created_at': 1, 'updated_at': 3500}}
        with patch.dict(ingest._PENDING_INGEST, records, clear=True):
            with patch.object(ingest.time, 'time', return_value=3550):
                ingest._pending_snapshot('viewed')
            with patch.object(ingest.time, 'time', return_value=3650):
                ingest._cleanup_stale_pending_ingest()
                self.assertEqual(set(ingest._PENDING_INGEST), {'viewed', 'parsing'})
            with patch.object(ingest.time, 'time', return_value=7200):
                ingest._cleanup_stale_pending_ingest()
                self.assertFalse(ingest._PENDING_INGEST)
