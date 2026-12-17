"""Local launch contracts only: no model construction, Azure or Cloud calls."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from baseline_api import local_check, server

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'experiments/configs/local_demo_lightning.json'


class LocalDemoTests(unittest.TestCase):
    def setUp(self):
        self.config = server.load_settings(TEMPLATE)
        index = patch.object(local_check, 'check_index', return_value=SimpleNamespace(index=SimpleNamespace(ntotal=4658)))
        index.start()
        self.addCleanup(index.stop)

    def test_cloud_model_and_algorithms_unchanged(self):
        original = json.loads((ROOT / 'experiments/configs/final_benchmark/07_lightning_final_integrated.json')
                              .read_text(encoding='utf-8-sig'))
        original.pop('benchmark')
        original.update(device='cpu', precision='fp32')
        self.assertEqual(self.config, original)

    def test_preflight_real_faq_and_index_presence_without_model_loading(self):
        with patch.object(local_check, 'inference_identity', return_value={
                'content_sha256': self.config['faq']['bge_content_sha256']}), \
                patch.dict(os.environ, {'NVIDIA_API_KEY': ''}):
            result = local_check.check(TEMPLATE)
        self.assertEqual(result['faq_count'], 138)
        self.assertFalse(result['models_loaded'])
        self.assertFalse(result['key_configured'])
        self.assertNotIn('benchmark', self.config)

    def test_wrong_bge_identity_is_refused(self):
        with patch.object(local_check, 'inference_identity', return_value={'content_sha256': 'wrong'}):
            with self.assertRaisesRegex(ValueError, 'BGE identity differs'):
                local_check.check(TEMPLATE)

    def test_benchmark_config_is_refused_for_interactive_site(self):
        with self.assertRaisesRegex(ValueError, 'WITHOUT benchmark'):
            local_check.check(ROOT / 'experiments/configs/final_benchmark/07_lightning_final_integrated.json')

    def test_missing_index_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            config = deepcopy(self.config)
            config['knowledge_index'] = directory
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            with patch.object(local_check, 'inference_identity', return_value={
                    'content_sha256': config['faq']['bge_content_sha256']}):
                with self.assertRaisesRegex(ValueError, 'Missing existing Dense Index'):
                    local_check.check(path)

    def test_preflight_never_prints_secret(self):
        with patch.object(local_check, 'inference_identity', return_value={
                'content_sha256': self.config['faq']['bge_content_sha256']}), \
                patch.dict(os.environ, {'NVIDIA_API_KEY': 'TEST_SECRET_NOT_REAL'}):
            result = local_check.check(TEMPLATE)
        self.assertTrue(result['key_configured'])
        self.assertNotIn('TEST_SECRET_NOT_REAL', json.dumps(result))

    def test_local_launch_ports_and_speech_check(self):
        backend = next(ROOT.glob('*FastAPI.cmd')).read_text(encoding='utf-8')
        website = next((ROOT / 'web').glob('*/scu_site/settings.py')).parents[1]
        texts = [p.read_text(encoding='utf-8') for p in website.glob('*Django.cmd')]
        text = next(t for t in texts if 'FASTAPI_BASE_URL=http://127.0.0.1:8001' in t)
        self.assertIn('--port 8001', backend)
        self.assertIn('--listen=127.0.0.1:2330', text)
        self.assertIn('speech_check --require-azure', text)
        self.assertNotIn('--synthesize', text)


if __name__ == '__main__':
    unittest.main()
