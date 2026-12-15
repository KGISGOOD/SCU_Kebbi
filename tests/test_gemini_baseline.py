"""No-network tests for the Gemini adapter and its dense RAG path."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import faiss
import numpy as np
from langchain_core.documents import Document

from baseline_api import gemini, server
from baseline_api.cloud import CloudError
from baseline_api.integrated_chat import IntegratedQA
from experiments.baselines.rag_baseline.pipeline import RAGPipeline
from experiments.baselines.rag_baseline.prompts import build_messages, create_context_from_documents
from experiments.shared.a0_adapter import A0Adapter
from experiments.shared.vector_store import FAISSVectorStore

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/final_benchmark/gemini_rag_baseline.json'
with patch.object(sys, 'path', [str(ROOT / 'tests/final_benchmark'), *sys.path]):
    import run_benchmark as runner


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.config = server.load_settings(CONFIG)
        self.client = Mock()
        self.client.invoke.return_value = SimpleNamespace(
            content=[{'type': 'reasoning', 'reasoning': 'discard'}, {'type': 'text', 'text': '答案'}],
            usage_metadata={'output_tokens': 9, 'output_token_details': {'reasoning': 3}},
            response_metadata={'finish_reason': 'STOP'},
        )
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'mock-private-key'}), \
                patch.object(gemini, 'create_client', return_value=self.client), \
                patch.object(gemini, 'version', return_value='mock-version'):
            self.llm = gemini.GeminiLLM(self.config)

    def test_real_faiss_top_five_context_and_no_faq_cache(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0], [.9, 0], [.8, 0], [.7, 0], [.6, 0], [.5, 0]], dtype=np.float32))
        store = FAISSVectorStore.__new__(FAISSVectorStore)
        store.index = Mock(wraps=index)
        store.docstore = [Document(page_content=f'片段 {i}', metadata={'source_file': f'檔案 {i}'})
                          for i in range(6)]
        store.index_to_docstore_id = {i: i for i in range(6)}
        embedder = Mock()
        embedder.encode.return_value = np.array([[1, 0]], dtype=np.float32)
        adapter = A0Adapter.__new__(A0Adapter)
        adapter.config, adapter.identity, adapter.embedder, adapter.llm = self.config, {}, embedder, self.llm
        adapter.validate_query = Mock()
        adapter.pipeline = RAGPipeline(store, embedder, self.llm, top_k=5)
        with patch('baseline_api.cloud.create_cloud_adapter', return_value=adapter), \
                patch('baseline_api.integrated_chat.ResourceGuard'), \
                patch('baseline_api.integrated_chat.FAQFallback') as faq, \
                patch('baseline_api.integrated_chat.ReviewedCacheA0') as cache:
            answer, detail = IntegratedQA(ROOT, self.config).answer('問題？')
        faq.assert_not_called()
        cache.assert_not_called()
        embedder.encode.assert_called_once_with('問題？')
        self.assertEqual(store.index.search.call_args.args[1], 5)
        expected = build_messages(create_context_from_documents(store.docstore[:5]), '問題？')
        self.assertEqual(self.client.invoke.call_args.args[0], expected)
        self.assertEqual(self.client.invoke.call_args.kwargs['http_options'],
                         {'timeout': 60000, 'retry_options': {'attempts': 1}})
        self.assertEqual((answer, detail['answer_source']), ('答案', 'rag'))
        self.assertEqual(detail['cloud']['output_token_count'], 9)
        self.assertEqual(detail['cloud']['reasoning_tokens'], 3)
        self.assertGreaterEqual(detail['rag_detail']['retrieval_seconds'], 0)
        row = runner.success_row({'provider': 'gemini', 'model_id': gemini.MODEL, 'decoding': 'Cloud',
                                  'faq_enabled': False, 'cache_enabled': False}, {
            'success': True, 'answer': answer, 'answer_source': detail['answer_source'],
            'cloud': detail['cloud'], 'benchmark': {'session': 'test', 'sequence': 1},
            'stage_timings': detail['rag_detail'],
        }, 'test', 1)
        self.assertEqual((row['answer_source'], row['output_tokens'], row['http_status']), ('rag', 9, 200))

    def test_missing_key_before_client_creation(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(gemini, 'create_client') as client:
            with self.assertRaisesRegex(ValueError, 'GEMINI_API_KEY'):
                gemini.GeminiLLM(self.config)
            client.assert_not_called()

    def test_sanitized_errors_and_retry_policy(self):
        for status, expected, confirmed, retry in ((403, 'cloud_http_403', True, False),
                                                   (404, 'cloud_http_404', True, False),
                                                   (429, 'cloud_http_429', True, True),
                                                   (503, 'cloud_http_503', True, True),
                                                   (504, 'cloud_timeout_not_retried', False, False)):
            with self.subTest(status=status):
                error = RuntimeError('mock-private-key and sensitive request')
                error.code = status
                error.response = SimpleNamespace(headers={'Retry-After': '12'})
                self.client.invoke.side_effect = error
                with self.assertRaises(CloudError) as caught:
                    self.llm.generate(build_messages('context', 'question'))
                failure = caught.exception
                self.assertEqual(failure.code, expected)
                self.assertNotIn('mock-private-key', str(failure.diagnostic))
                record, safe, should_retry, delay = runner.failure_row({'provider': 'gemini'},
                    runner.GroqHTTPError(failure.status, {'error': failure.code, 'cloud_error': failure.diagnostic}))
                self.assertEqual((safe, should_retry), (confirmed, retry))
                self.assertNotIn('answer', record)
                self.assertIsNone(self.llm.last)
                if retry:
                    self.assertEqual(delay, 12)

    def test_empty_output_and_unreported_metadata(self):
        response = self.client.invoke.return_value
        response.content = [{'type': 'reasoning', 'reasoning': 'not visible'}]
        with self.assertRaisesRegex(CloudError, 'cloud_empty_answer'):
            self.llm.generate(build_messages('context', 'question'))
        response.content = 'visible'
        response.usage_metadata = None
        response.response_metadata = {}
        self.assertEqual(self.llm.generate(build_messages('context', 'question')), 'visible')
        self.assertIsNone(self.llm.last['output_token_count'])
        self.assertIsNone(self.llm.last['finish_reason'])

    def test_existing_benchmark_configs_and_equal_rag_settings(self):
        for experiment in runner.EXPERIMENTS:
            manifest, _, model, config = runner.experiment(experiment, None, None)
            self.assertEqual(server.load_settings(
                CONFIG.with_name(model['server'] + '.json')), config, manifest['name'])
        _, _, _, config = runner.experiment('gemini_rag_baseline', None, None)
        lightning = server.load_settings(CONFIG.with_name('03_cloud_lightning.json'))
        self.assertEqual(config, dict(lightning, cloud=config['cloud']))

    def test_runner_writes_only_gemini_preview_and_resumes_without_reposting(self):
        args = SimpleNamespace(experiment='gemini_rag_baseline', model=None, server_config=None,
                               smoke_only=False, reuse_lightning=False, limit=1, resume=False,
                               interval=0, timeout=180, base_url='http://localhost')
        metadata = {'session': 'a' * 32, 'completed': 0, 'prompt_sha256': 'prompt',
                    'resource_sha256': 'resources', 'rag_sha256': 'rag', 'comparison_sha256': 'comparison'}
        response = {'success': True, 'answer': '答案', 'answer_source': 'rag',
                    'benchmark': {'session': metadata['session'], 'sequence': 1},
                    'stage_timings': {'retrieval_seconds': 0.2},
                    'cloud': {'provider': 'gemini', 'model': gemini.MODEL}}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with patch.object(runner, 'OUTPUT', output), patch.object(runner, 'health', return_value=metadata), \
                    patch.object(runner, 'groq_http_json', return_value=response) as http:
                runner.run(args)
                args.resume = True
                metadata['completed'] = 1
                runner.run(args)
            http.assert_called_once()
            self.assertEqual(http.call_args.kwargs['headers']['X-Benchmark-Sequence'], '1')
            directory = output / 'gemini_rag_baseline/first_1'
            rows = runner.read_csv(directory / 'gemini_rag_baseline.csv', list(runner.FIELDS))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][runner.FIELDS.index('question_number')], '1')
            self.assertEqual(rows[0][runner.FIELDS.index('answer_source')], 'rag')
            self.assertEqual(list(output.glob('*.csv')), [])
