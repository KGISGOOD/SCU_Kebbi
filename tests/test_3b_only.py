"""Pure 3B baseline contracts: real shared routing, synthetic models, no GPU."""
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock, patch

from baseline_api import server, speculative
from baseline_api.integrated_chat import IntegratedQA
from experiments.algorithms.speculative_decoding import engine as engine_module
from experiments.baselines.rag_baseline import prompts
import test_sd_fallback as fixture
from test_run_v6_questions import runner

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/integrated_baseline_v1.3b_only.json'


class GenerationConfig(N):
    def update(self, **kwargs):
        self.__dict__.update(kwargs)
    def get_generation_mode(self, **kwargs):
        return N(value='greedy_search')
    def to_dict(self):
        return dict(self.__dict__)


class ThreeBTests(unittest.TestCase):
    def setUp(self):
        fixture.FallbackTests.setUp(self)
        self.config = json.loads(CONFIG.read_text(encoding='utf-8'))
        self.wrapper.options = self.config['speculative']
        self.wrapper.config = dict(self.config, device='cpu')
        original = self.wrapper.engine.generate
        def generate(snapshot, inputs, version, *args):
            self.assertEqual(version, 'SD0')
            result = original(snapshot, inputs, version, *args)
            result['generation_mode'] = 'greedy_search'
            return result
        self.wrapper.engine.generate = generate
        self.wrapper.engine.draft = self.wrapper.engine.draft_path = None

    def integrated(self):
        result = IntegratedQA.__new__(IntegratedQA)
        result.adapter, result.cache, result.guard = self.wrapper, self.cache, self.guard
        result.identity = {'fixture': True}
        result.close = lambda: None
        result.faq = N(match_only=lambda q, **kw: ('FAQ answer', {'faq_accepted': True}) if q == 'FAQ'
                       else (None, {'faq_accepted': False}))
        return result

    def test_config_differs_only_in_generation_mode_and_rejects_draft(self):
        config = server.load_settings(CONFIG)
        old = server.load_settings(fixture.CONFIG)
        self.assertEqual({k:v for k,v in config.items() if k!='speculative'},
                         {k:v for k,v in old.items() if k!='speculative'})
        for update in [dict(enabled=True), dict(verify_greedy=True), dict(draft_model='must_not_load'),
                       dict(draft_tokens=4), dict(draft_tokens=False)]:
            bad = deepcopy(config)
            bad['speculative'].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                speculative.validate_speculative(bad)

    def test_adapter_explicitly_disables_draft_loading_and_resource_path(self):
        self.wrapper.base.llm = N(generate=lambda p: None)
        self.wrapper.engine.identity = {'fixture': True}
        with patch.object(speculative, 'A0Adapter', return_value=self.wrapper.base) as base, \
                patch.object(speculative, 'SDEngine', return_value=self.wrapper.engine) as engine, \
                patch('experiments.algorithms.speculative_decoding.compatibility.check_api', return_value={}):
            adapter = speculative.SpeculativeA0(ROOT, self.config)
        self.assertEqual(base.call_count, 1)
        self.assertEqual(engine.call_count, 1)
        self.assertIs(engine.call_args.kwargs['with_draft'], False)
        self.assertNotIn('draft_model', adapter.paths)
        self.assertEqual(adapter.identity['speculative_mode'], '3b_only')

    def test_real_engine_no_draft_constructor_never_loads_a_model(self):
        # Target was already loaded by A0Adapter; the engine must load nothing more.
        target = N(config=N(model_type='llama'),
                   generation_config=GenerationConfig(disable_compile=False),
                   parameters=lambda: iter([N(numel=lambda: 42, dtype='float16')]))
        tokenizer = N(pad_token_id=9, eos_token_id=9)
        adapter = N(llm=N(model=target, tokenizer=tokenizer, torch_dtype='float16'), source_hashes={'model':'fixture'},
                    identity={'fixture':True}, verify_sources=lambda: None)
        loader = Mock(side_effect=AssertionError('No model or Draft tokenizer may load'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'target'
            path.mkdir()
            (path/'config.json').write_text(json.dumps(dict(model_type='llama', hidden_size=3072,
                                                          num_hidden_layers=28)), encoding='utf-8')
            config = dict(self.config, model=str(path), draft_model=None, standard_draft_tokens=0)
            with patch.object(engine_module, 'check_api', return_value={}), \
                    patch.object(engine_module, 'tokenizer_identity', return_value={}), \
                    patch.dict(sys.modules, {'transformers': N(AutoModelForCausalLM=N(from_pretrained=loader),
                                                               AutoTokenizer=N(from_pretrained=loader))}):
                engine = engine_module.SDEngine(ROOT, config, with_draft=False, adapter=adapter)
        loader.assert_not_called()
        self.assertIsNone(engine.draft)
        self.assertIsNone(engine.draft_path)
        self.assertEqual(engine.generation.max_new_tokens, self.config['max_new_tokens'])
        self.assertEqual((engine.generation.do_sample, engine.generation.num_beams,
                          engine.generation.eos_token_id, engine.generation.pad_token_id), (False,1,9,9))

    def test_single_greedy_preserves_prompt_tokens_and_returns_no_sd_metrics(self):
        answer, detail = self.wrapper.answer('q')
        self.assertEqual(answer, 'Target answer')
        self.assertEqual([call[0] for call in self.calls], ['SD0'])
        self.assertEqual(self.wrapper.engine.tokenizer.messages, prompts.build_messages('CPU evidence', 'q'))
        result = detail['speculative']
        self.assertFalse(result['used'])
        self.assertEqual(result['final_generation_source'], 'target_greedy')
        self.assertEqual(result['greedy_generation_seconds'], .2)
        self.assertIsNone(result['generation_seconds'])
        self.assertIsNone(result['greedy_verification_seconds'])
        self.assertEqual(result['output_token_count'], 3)
        self.assertEqual(result['draft_forward_calls'], 0)
        self.assertIsNone(result['paired_greedy'])

    def test_failed_empty_or_truncated_greedy_not_cached(self):
        self.fail_greedy = True
        with self.assertRaises(RuntimeError):
            self.cache.answer('q')
        self.fail_greedy = False
        self.empty_greedy = True
        with self.assertRaises(ValueError):
            self.cache.answer('q')
        self.empty_greedy = False
        self.greedy_truncated = True
        answer, detail = self.cache.answer('q')
        self.assertEqual(answer, 'Target answer')
        self.assertFalse(detail['saved'])
        self.assertFalse(self.cache.cache.entries)

    def test_http_faq_cache_rag_csv_and_no_other_history_created(self):
        from fastapi.testclient import TestClient
        engine = self.integrated()
        with tempfile.TemporaryDirectory() as folder, patch.object(server, 'ROOT', Path(folder)), \
                patch('baseline_api.integrated_chat.IntegratedQA', return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    health = client.get('/health')
                    if health.status_code == 200:
                        break
                    time.sleep(.01)
                self.assertEqual(health.status_code, 200, health.text)
                self.assertEqual(health.json()['api_mode'], runner.THREE_B_API)
                self.assertFalse(health.json()['speculative_decoding_enabled'])
                self.assertFalse(health.json()['greedy_verification_enabled'])
                with patch.object(self.cache, 'answer', wraps=self.cache.answer) as cached:
                    faq = client.post('/chat', json={'question':'FAQ'})
                    self.assertEqual(faq.json()['answer_source'], 'faq')
                    cached.assert_not_called()
                self.assertEqual(self.calls, [])
                rag = client.post('/chat', json={'question':'q'})
                self.assertEqual(rag.status_code, 200, rag.text)
                self.assertEqual(rag.json()['speculative']['final_generation_source'], 'target_greedy')
                self.assertTrue(rag.json()['cache_saved'])
                cache = client.post('/chat', json={'question':'q'})
                self.assertEqual(cache.json()['answer_source'], 'cache')
                self.assertEqual(cache.json()['answer'], rag.json()['answer'])
            history = Path(folder)/'experiments/results/api_logs/v6_3b_only_chat_history.csv'
            with history.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], server.THREE_B_CSV_COLUMNS)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[2][2], 'RAG + 3B Greedy')
            self.assertEqual(rows[2][7:9], ['', '0.2000'])
            self.assertEqual(rows[2][-1], '3')
            self.assertEqual(rows[1][6:9], ['', '', ''])
            self.assertEqual(rows[3][6:9], ['', '', ''])
            self.assertEqual(len(list(history.parent.glob('*.csv'))), 1)
        self.assertEqual([call[0] for call in self.calls], ['SD0'])


class ThreeBAPI:
    def __init__(self, history):
        self.history, self.posts = history, []
        self.mode = runner.THREE_B_API
        self.fail_at = None
    def __call__(self, url, method, endpoint, timeout, payload=None):
        if method == 'GET':
            return dict(status='ready', api_mode=self.mode, models_ready=True, accepting_requests=True,
                        greedy_verification_enabled=False, speculative_decoding_enabled=False)
        assert list(payload) == ['question']
        self.posts.append(payload['question'])
        if len(self.posts) == self.fail_at:
            raise TimeoutError('mock interrupted request')
        source = ('faq','rag','cache')[(len(self.posts)-1)%3]
        result = dict(used=False)
        greedy, tokens = '', ''
        if source == 'rag':
            greedy, tokens = '.234567', '31'
            result.update(final_generation_source='target_greedy', generation_mode='greedy_search', draft_model=None,
                          draft_forward_calls=0, generation_seconds=None, greedy_verification_seconds=None,
                          greedy_generation_seconds=float(greedy), greedy_verification_enabled=False)
        answer = '完整回答, "繁體中文"。'
        with self.history.open('a',encoding='utf-8',newline='') as f:
            csv.writer(f).writerow([payload['question'],answer, {'faq':'FAQ','cache':'Cache','rag':'RAG + 3B Greedy'}[source],
                                   '.001', '.002', '' if source=='faq' else '.001',
                                   '.003' if source=='rag' else '', '', greedy, '.001', '.245678', tokens])
        return dict(success=True,answer=answer,request_id=str(len(self.posts)),answer_source=source,
                    api_mode=self.mode,speculative=result)


class ThreeBRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        with patch.object(runner,'ROOT',self.root):
            self.mode,self.output,self.history = runner.run_paths(three_b_only=True)
            old = [runner.run_paths(),runner.run_paths(sd_only=True)]
        self.output.parent.mkdir(parents=True)
        self.history.parent.mkdir(parents=True)
        self.protected = {}
        for _, output, history in old:
            for path in (output,output.with_suffix('.state.json'),history):
                path.write_bytes(b'old data must remain unchanged')
                self.protected[path] = path.read_bytes()
        with self.history.open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerow(runner.THREE_B_HISTORY_HEADER)
        self.api = ThreeBAPI(self.history)
        self.plan = runner.questions(runner.ROOT/'tests/questions')
        for name in ('stdout','stderr'):
            p=patch('sys.'+name,new_callable=io.StringIO)
            p.start();self.addCleanup(p.stop)
    def run_plan(self,**kwargs):
        return runner.run(self.plan,self.output,self.history,'http://fixture',client=self.api,api_mode=self.mode,**kwargs)

    def test_complete_200_preserves_order_duplicates_and_other_versions(self):
        self.run_plan()
        rows=runner.read_csv(self.output,['問題分類']+runner.THREE_B_HISTORY_HEADER)
        self.assertEqual(len(rows),200)
        self.assertEqual([r[:2] for r in rows],[list(p) for p in self.plan])
        self.assertEqual(self.api.posts,[q for _,q in self.plan])
        self.assertEqual(rows[1][8:10],['','0.2346'])
        self.assertEqual(rows[1][-1],'31')
        self.assertTrue(all(len(r)==13 and r[8]=='' for r in rows))
        self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})

    def test_wrong_health_rejected_before_output(self):
        self.api.mode=runner.SD_ONLY_API
        with self.assertRaises(ValueError):self.run_plan()
        self.assertFalse(self.output.exists())
        self.assertEqual(self.api.posts,[])
        with self.assertRaises(ValueError):runner.run_paths(sd_only=True,three_b_only=True)

    def test_resume_keeps_prefix_and_requires_uncertain_retry_confirmation(self):
        self.plan=self.plan[:3]
        self.api.fail_at=2
        with self.assertRaises(TimeoutError):self.run_plan()
        header=['問題分類']+runner.THREE_B_HISTORY_HEADER
        first=runner.read_csv(self.output,header)[0]
        with self.assertRaises(ValueError):self.run_plan(resume=True)
        self.api.fail_at=None
        self.run_plan(resume=True,retry_uncertain=True)
        self.assertEqual(runner.read_csv(self.output,header)[0],first)
        self.assertEqual(len(runner.read_csv(self.output,header)),3)
        self.run_plan(restart=True)
        self.assertEqual(len(runner.read_csv(self.output,header)),3)
        self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})


if __name__ == '__main__':
    unittest.main()
