"""Cloud transport + shared local routing, with synthetic resources and no network/GPU."""
from copy import deepcopy
import csv
import io
import json
import os
import sys
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock, patch
import urllib.error

import faiss
import numpy as np
from langchain_core.documents import Document

from baseline_api import cloud, server
from baseline_api.integrated_chat import IntegratedQA
from experiments.shared.a0_adapter import A0Adapter
from experiments.baselines.rag_baseline import prompts

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/integrated_baseline_v1.cloud.groq.json'


def completion(answer='完整的繁體中文回答。', finish='stop'):
    return dict(choices=[dict(message=dict(content=answer), finish_reason=finish)],
                usage=dict(completion_tokens=12))


def response(value):
    stream = io.BytesIO(json.dumps(value, ensure_ascii=False).encode('utf-8'))
    stream.status = 200
    return stream


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.config = server.load_settings(CONFIG)
        self.config.update(device='cpu', precision='fp32')
        p = patch.dict(os.environ, {'GROQ_API_KEY': 'mock-secret-never-a-real-key',
                                    'NVIDIA_API_KEY': 'mock-nvidia-key'})
        p.start(); self.addCleanup(p.stop)
        def measured(fn, *args, **kwargs):
            start=time.perf_counter()
            result=fn(*args, **kwargs)
            return result,time.perf_counter()-start
        for name in ('experiments.shared.a0_adapter.measured','baseline_api.integrated_chat.measured'):
            p=patch(name,measured);p.start();self.addCleanup(p.stop)
        self.llm = cloud.CloudLLM(self.config)
        self.llm.opener = Mock()
        self.llm.opener.open.side_effect = lambda *a, **kw: response(completion())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def messages(self):
        return self.llm.prepare_prompt('完整參考資料', '完整問題？', 'baseline_senior')

    def adapter(self):
        # Actual A0 constructor and actual RAGPipeline; only model/index I/O are substituted.
        root = Path(self.temp.name)
        for name in ('bge', 'knowledge_index'):
            path = root/name
            path.mkdir(exist_ok=True)
            (path/'config.json').write_text('{}')
        for name in ('index.faiss', 'index.pkl'):
            (root/'knowledge_index'/name).write_bytes(b'controlled CPU fixture')
        config = dict(self.config, bge=str(root/'bge'), knowledge_index=str(root/'knowledge_index'))
        bge = N(max_seq_length=512, eval=lambda: None, get_sentence_embedding_dimension=lambda: 2,
                tokenizer=lambda q, **kw: {'input_ids':[1,2]},
                encode=lambda *a, **kw: np.array([[1.,0.]],dtype=np.float32))
        document = Document(page_content='可追溯的系務資訊。', metadata={'source_file':'Type1 fixture'})
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1.,0.]],dtype=np.float32))
        store = N(index=index, docstore=[document], index_to_docstore_id={0:0}, load=lambda: True,
                  similarity_search=Mock(return_value=([document],[.99])))
        embedding = Mock(return_value=bge)
        model=Mock(side_effect=AssertionError('No Target or Draft'))
        tokenizer=Mock(side_effect=AssertionError('No Llama tokenizer'))
        class Embedder:
            def encode(self,query):return np.array([[1.,0.]],dtype=np.float32)
        modules={'sentence_transformers':N(SentenceTransformer=embedding),
                 'torch':N(float32='fp32',float16='fp16',bfloat16='bf16',manual_seed=lambda s:None,
                           cuda=N(is_available=lambda:False)),
                 'transformers':N(AutoModelForCausalLM=N(from_pretrained=model),AutoTokenizer=N(from_pretrained=tokenizer)),
                 'experiments.shared.embeddings':N(BGEM3Embedder=Embedder),
                 'experiments.shared.vector_store':N(FAISSVectorStore=Mock(return_value=store)),
                 'experiments.shared.llm_loader':N(LLMLoader=type('LLMLoader',(),{}))}
        with patch.dict(sys.modules,modules):
            adapter = A0Adapter(root, config, llm_factory=lambda c:self.llm)
        embedding.assert_called_once()
        model.assert_not_called(); tokenizer.assert_not_called()
        self.assertNotIn('model', adapter.paths)
        self.assertEqual(adapter.pipeline.top_k,5)
        return adapter

    def integrated(self):
        adapter = self.adapter()
        faq = N(identity={'faq':{'input_sha256':{}}},
                match_only=lambda q, **kw: ('FAQ固定答案', {'faq_accepted':True}) if q=='FAQ' else
                                          (None, {'faq_accepted':False}))
        with patch('baseline_api.cloud.create_cloud_adapter', return_value=adapter) as factory, \
                patch('baseline_api.integrated_chat.FAQFallback', return_value=faq), \
                patch('baseline_api.integrated_chat.ResourceGuard', return_value=N(verify=lambda:None,close=lambda:None)), \
                patch('baseline_api.speculative.SpeculativeA0', side_effect=AssertionError('No SD initialization')):
            engine = IntegratedQA(ROOT,adapter.config)
        factory.assert_called_once()
        return engine

    def test_both_providers_send_full_shared_messages_and_explicit_parameters(self):
        for provider in ('groq','nvidia'):
            config=server.load_settings(ROOT/f'experiments/configs/integrated_baseline_v1.cloud.{provider}.json')
            llm=cloud.CloudLLM(config)
            llm.opener=Mock()
            llm.opener.open.return_value=response(completion())
            self.assertEqual(llm.generate(self.messages()),'完整的繁體中文回答。')
            req=llm.opener.open.call_args.args[0]
            payload=json.loads(req.data)
            self.assertEqual(payload['messages'],prompts.build_messages('完整參考資料','完整問題？'))
            self.assertEqual(payload['messages'][0]['content'],prompts.SENIOR_SYSTEM_PROMPT)
            self.assertEqual(payload['model'],config['cloud']['model'])
            self.assertEqual(payload['max_completion_tokens' if provider=='groq' else 'max_tokens'],256)
            self.assertFalse(payload['stream'])
            self.assertEqual(payload['temperature'],0)
            self.assertEqual(llm.last['output_token_count'],12)
            self.assertNotIn(os.environ[llm.env_name],json.dumps(llm.identity))

    def test_missing_key_and_unsupported_parameters_are_explicit(self):
        with patch.dict(os.environ,{},clear=True), self.assertRaisesRegex(ValueError,'GROQ_API_KEY'):
            cloud.CloudLLM(self.config)
        with patch.dict(os.environ,{},clear=True), \
                patch('experiments.shared.a0_adapter.A0Adapter') as constructor:
            with self.assertRaisesRegex(ValueError,'GROQ_API_KEY'):
                cloud.create_cloud_adapter(ROOT,self.config)
            constructor.assert_not_called()
        for key,value in [('seed',42),('do_sample',False),('top_k',50),('api_key','forbidden')]:
            bad=deepcopy(self.config)
            bad['cloud']['generation'][key]=value
            with self.assertRaises(ValueError): cloud.validate_cloud(bad)
        bad=deepcopy(self.config);bad['model']='do not load'
        with self.assertRaises(ValueError):cloud.validate_cloud(bad)

    def test_real_a0_initialization_and_rag_keep_context_without_loading_llama(self):
        adapter=self.adapter()
        answer,detail=adapter.answer('完整問題？',query_vector=np.array([[1.,0.]],dtype=np.float32))
        self.assertEqual(answer,'完整的繁體中文回答。')
        self.assertIsNone(detail['input_tokens'])  # Never invent remote tokenizer measurements.
        payload=json.loads(self.llm.opener.open.call_args.args[0].data)
        self.assertEqual(payload['messages'],prompts.build_messages(
            prompts.create_context_from_documents([Document(page_content='可追溯的系務資訊。',metadata={'source_file':'Type1 fixture'})]),
            '完整問題？'))
        self.assertEqual(detail['cloud']['output_token_count'],12)
        self.assertFalse(detail['truncated'])

    def test_http_shared_faq_cache_rag_and_independent_history(self):
        from fastapi.testclient import TestClient
        engine=self.integrated()
        with patch.object(server,'ROOT',Path(self.temp.name)), \
                patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    health=client.get('/health')
                    if health.status_code==200:break
                    time.sleep(.01)
                self.assertEqual(health.status_code,200,health.text)
                self.assertEqual(health.json()['api_mode'],'integrated_cloud')
                self.assertTrue(health.json()['api_key_configured'])
                self.assertEqual(health.json()['loaded_prompt_version'],'baseline_senior')
                self.assertFalse(health.json()['speculative_decoding_enabled'])
                faq=client.post('/chat',json={'question':'FAQ'})
                self.assertEqual(faq.json()['answer_source'],'faq')
                self.llm.opener.open.assert_not_called()
                rag=client.post('/chat',json={'question':'問題'})
                self.assertEqual(rag.status_code,200,rag.text)
                self.assertEqual(rag.json()['answer'],'完整的繁體中文回答。')
                self.assertEqual(rag.json()['answer_source'],'rag')
                self.assertTrue(rag.json()['cache_saved'])
                self.assertIsNone(rag.json()['speculative'])
                self.assertGreater(rag.json()['cloud']['request_seconds'],0)
                cached=client.post('/chat',json={'question':'問題'})
                self.assertEqual(cached.json()['answer_source'],'cache')
                self.assertIsNone(cached.json()['cloud']['request_seconds'])
                self.llm.opener.open.assert_called_once()
        history=Path(self.temp.name)/'experiments/results/api_logs/v6_cloud_chat_history.csv'
        with history.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
        self.assertEqual(rows[0],server.CLOUD_CSV_COLUMNS)
        self.assertEqual(rows[2][2],'RAG + Cloud API')
        self.assertEqual(rows[2][8],'')  # No Greedy verification.
        self.assertEqual(rows[2][-1],'12')
        self.assertEqual(rows[1][7:9],['',''])
        self.assertEqual(rows[3][7:9],['',''])
        self.assertEqual(len(list(history.parent.glob('*.csv'))),1)

    def test_errors_never_pollute_cache_and_can_retry_a_later_request(self):
        engine=self.integrated()
        cases=[(TimeoutError(),'cloud_timeout'),
               (urllib.error.URLError('offline'),'cloud_connection'),
               (urllib.error.HTTPError('https://fixture',400,'bad',{},io.BytesIO(b'private provider error')),'cloud_http_400'),
               (urllib.error.HTTPError('https://fixture',429,'busy',{},io.BytesIO(b'private provider error')),'cloud_http_429'),
               (response(completion('')),'cloud_empty_answer'),
               (response({}),'cloud_invalid_completion')]
        for failure,code in cases:
            with self.subTest(code=code):
                self.llm.opener.open.side_effect=failure if isinstance(failure,Exception) else None
                self.llm.opener.open.return_value=failure
                with self.assertRaisesRegex(cloud.CloudError,code):engine.answer('問題')
                self.assertEqual(len(engine.cache.cache.entries),0)
        self.llm.opener.open.side_effect=lambda *a,**kw:response(completion())
        _,detail=engine.answer('問題')
        self.assertEqual(detail['answer_source'],'rag')
        self.assertTrue(detail['cache']['saved'])

    def test_http_cloud_failure_is_not_an_answer_and_service_remains_ready(self):
        from fastapi.testclient import TestClient
        engine=self.integrated()
        self.llm.opener.open.side_effect=TimeoutError()
        with patch.object(server,'ROOT',Path(self.temp.name)), \
                patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    health=client.get('/health')
                    if health.status_code==200:break
                    time.sleep(.01)
                with self.assertLogs('baseline_api',level='ERROR') as logs:
                    failed=client.post('/chat',json={'question':'問題'})
                self.assertEqual(failed.status_code,504)
                self.assertFalse(failed.json()['success'])
                self.assertEqual(failed.json()['answer'],'')
                self.assertEqual(failed.json()['error'],'cloud_timeout_not_retried')
                self.assertNotIn(os.environ['GROQ_API_KEY'],'\n'.join(logs.output))
                self.assertEqual(client.get('/health').status_code,200)
                self.assertEqual(len(engine.cache.cache.entries),0)
                history=Path(self.temp.name)/'experiments/results/api_logs/v6_cloud_chat_history.csv'
                with history.open(encoding='utf-8-sig',newline='') as f:self.assertEqual(len(list(csv.reader(f))),1)
                self.llm.opener.open.side_effect=lambda *a,**kw:response(completion())
                self.assertEqual(client.post('/chat',json={'question':'問題'}).status_code,200)

    def test_only_429_has_one_bounded_retry_and_body_is_not_logged(self):
        self.llm.options['max_retries']=1
        self.llm.opener.open.side_effect=[urllib.error.HTTPError('https://fixture',429,'busy',{'Retry-After':'0'},io.BytesIO(b'private')),response(completion())]
        self.llm.generate(self.messages())
        self.assertEqual(self.llm.opener.open.call_count,2)
        self.assertEqual(self.llm.last['attempts'],2)
        self.llm.opener.open.reset_mock()
        self.llm.opener.open.side_effect=TimeoutError()
        with self.assertRaises(cloud.CloudError):self.llm.generate(self.messages())
        self.llm.opener.open.assert_called_once()

    def test_groq_request_url_headers_model_parameters_and_process_environment(self):
        self.llm.options['model']='openai/gpt-oss-20b'
        with patch.dict(os.environ,{'GROQ_API_KEY':'  mock-process-key  '}):
            self.llm.generate(self.messages())
        request=self.llm.opener.open.call_args.args[0]
        headers={k.lower():v for k,v in request.header_items()}
        self.assertEqual(request.full_url,'https://api.groq.com/openai/v1/chat/completions')
        self.assertEqual(request.get_method(),'POST')
        self.assertEqual(headers['authorization'],'Bearer mock-process-key')
        self.assertEqual(headers['accept'],'application/json')
        self.assertEqual(headers['content-type'],'application/json')
        self.assertEqual(headers['user-agent'],'SCU-Kebbi-V6/1.0')
        self.assertNotIn('Python-urllib',headers['user-agent'])
        payload=json.loads(request.data)
        self.assertEqual(payload,dict(model='openai/gpt-oss-20b',messages=self.messages(),stream=False,
                                      temperature=0,top_p=1,max_completion_tokens=256))
        self.assertEqual(self.llm.env_name,'GROQ_API_KEY')

    def test_403_401_400_429_preserve_safe_provider_error_without_credentials(self):
        for status in (403,401,400,429):
            with self.subTest(status=status):
                body=dict(error=dict(code='permission_denied' if status==403 else 'test_error',
                                     type='invalid_request_error',message='Request denied for this model.'))
                self.llm.opener.open.reset_mock()
                self.llm.opener.open.side_effect=urllib.error.HTTPError('https://fixture',status,'failed',{},
                    io.BytesIO(json.dumps(body).encode()))
                with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
                    with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
                error=caught.exception
                self.assertEqual(error.diagnostic['http_status'],status)
                self.assertEqual(error.diagnostic['provider_message'],'Request denied for this model.')
                self.assertEqual(error.diagnostic['provider_type'],'invalid_request_error')
                self.assertEqual(error.diagnostic['api_key_env'],'GROQ_API_KEY')
                self.assertTrue(error.diagnostic['api_key_configured'])
                text=json.dumps(error.diagnostic)+'\n'.join(logs.output)
                self.assertNotIn(os.environ['GROQ_API_KEY'],text)
                self.assertNotIn('Authorization',text)
                self.assertNotIn('Bearer',text)
                for message in self.messages():self.assertNotIn(message['content'],text)
                self.llm.opener.open.assert_called_once()

    def test_error_redaction_prompt_echo_html_and_log_injection(self):
        secret=os.environ['GROQ_API_KEY']
        cases=[dict(error=dict(code='unsafe',message='Invalid token '+secret+' Bearer hidden-token gsk_othersecret')),
               dict(error=dict(message='Authorization: Bearer hidden-token')),
               dict(error=dict(message='Input rejected: '+self.messages()[0]['content'])),
               dict(error=dict(message='Input rejected: '+self.messages()[1]['content'])),
               dict(error=dict(message='Input rejected: '+json.dumps(self.messages(),ensure_ascii=False))),
               dict(error=dict(message='Denied\r\nfor model.'),request_headers={'Authorization':'Bearer '+secret},
                    messages=self.messages())]
        for body in cases:
            diagnostic=cloud.provider_error(json.dumps(body,ensure_ascii=False).encode(),self.messages(),secret)
            text=json.dumps(diagnostic,ensure_ascii=False)
            for forbidden in (secret,'hidden-token','gsk_othersecret','Authorization',* [m['content'] for m in self.messages()]):
                self.assertNotIn(forbidden,text)
            self.assertNotIn('\n',diagnostic.get('provider_message') or '')
        html=('<html>error code: 1010 '+secret+self.messages()[0]['content']+'</html>').encode()
        diagnostic=cloud.provider_error(html,self.messages(),secret)
        self.assertEqual(diagnostic['provider_code'],'1010')
        self.assertNotIn(secret,json.dumps(diagnostic))
        self.assertNotIn('<html>',json.dumps(diagnostic))
        generic=cloud.provider_error(b'<html>not a JSON error</html>',self.messages(),secret)
        self.assertIn('omitted',generic['provider_message'])

    def test_http_403_diagnostic_reaches_existing_client_without_changing_error_contract(self):
        from fastapi.testclient import TestClient
        from baseline_api import chat
        engine=self.integrated()
        body=dict(error=dict(code='permission_denied',type='permission_error',message='Model permission denied.'))
        self.llm.opener.open.side_effect=urllib.error.HTTPError('https://fixture',403,'failed',{},
            io.BytesIO(json.dumps(body).encode()))
        with patch.object(server,'ROOT',Path(self.temp.name)), \
                patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    if client.get('/health').status_code==200:break
                    time.sleep(.01)
                with self.assertLogs('baseline_api',level='WARNING') as logs:
                    failed=client.post('/chat',json={'question':'問題'})
                self.assertEqual(failed.status_code,502)  # Upstream 403, not local client authorization failure.
                self.assertEqual(failed.json()['error'],'cloud_http_403')
                self.assertFalse(failed.json()['success'])
                self.assertEqual(failed.json()['answer'],'')
                self.assertEqual(failed.json()['cloud_error']['http_status'],403)
                self.assertEqual(len(engine.cache.cache.entries),0)
                self.assertEqual(client.get('/health').status_code,200)
                self.assertNotIn(os.environ['GROQ_API_KEY'],'\n'.join(logs.output))
        error=urllib.error.HTTPError('http://127.0.0.1:8000/chat',502,'failed',{},io.BytesIO(failed.content))
        with patch.object(chat.urllib.request,'urlopen',side_effect=error):
            with self.assertRaises(chat.ChatError) as caught:chat.ask('問題')
        self.assertIn('permission_denied',str(caught.exception))
        self.assertIn('Model permission denied.',str(caught.exception))
        self.assertNotIn(os.environ['GROQ_API_KEY'],str(caught.exception))

    def test_length_limited_answers_are_returned_but_not_cached(self):
        engine=self.integrated()
        self.llm.opener.open.side_effect=lambda *a,**kw:response(completion(finish='length'))
        answer,detail=engine.answer('問題')
        self.assertEqual(answer,'完整的繁體中文回答。')
        self.assertFalse(detail['cache']['saved'])
        self.assertEqual(len(engine.cache.cache.entries),0)

    def test_existing_interactive_client_displays_cloud_metadata_without_changing_answer(self):
        from baseline_api import chat
        answer='完整回答，保留原文。\n第二行也不修改。'
        result=dict(answer=answer,answer_source='rag',latency_seconds=1.23456,
                    cloud=dict(provider='groq',model='fixture-model',request_seconds=.98765))
        with patch('builtins.input',side_effect=['完整問題？','exit']), \
                patch.object(chat,'ask',return_value=result) as ask, patch('sys.stdout',new_callable=io.StringIO) as out:
            chat.interact('http://127.0.0.1:8000',180)
        ask.assert_called_once_with('完整問題？','http://127.0.0.1:8000',180)
        self.assertIn(answer,out.getvalue())
        self.assertIn('RAG＋Cloud API',out.getvalue())
        self.assertIn('groq / fixture-model',out.getvalue())
        self.assertIn('0.9877',out.getvalue())


if __name__=='__main__':unittest.main()
