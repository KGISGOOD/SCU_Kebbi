"""Existing NVIDIA Cloud adapter and HTTP routing, no remote calls or GPU."""
import csv
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch
import urllib.error

from baseline_api import cloud, server, chat
import test_cloud as fixture

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/integrated_baseline_v1.cloud.nvidia.json'


class NvidiaCloudTests(unittest.TestCase):
    def setUp(self):
        fixture.CloudTests.setUp(self)
        self.config=server.load_settings(CONFIG)
        self.config.update(device='cpu',precision='fp32')
        self.llm=cloud.CloudLLM(self.config)
        self.llm.opener=Mock()
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion())

    adapter=fixture.CloudTests.adapter
    integrated=fixture.CloudTests.integrated
    messages=fixture.CloudTests.messages

    def test_nim_request_uses_nvidia_key_configured_model_max_tokens_and_same_full_prompt(self):
        self.llm.options['model']='configuration-selected-model'
        self.llm.generate(self.messages())
        request=self.llm.opener.open.call_args.args[0]
        headers={k.lower():v for k,v in request.header_items()}
        payload=json.loads(request.data)
        self.assertEqual(request.full_url,'https://integrate.api.nvidia.com/v1/chat/completions')
        self.assertEqual(headers['authorization'],'Bearer '+os.environ['NVIDIA_API_KEY'])
        self.assertEqual(payload['model'],'configuration-selected-model')
        self.assertEqual(payload['messages'],self.messages())
        self.assertEqual(payload['max_tokens'],self.config['max_new_tokens'])
        self.assertNotIn('max_completion_tokens',payload)
        self.assertNotIn('reasoning_effort',payload)
        self.assertEqual(self.llm.env_name,'NVIDIA_API_KEY')

    def test_documented_nvidia_gpt_oss_effort_is_optional_model_specific_and_configured(self):
        for model in ('openai/gpt-oss-20b','openai/gpt-oss-120b'):
            for effort in ('low','medium','high'):
                config=deepcopy(self.config)
                config['cloud']['model']=model
                config['cloud']['generation']['reasoning_effort']=effort
                llm=cloud.CloudLLM(config)
                llm.opener=Mock()
                llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion())
                llm.generate(self.messages())
                payload=json.loads(llm.opener.open.call_args.args[0].data)
                self.assertEqual(payload['model'],model)
                self.assertEqual(payload['reasoning_effort'],effort)
                self.assertEqual(payload['max_tokens'],config['max_new_tokens'])
                self.assertNotIn('max_completion_tokens',payload)
                self.assertEqual(payload['messages'],self.messages())

    def test_reasoning_parameter_not_silently_applied_to_unsupported_nvidia_models(self):
        bad=deepcopy(self.config)
        bad['cloud']['generation']['reasoning_effort']='low'
        with self.assertRaises(ValueError):cloud.validate_cloud(bad)
        bad['cloud']['model']='openai/gpt-oss-20b'
        for value in ('none','default','LOW',None,False):
            bad['cloud']['generation']['reasoning_effort']=value
            with self.subTest(value=value),self.assertRaises(ValueError):cloud.validate_cloud(bad)

    def test_original_nvidia_model_is_preserved_and_optional_gpt_oss_template_keeps_budget(self):
        original=server.load_settings(CONFIG)
        option=server.load_settings(ROOT/'experiments/configs/integrated_baseline_v1.cloud.nvidia.gpt_oss_20b.json')
        self.assertEqual(original['cloud']['model'],'meta/llama-3.1-8b-instruct')
        self.assertNotIn('reasoning_effort',original['cloud']['generation'])
        self.assertEqual(option['cloud']['model'],'openai/gpt-oss-20b')
        self.assertEqual(option['cloud']['generation']['reasoning_effort'],'low')
        self.assertEqual(option['max_new_tokens'],original['max_new_tokens'])

    def test_empty_nvidia_diagnostic_uses_actual_token_key_and_excludes_private_content(self):
        for content in (None,'',' \n '):
            result=fixture.completion(content,finish='length')
            result['usage']={'completion_tokens':256,'completion_tokens_details':{'reasoning_tokens':256}}
            result['choices'][0]['message']['reasoning_content']='PRIVATE_REASONING'
            self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
            with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
                with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
            diagnostic=caught.exception.diagnostic
            self.assertEqual(diagnostic['provider'],'nvidia')
            self.assertEqual(diagnostic['http_status'],200)
            self.assertEqual(diagnostic['finish_reason'],'length')
            self.assertEqual(diagnostic['completion_tokens'],256)
            self.assertEqual(diagnostic['reasoning_tokens'],256)
            self.assertEqual(diagnostic['max_tokens'],self.config['max_new_tokens'])
            self.assertNotIn('max_completion_tokens',diagnostic)
            self.assertIsNone(self.llm.last)
            text='\n'.join(logs.output)+json.dumps(diagnostic,ensure_ascii=False)
            for forbidden in (os.environ['NVIDIA_API_KEY'],'Authorization','PRIVATE_REASONING',
                              *[m['content'] for m in self.messages()]):
                self.assertNotIn(forbidden,text)

    def test_missing_usage_and_untrusted_stop_metadata_are_not_fabricated_or_logged(self):
        result=fixture.completion('',finish=os.environ['NVIDIA_API_KEY'])
        result.pop('usage')
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
        with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
            with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
        self.assertEqual(caught.exception.diagnostic['finish_reason'],'unrecognized')
        self.assertIsNone(caught.exception.diagnostic['completion_tokens'])
        self.assertIsNone(caught.exception.diagnostic['reasoning_tokens'])
        self.assertNotIn(os.environ['NVIDIA_API_KEY'],'\n'.join(logs.output))

    def test_reasoning_usage_is_recorded_only_if_present_and_empty_answer_is_not_served(self):
        result=fixture.completion()
        result['usage']['completion_tokens_details']={'reasoning_tokens':7}
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
        self.llm.generate(self.messages())
        self.assertEqual(self.llm.last['reasoning_tokens'],7)
        result['usage'].pop('completion_tokens_details')
        self.llm.generate(self.messages())
        self.assertIsNone(self.llm.last['reasoning_tokens'])
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion('',finish='length'))
        with self.assertRaisesRegex(cloud.CloudError,'empty_answer'):self.llm.generate(self.messages())

    def test_http_faq_rag_cache_history_and_client_do_not_touch_groq_files(self):
        from fastapi.testclient import TestClient
        engine=self.integrated()
        folder=Path(self.temp.name)
        groq=folder/'experiments/results/api_logs/v6_cloud_chat_history.csv'
        groq.parent.mkdir(parents=True)
        groq.write_bytes(b'active Groq history must never be opened or modified')
        before=groq.read_bytes()
        with patch.object(server,'ROOT',folder),patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    health=client.get('/health')
                    if health.status_code==200:break
                    time.sleep(.01)
                self.assertEqual(health.json()['provider'],'nvidia')
                self.assertEqual(health.json()['model'],self.config['cloud']['model'])
                self.assertEqual(health.json()['loaded_prompt_version'],'baseline_senior')
                self.assertFalse(health.json()['speculative_decoding_enabled'])
                self.assertTrue(health.json()['api_key_configured'])
                faq=client.post('/chat',json={'question':'FAQ'})
                self.assertEqual(faq.json()['answer_source'],'faq')
                self.llm.opener.open.assert_not_called()
                rag=client.post('/chat',json={'question':'問題'})
                self.assertEqual(rag.status_code,200,rag.text)
                self.assertTrue(rag.json()['cache_saved'])
                self.assertEqual(rag.json()['cloud']['provider'],'nvidia')
                self.assertGreater(rag.json()['cloud']['request_seconds'],0)
                cached=client.post('/chat',json={'question':'問題'})
                self.assertEqual(cached.json()['answer_source'],'cache')
                self.llm.opener.open.assert_called_once()
        self.assertEqual(groq.read_bytes(),before)
        history=groq.with_name('v6_nvidia_chat_history.csv')
        with history.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
        self.assertEqual(rows[0],server.CLOUD_CSV_COLUMNS)
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[2][2],'RAG + Cloud API')
        self.assertEqual(rows[2][-1],'12')
        self.assertEqual(rows[2][8],'')
        with patch('builtins.input',side_effect=['問題','exit']),patch.object(chat,'ask',return_value=rag.json()), \
                patch('sys.stdout',new_callable=io.StringIO) as stdout:
            chat.interact('http://127.0.0.1:8001',180)
        self.assertIn('nvidia',stdout.getvalue())
        self.assertIn('RAG＋Cloud API',stdout.getvalue())

    def test_failed_or_empty_nvidia_responses_never_pollute_cache_and_errors_are_redacted(self):
        engine=self.integrated()
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion(''))
        with self.assertRaises(cloud.CloudError):engine.answer('問題')
        self.assertEqual(len(engine.cache.cache.entries),0)
        body=dict(error=dict(code='permission_denied',message='Invalid token '+os.environ['NVIDIA_API_KEY']))
        self.llm.opener.open.side_effect=urllib.error.HTTPError('https://fixture',403,'denied',{},
            io.BytesIO(json.dumps(body).encode()))
        with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
            with self.assertRaises(cloud.CloudError) as error:engine.answer('問題')
        self.assertEqual(error.exception.diagnostic['api_key_env'],'NVIDIA_API_KEY')
        self.assertNotIn(os.environ['NVIDIA_API_KEY'],'\n'.join(logs.output))
        self.assertEqual(len(engine.cache.cache.entries),0)

    def test_missing_nvidia_key_is_explicit_even_when_groq_key_is_set(self):
        with patch.dict(os.environ,{'GROQ_API_KEY':'mock-groq-only'},clear=True):
            with self.assertRaisesRegex(ValueError,'NVIDIA_API_KEY'):cloud.CloudLLM(self.config)

    def test_empty_answer_http_failure_contains_usage_without_cache_or_success_record(self):
        from fastapi.testclient import TestClient
        engine=self.integrated()
        result=fixture.completion('',finish='length')
        result['usage']={'completion_tokens':256,'completion_tokens_details':{'reasoning_tokens':240}}
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
        with patch.object(server,'ROOT',Path(self.temp.name)),patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    if client.get('/health').status_code==200:break
                    time.sleep(.01)
                with self.assertLogs('baseline_api',level='WARNING'):
                    failed=client.post('/chat',json={'question':'問題'})
                self.assertEqual(failed.status_code,502)
                self.assertFalse(failed.json()['success'])
                self.assertEqual(failed.json()['answer'],'')
                self.assertEqual(failed.json()['error'],'cloud_empty_answer')
                self.assertEqual(failed.json()['cloud_error']['reasoning_tokens'],240)
                self.assertEqual(failed.json()['cloud_error']['max_tokens'],self.config['max_new_tokens'])
                self.assertEqual(len(engine.cache.cache.entries),0)
                self.assertEqual(client.get('/health').status_code,200)
        history=Path(self.temp.name)/'experiments/results/api_logs/v6_nvidia_chat_history.csv'
        with history.open(encoding='utf-8-sig',newline='') as f:self.assertEqual(len(list(csv.reader(f))),1)


if __name__=='__main__':unittest.main()
