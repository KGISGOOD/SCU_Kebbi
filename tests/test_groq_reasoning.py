"""Groq GPT-OSS options and safe empty-answer evidence; no network or GPU."""
from copy import deepcopy
import csv
import io
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

from baseline_api import cloud, server
import test_cloud as fixture

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/integrated_baseline_v1.cloud.groq.gpt_oss_20b.json'


class GroqReasoningTests(unittest.TestCase):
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

    def test_json_low_template_keeps_original_token_budget_and_prompt(self):
        original=server.load_settings(fixture.CONFIG)
        self.assertEqual(self.config['cloud']['generation']['reasoning_effort'],'low')
        self.assertEqual(self.config['max_new_tokens'],original['max_new_tokens'])
        self.assertEqual(self.config['prompt_version'],original['prompt_version'])
        self.assertEqual(self.config['cloud']['model'],'openai/gpt-oss-20b')

    def test_gpt_oss_effort_is_read_from_config_and_sent_at_request_root(self):
        for model in ('openai/gpt-oss-20b','openai/gpt-oss-120b'):
            for effort in ('low','medium','high'):
                with self.subTest(model=model,effort=effort):
                    config=deepcopy(self.config)
                    config['cloud']['model']=model
                    config['cloud']['generation']['reasoning_effort']=effort
                    llm=cloud.CloudLLM(config)
                    llm.opener=Mock()
                    llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion())
                    llm.generate(self.messages())
                    payload=json.loads(llm.opener.open.call_args.args[0].data)
                    self.assertEqual(payload['reasoning_effort'],effort)
                    self.assertEqual(payload['max_completion_tokens'],config['max_new_tokens'])
                    self.assertEqual(payload['messages'],self.messages())

    def test_absent_effort_is_not_injected_into_existing_requests(self):
        config=deepcopy(self.config)
        config['cloud']['generation'].pop('reasoning_effort')
        llm=cloud.CloudLLM(config)
        llm.opener=Mock()
        llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion())
        llm.generate(self.messages())
        payload=json.loads(llm.opener.open.call_args.args[0].data)
        self.assertNotIn('reasoning_effort',payload)

    def test_invalid_effort_unknown_models_and_other_providers_are_rejected(self):
        for value in ('none','minimal','default','LOW','',None,True,{'value':'low'}):
            bad=deepcopy(self.config)
            bad['cloud']['generation']['reasoning_effort']=value
            with self.subTest(value=value),self.assertRaises(ValueError):cloud.validate_cloud(bad)
        for provider,model in [('nvidia','meta/llama-3.1-8b-instruct'),('groq','llama-3.3-70b-versatile'),
                               ('groq','openai/gpt-oss-20b-unknown')]:
            bad=deepcopy(self.config)
            bad['cloud'].update(provider=provider,model=model)
            with self.subTest(provider=provider,model=model),self.assertRaises(ValueError):cloud.validate_cloud(bad)

    def empty(self,content=None,finish='length',tokens=256,reasoning=256):
        result=fixture.completion(content,finish)
        result['usage']={'completion_tokens':tokens,'completion_tokens_details':{'reasoning_tokens':reasoning}}
        result['choices'][0]['message']['reasoning']='PRIVATE_RAW_REASONING_MUST_NOT_BE_LOGGED'
        result['choices'][0]['message']['reasoning_content']='ANOTHER_PRIVATE_REASONING_FIELD'
        return result

    def test_empty_answer_logs_finish_and_usage_before_failure_without_sensitive_content(self):
        for answer in (None,'',' \n '):
            self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(self.empty(answer))
            with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
                with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
            error=caught.exception
            self.assertEqual(error.code,'cloud_empty_answer')
            self.assertEqual(error.diagnostic['finish_reason'],'length')
            self.assertEqual(error.diagnostic['completion_tokens'],256)
            self.assertEqual(error.diagnostic['reasoning_tokens'],256)
            self.assertEqual(error.diagnostic['max_completion_tokens'],self.config['max_new_tokens'])
            self.assertEqual(error.diagnostic['reasoning_effort'],'low')
            self.assertIsNone(self.llm.last)
            text='\n'.join(logs.output)+json.dumps(error.diagnostic,ensure_ascii=False)
            for value in (os.environ['GROQ_API_KEY'],'Authorization','PRIVATE_RAW_REASONING_MUST_NOT_BE_LOGGED',
                          'ANOTHER_PRIVATE_REASONING_FIELD',*[m['content'] for m in self.messages()]):
                self.assertNotIn(value,text)

    def test_missing_usage_stays_unknown_and_no_budget_exhaustion_claim_is_made(self):
        result=self.empty(finish='stop')
        result.pop('usage')
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
        with self.assertLogs('baseline_api.cloud',level='WARNING'):
            with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
        self.assertEqual(caught.exception.diagnostic['finish_reason'],'stop')
        self.assertIsNone(caught.exception.diagnostic['completion_tokens'])
        self.assertIsNone(caught.exception.diagnostic['reasoning_tokens'])
        self.assertNotIn('budget_exhausted',caught.exception.diagnostic)

    def test_untrusted_metadata_cannot_smuggle_secrets_into_diagnostic(self):
        secret=os.environ['GROQ_API_KEY']
        result=self.empty(finish=secret,tokens=secret,reasoning='PRIVATE_RAW_REASONING_MUST_NOT_BE_LOGGED')
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
        with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
            with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
        diagnostic=caught.exception.diagnostic
        self.assertEqual(diagnostic['finish_reason'],'unrecognized')
        self.assertIsNone(diagnostic['completion_tokens'])
        self.assertIsNone(diagnostic['reasoning_tokens'])
        self.assertNotIn(secret,'\n'.join(logs.output))
        self.assertNotIn('PRIVATE_RAW_REASONING_MUST_NOT_BE_LOGGED','\n'.join(logs.output))

    def test_success_preserves_answer_and_exposes_reported_reasoning_tokens(self):
        result=fixture.completion('完整的模型原始答案。')
        result['usage']['completion_tokens_details']={'reasoning_tokens':7}
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(result)
        self.assertEqual(self.llm.generate(self.messages()),'完整的模型原始答案。')
        self.assertEqual(self.llm.last['reasoning_tokens'],7)
        self.assertEqual(self.llm.last['output_token_count'],12)

    def test_http_empty_answer_returns_diagnostic_and_never_caches_or_appends_success(self):
        from fastapi.testclient import TestClient
        engine=self.integrated()
        self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(self.empty())
        with patch.object(server,'ROOT',Path(self.temp.name)), \
                patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
            with TestClient(server.create_app(CONFIG)) as client:
                for _ in range(300):
                    if client.get('/health').status_code==200:break
                    time.sleep(.01)
                with self.assertLogs('baseline_api',level='WARNING'):
                    failed=client.post('/chat',json={'question':'問題'})
                self.assertEqual(failed.status_code,502)
                self.assertFalse(failed.json()['success'])
                self.assertEqual(failed.json()['error'],'cloud_empty_answer')
                self.assertEqual(failed.json()['cloud_error']['finish_reason'],'length')
                self.assertEqual(failed.json()['cloud_error']['reasoning_tokens'],256)
                self.assertEqual(len(engine.cache.cache.entries),0)
                self.assertEqual(client.get('/health').status_code,200)
                history=Path(self.temp.name)/'experiments/results/api_logs/v6_cloud_chat_history.csv'
                with history.open(encoding='utf-8-sig',newline='') as f:self.assertEqual(len(list(csv.reader(f))),1)
                self.llm.opener.open.side_effect=lambda *a,**kw:fixture.response(fixture.completion('已取得有效答案。'))
                answer=client.post('/chat',json={'question':'問題'})
                self.assertEqual(answer.status_code,200,answer.text)
                self.assertTrue(answer.json()['cache_saved'])


if __name__=='__main__':unittest.main()
