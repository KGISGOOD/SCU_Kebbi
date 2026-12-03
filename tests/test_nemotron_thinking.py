"""Nemotron template kwargs with synthetic responses; no network or GPU."""
from copy import deepcopy
import io
import json
import os
import unittest
from unittest.mock import Mock
import urllib.error

from baseline_api import cloud
import test_cloud as shared
import test_nvidia_cloud as fixture

MODEL='nvidia/nemotron-3.5-lightning-30b-a3b'


class NemotronThinkingTests(unittest.TestCase):
    def setUp(self):
        fixture.NvidiaCloudTests.setUp(self)
        self.config['cloud']['model']=MODEL
        self.config['cloud']['generation']['enable_thinking']=False
        self.config['max_new_tokens']=2048
        self.llm=cloud.CloudLLM(self.config)
        self.llm.opener=Mock()
        self.llm.opener.open.side_effect=lambda *a,**kw:shared.response(shared.completion('模型的完整正常回答。'))

    adapter=fixture.NvidiaCloudTests.adapter
    integrated=fixture.NvidiaCloudTests.integrated
    messages=fixture.NvidiaCloudTests.messages

    def test_false_is_sent_under_top_level_template_kwargs_and_content_is_preserved(self):
        answer=self.llm.generate(self.messages())
        request=self.llm.opener.open.call_args.args[0]
        payload=json.loads(request.data)
        self.assertEqual(answer,'模型的完整正常回答。')
        self.assertEqual(payload['model'],MODEL)
        self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':False})
        self.assertNotIn('enable_thinking',payload)
        self.assertNotIn('extra_body',payload)
        self.assertNotIn('reasoning_effort',payload)
        self.assertEqual(payload['max_tokens'],2048)
        self.assertNotIn('max_completion_tokens',payload)
        self.assertEqual(payload['messages'],self.messages())
        self.assertFalse(payload['stream'])
        self.assertEqual(self.config['cloud']['generation']['enable_thinking'],False)

    def test_true_and_absent_settings_do_not_get_overridden(self):
        for value in (True,None):
            config=deepcopy(self.config)
            if value is None:config['cloud']['generation'].pop('enable_thinking')
            else:config['cloud']['generation']['enable_thinking']=value
            llm=cloud.CloudLLM(config)
            llm.opener=Mock()
            llm.opener.open.side_effect=lambda *a,**kw:shared.response(shared.completion())
            llm.generate(self.messages())
            payload=json.loads(llm.opener.open.call_args.args[0].data)
            if value is None:self.assertNotIn('chat_template_kwargs',payload)
            else:self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':True})

    def test_only_explicit_booleans_and_this_nvidia_model_are_allowed(self):
        for value in ('false','true',0,1,None,[],{}):
            bad=deepcopy(self.config)
            bad['cloud']['generation']['enable_thinking']=value
            with self.subTest(value=value),self.assertRaises(ValueError):cloud.validate_cloud(bad)
        for provider,model in [('groq',MODEL),('groq','openai/gpt-oss-20b'),
                               ('nvidia','openai/gpt-oss-20b'),('nvidia','meta/llama-3.1-8b-instruct')]:
            bad=deepcopy(self.config)
            bad['cloud'].update(provider=provider,model=model)
            with self.subTest(provider=provider,model=model),self.assertRaises(ValueError):cloud.validate_cloud(bad)

    def test_gpt_oss_effort_cannot_be_mixed_into_nemotron(self):
        bad=deepcopy(self.config)
        bad['cloud']['generation']['reasoning_effort']='low'
        with self.assertRaises(ValueError):cloud.validate_cloud(bad)

    def test_answer_can_be_cached_and_exact_hit_does_not_request_another_generation(self):
        engine=self.integrated()
        answer,detail=engine.answer('問題')
        self.assertEqual(answer,'模型的完整正常回答。')
        self.assertEqual(detail['answer_source'],'rag')
        self.assertTrue(detail['cache']['saved'])
        cached,detail=engine.answer('問題')
        self.assertEqual(cached,answer)
        self.assertEqual(detail['answer_source'],'cache')
        self.llm.opener.open.assert_called_once()

    def test_empty_content_remains_failure_with_safe_usage_and_thinking_diagnostic(self):
        engine=self.integrated()
        result=shared.completion('',finish='length')
        result['usage']={'completion_tokens':2048,'completion_tokens_details':{'reasoning_tokens':2048}}
        result['choices'][0]['message']['reasoning_content']='PRIVATE_REASONING_NOT_AN_ANSWER'
        self.llm.opener.open.side_effect=lambda *a,**kw:shared.response(result)
        with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
            with self.assertRaises(cloud.CloudError) as caught:engine.answer('問題')
        diagnostic=caught.exception.diagnostic
        self.assertEqual(caught.exception.code,'cloud_empty_answer')
        self.assertEqual(diagnostic['finish_reason'],'length')
        self.assertEqual(diagnostic['completion_tokens'],2048)
        self.assertEqual(diagnostic['reasoning_tokens'],2048)
        self.assertEqual(diagnostic['max_tokens'],2048)
        self.assertIs(diagnostic['enable_thinking'],False)
        self.assertIsNone(self.llm.last)
        self.assertEqual(len(engine.cache.cache.entries),0)
        text='\n'.join(logs.output)
        for value in (os.environ['NVIDIA_API_KEY'],'Authorization','PRIVATE_REASONING_NOT_AN_ANSWER',
                      *[m['content'] for m in self.messages()]):
            self.assertNotIn(value,text)

    def test_http_error_diagnostic_describes_actual_template_kwargs_without_prompt(self):
        body={'error':{'code':'bad_request','message':'Invalid parameter.'}}
        self.llm.opener.open.side_effect=urllib.error.HTTPError('https://fixture',400,'failed',{},
            io.BytesIO(json.dumps(body).encode()))
        with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
            with self.assertRaises(cloud.CloudError) as caught:self.llm.generate(self.messages())
        params=caught.exception.diagnostic['generation']
        self.assertEqual(params['chat_template_kwargs'],{'enable_thinking':False})
        self.assertEqual(params['max_tokens'],2048)
        self.assertNotIn('enable_thinking',params)
        self.assertNotIn('reasoning_effort',params)
        self.assertNotIn(os.environ['NVIDIA_API_KEY'],'\n'.join(logs.output))


if __name__=='__main__':unittest.main()
