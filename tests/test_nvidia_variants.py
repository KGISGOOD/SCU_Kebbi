"""Three NVIDIA experiments; synthetic models, HTTP responses and temporary CSVs only."""
from copy import deepcopy
import csv
import io
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

from baseline_api import cloud, server, chat
from experiments.shared.identity import fingerprint
import test_nvidia_cloud as transport_fixture
import test_cloud as response_fixture
import test_run_v6_groq as runner_fixture

runner=runner_fixture.runner
ROOT=Path(__file__).resolve().parents[1]


def config_path(variant):
    return ROOT/'experiments/configs'/(cloud.NVIDIA_EXPERIMENTS[variant]['config_stem']+'.json')


class VariantCloudTests(unittest.TestCase):
    def setUp(self):
        transport_fixture.NvidiaCloudTests.setUp(self)

    adapter=transport_fixture.NvidiaCloudTests.adapter
    integrated=transport_fixture.NvidiaCloudTests.integrated
    messages=transport_fixture.NvidiaCloudTests.messages

    def select(self,variant):
        self.config=server.load_settings(config_path(variant))
        self.config.update(device='cpu',precision='fp32')
        self.llm=cloud.CloudLLM(self.config)
        self.llm.opener=Mock()
        def reply(*a,**kw):
            result=response_fixture.completion('完整正常回答。')
            result['usage']['completion_tokens_details']={'reasoning_tokens':3}
            result['choices'][0]['message']['reasoning_content']='PRIVATE_NOT_AN_ANSWER'
            return response_fixture.response(result)
        self.llm.opener.open.side_effect=reply

    def test_complete_templates_share_existing_resources_and_have_no_keys_or_absolute_paths(self):
        base=server.load_settings(ROOT/'experiments/configs/integrated_baseline_v1.cloud.nvidia.json')
        for variant in cloud.NVIDIA_EXPERIMENTS:
            config=server.load_settings(config_path(variant))
            self.assertEqual(config['max_new_tokens'],2048)
            self.assertEqual(config['prompt_version'],'baseline_senior')
            for key in ('faq','cache','bge','knowledge_index','precision','device','seed','max_input_tokens'):
                self.assertEqual(config[key],base[key])
            self.assertFalse(Path(config['bge']).is_absolute())
            self.assertFalse(Path(config['knowledge_index']).is_absolute())
            self.assertEqual(config['cloud']['provider'],'nvidia')
            self.assertEqual(config['cloud']['generation']['temperature'],0)
            self.assertEqual(config['cloud']['generation']['top_p'],1)
            self.assertNotIn('api_key',json.dumps(config))

    def test_model_specific_requests_and_content_not_reasoning_are_returned(self):
        for variant in cloud.NVIDIA_EXPERIMENTS:
            with self.subTest(variant=variant):
                self.select(variant)
                self.assertEqual(self.llm.generate(self.messages()),'完整正常回答。')
                request=self.llm.opener.open.call_args.args[0]
                payload=json.loads(request.data)
                self.assertEqual(request.full_url,'https://integrate.api.nvidia.com/v1/chat/completions')
                headers={k.lower():v for k,v in request.header_items()}
                self.assertEqual(headers['authorization'],'Bearer '+os.environ['NVIDIA_API_KEY'])
                self.assertEqual(payload['model'],self.config['cloud']['model'])
                self.assertEqual(payload['messages'],self.messages())
                self.assertEqual(payload['max_tokens'],2048)
                self.assertFalse(payload['stream'])
                if variant=='bolt':
                    self.assertEqual(payload['model'],'stg/nvidia/nemotron-3.5-bolt-e4b')
                    self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':False})
                    self.assertNotIn('reasoning_effort',payload)
                elif variant=='glm':
                    # The hosted schema does not confirm these wire overrides.
                    self.assertNotIn('reasoning_effort',payload)
                    self.assertNotIn('chat_template_kwargs',payload)
                    self.assertNotIn('clear_thinking',payload)
                else:
                    self.assertEqual(payload['reasoning_effort'],'none')
                    self.assertNotIn('chat_template_kwargs',payload)
                self.assertEqual(self.llm.last['reasoning_tokens'],3)
                self.assertNotIn('PRIVATE_NOT_AN_ANSWER',json.dumps(self.llm.last))

    def test_bolt_explicit_aliases_are_not_rewritten_and_unsupported_params_rejected(self):
        self.select('bolt')
        for model in cloud.NVIDIA_EXPERIMENTS['bolt']['models']:
            c=deepcopy(self.config);c['cloud']['model']=model
            llm=cloud.CloudLLM(c);llm.opener=Mock()
            llm.opener.open.side_effect=lambda *a,**kw:response_fixture.response(response_fixture.completion())
            llm.generate(self.messages())
            self.assertEqual(json.loads(llm.opener.open.call_args.args[0].data)['model'],model)
        for variant,update in [('bolt',{'reasoning_effort':'none'}),('mistral',{'reasoning_effort':'low'}),
                               ('mistral',{'enable_thinking':False}),('glm',{'reasoning_effort':'low'}),
                               ('glm',{'clear_thinking':True}),('glm',{'enable_thinking':False})]:
            c=server.load_settings(config_path(variant));c['cloud']['generation'].update(update)
            with self.subTest(variant=variant,update=update),self.assertRaises(ValueError):cloud.validate_cloud(c)
        for value in ('none','high'):
            c=server.load_settings(config_path('mistral'));c['cloud']['generation']['reasoning_effort']=value
            cloud.validate_cloud(c)

    def test_empty_responses_from_all_models_keep_usage_but_no_private_reasoning_or_cache(self):
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant)
            engine=self.integrated()
            result=response_fixture.completion(None,finish='length')
            result['usage']={'completion_tokens':2048,'completion_tokens_details':{'reasoning_tokens':2048}}
            result['choices'][0]['message']['reasoning_content']='PRIVATE_THINKING'
            self.llm.opener.open.side_effect=lambda *a,**kw:response_fixture.response(result)
            with self.assertLogs('baseline_api.cloud',level='WARNING') as logs:
                with self.assertRaises(cloud.CloudError) as caught:engine.answer('問題')
            detail=caught.exception.diagnostic
            self.assertEqual(caught.exception.code,'cloud_empty_answer')
            self.assertEqual(detail['max_tokens'],2048)
            self.assertEqual(detail['completion_tokens'],2048)
            self.assertEqual(detail['reasoning_tokens'],2048)
            self.assertEqual(detail['finish_reason'],'length')
            self.assertEqual(len(engine.cache.cache.entries),0)
            self.assertNotIn('PRIVATE_THINKING','\n'.join(logs.output))
            self.assertNotIn(os.environ['NVIDIA_API_KEY'],'\n'.join(logs.output))

    def test_http_health_faq_cache_rag_and_three_histories_are_independent(self):
        from fastapi.testclient import TestClient
        folder=Path(self.temp.name)
        history_dir=folder/'experiments/results/api_logs';history_dir.mkdir(parents=True)
        protected={}
        for name in ('v6_cloud_chat_history.csv','v6_nvidia_chat_history.csv'):
            p=history_dir/name;p.write_bytes(b'preserve active historical file');protected[p]=p.read_bytes()
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant)
            engine=self.integrated()
            with patch.object(server,'ROOT',folder),patch('baseline_api.integrated_chat.IntegratedQA',return_value=engine):
                with TestClient(server.create_app(config_path(variant))) as client:
                    for _ in range(300):
                        health=client.get('/health')
                        if health.status_code==200:break
                        time.sleep(.01)
                    self.assertEqual(health.status_code,200,health.text)
                    self.assertEqual(health.json()['nvidia_experiment'],variant)
                    self.assertEqual(health.json()['cloud_config_sha256'],fingerprint(server.load_settings(config_path(variant))))
                    self.assertEqual(health.json()['model'],self.config['cloud']['model'])
                    self.assertEqual(health.json()['loaded_prompt_version'],'baseline_senior')
                    self.assertEqual(client.post('/chat',json={'question':'FAQ'}).json()['answer_source'],'faq')
                    self.llm.opener.open.assert_not_called()
                    rag=client.post('/chat',json={'question':'問題'})
                    self.assertEqual(rag.status_code,200,rag.text)
                    self.assertEqual(rag.json()['answer'],'完整正常回答。')
                    self.assertTrue(rag.json()['cache_saved'])
                    self.assertEqual(rag.json()['cloud']['reasoning_tokens'],3)
                    self.assertEqual(client.post('/chat',json={'question':'問題'}).json()['answer_source'],'cache')
                    self.llm.opener.open.assert_called_once()
            history=history_dir/cloud.nvidia_history_filename(self.config['cloud']['model'])
            with history.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
            self.assertEqual(rows[0],server.CLOUD_CSV_COLUMNS)
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[2][2],'RAG + Cloud API')
            self.assertEqual(rows[2][8],'')
            self.assertEqual(rows[2][-1],'12')
            self.assertEqual(protected,{p:p.read_bytes() for p in protected})
            protected[history]=history.read_bytes()
            with patch('builtins.input',side_effect=['問題','exit']),patch.object(chat,'ask',return_value=rag.json()), \
                    patch('sys.stdout',new_callable=io.StringIO) as output:
                chat.interact('http://127.0.0.1:8002',180)
            self.assertIn('完整正常回答。',output.getvalue())
        self.assertEqual(len(list(history_dir.glob('*.csv'))),5)


class ProfileAPI(runner_fixture.FakeGroq):
    def __init__(self,history,variant,settings):
        super().__init__(history)
        self.provider,self.model='nvidia',settings['cloud']['model']
        self.variant,self.sha256=variant,fingerprint(settings)

    def __call__(self,url,method,endpoint,timeout,payload=None):
        result=super().__call__(url,method,endpoint,timeout,payload)
        if method=='GET':result.update(nvidia_experiment=self.variant,cloud_config_sha256=self.sha256)
        return result


class VariantRunnerTests(unittest.TestCase):
    def setUp(self):
        runner_fixture.GroqRunnerTests.setUp(self)
        for p in (self.output,self.output.with_suffix('.state.json'),self.history,
                  self.output.with_name('v6_nvidia_test_results.csv'),self.output.with_name('v6_nvidia_test_results.state.json'),
                  self.history.with_name('v6_nvidia_chat_history.csv')):
            p.write_bytes(b'existing Groq/Lightning result must stay unchanged')
            self.protected[p]=p.read_bytes()

    def select(self,variant):
        self.variant=variant
        self.settings=server.load_settings(config_path(variant))
        self.model=self.settings['cloud']['model'];self.sha256=fingerprint(self.settings)
        with patch.object(runner,'ROOT',self.root):
            self.mode,self.output,self.history=runner.run_paths(nvidia_variant=variant)
        with self.history.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerow(runner.GROQ_HISTORY_HEADER)
        self.api=ProfileAPI(self.history,variant,self.settings)
        self.sleeps.clear()

    rows=runner_fixture.GroqRunnerTests.rows
    state=runner_fixture.GroqRunnerTests.state

    def run_plan(self,**kwargs):
        return runner.run(self.plan,self.output,self.history,'http://fixture',client=self.api,api_mode=self.mode,
                          cloud_model=self.model,cloud_config_sha256=self.sha256,sleep=self.sleeps.append,**kwargs)

    def test_each_fixed_200_suite_has_its_own_csv_state_and_never_changes_previous_versions(self):
        self.plan=runner.questions(runner.ROOT/'tests/questions')
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant);self.run_plan()
            rows=self.rows()
            self.assertEqual(len(rows),200)
            self.assertEqual([r[:2] for r in rows],[list(p) for p in self.plan])
            self.assertEqual(self.api.posts,[q for _,q in self.plan])
            self.assertEqual(self.sleeps,[])  # No normal inter-question wait for these profiles.
            self.assertTrue(all(len(r)==21 and r[9]=='' for r in rows))
            self.assertEqual(rows[0][13:15],['nvidia',self.model])
            self.assertEqual(self.state()['cloud_config_sha256'],self.sha256)
            before=self.output.read_bytes(),len(self.api.posts)
            self.run_plan()
            self.assertEqual(before,(self.output.read_bytes(),len(self.api.posts)))
            self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})
            for p in (self.output,self.output.with_suffix('.state.json'),self.history):self.protected[p]=p.read_bytes()

    def test_wrong_api_config_model_or_experiment_is_rejected_before_post(self):
        self.select('bolt')
        for field,value in [('sha256','0'*64),('model','wrong-model'),('variant','glm')]:
            old=getattr(self.api,field);setattr(self.api,field,value)
            with self.subTest(field=field),self.assertRaises(ValueError):self.run_plan()
            self.assertFalse(self.output.exists());self.assertEqual(self.api.posts,[])
            setattr(self.api,field,old)

    def test_resume_refuses_same_model_with_changed_generation_settings(self):
        self.select('mistral');self.run_plan()
        original=self.output.read_bytes(),len(self.api.posts)
        self.settings['max_new_tokens']=4096
        self.sha256=self.api.sha256=fingerprint(self.settings)
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(original,(self.output.read_bytes(),len(self.api.posts)))

    def test_retry_and_interrupt_recovery_share_legacy_policy_for_each_variant(self):
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant)
            self.api.actions=[runner_fixture.failure(429,retry_after_seconds=2),'interrupt_after_save']
            with self.assertRaises(KeyboardInterrupt):self.run_plan()
            self.assertEqual(self.rows(),[])
            posts=len(self.api.posts)
            self.run_plan()
            self.assertEqual(len(self.rows()),len(self.plan))
            self.assertEqual(len(self.api.posts),posts+len(self.plan)-1)
            self.assertEqual(self.rows()[0][13:15],['nvidia',self.model])
            self.assertEqual(self.sleeps,[5])

    def test_explicit_interval_is_preserved_for_each_variant(self):
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant);self.run_plan(interval=3.5)
            self.assertEqual(self.sleeps,[3.5]*(len(self.plan)-1))

    def test_variant_429_reset_and_transient_retries_use_safe_waits(self):
        self.plan=self.plan[:1]
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant)
            self.api.actions=[runner_fixture.failure(429,retry_after_seconds=2),
                              runner_fixture.failure(429,retry_after_seconds=12,token_reset_seconds=20),
                              runner_fixture.failure(502),runner_fixture.failure(503)]
            self.run_plan()
            self.assertEqual(self.sleeps,[5,20,5,5])
            self.assertEqual(len(self.api.posts),5)
            self.assertEqual(self.rows()[0][-1],'4')

    def test_429_headers_dates_missing_and_invalid_hints(self):
        from datetime import datetime, timezone
        from email.utils import format_datetime
        error=runner_fixture.failure(429)
        self.assertEqual(runner.nvidia_variant_retry_delay(error),5)
        error.retry_after='17'
        self.assertEqual(runner.nvidia_variant_retry_delay(error),17)
        error.retry_after=format_datetime(datetime.fromtimestamp(1060,timezone.utc),usegmt=True)
        with patch.object(runner.time,'time',return_value=1000):
            self.assertEqual(runner.nvidia_variant_retry_delay(error),60)
        error.retry_after='invalid'
        error.body['cloud_error'].update(retry_after_seconds=float('nan'),token_reset_seconds=-1,
                                         request_reset_seconds=25)
        self.assertEqual(runner.nvidia_variant_retry_delay(error),25)

    def test_fatal_empty_answers_and_retry_limits_preserve_success_prefix(self):
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant)
            self.api.actions=[None,runner_fixture.failure(400)]
            with self.assertRaises(runner.GroqHTTPError):self.run_plan()
            prefix=self.rows()
            self.assertEqual(len(prefix),1)
            for status in (401,403,404):
                self.api.actions=[runner_fixture.failure(status)]
                before=len(self.api.posts)
                with self.assertRaises(runner.GroqHTTPError):self.run_plan()
                self.assertEqual(len(self.api.posts),before+1)
                self.assertEqual(self.rows(),prefix)
            self.api.actions=[runner.GroqHTTPError(502,dict(error='cloud_empty_answer',
                              cloud_error=dict(http_status=200,provider_code='cloud_empty_answer')))]
            with self.assertRaises(runner.GroqHTTPError):self.run_plan()
            self.assertEqual(self.rows(),prefix)
            self.assertEqual(self.sleeps,[])
            self.api.actions=[runner_fixture.failure(429) for _ in range(4)]
            before=len(self.api.posts)
            with self.assertRaises(runner.GroqHTTPError):self.run_plan()
            self.assertEqual(len(self.api.posts),before+4)
            self.assertEqual(self.sleeps,[5,5,5])
            self.api.actions=[runner_fixture.failure(503) for _ in range(3)]
            with self.assertRaises(runner.GroqHTTPError):self.run_plan()
            self.assertEqual(self.sleeps,[5]*5)
            self.run_plan()
            self.assertEqual(self.rows()[:1],prefix)
            self.assertEqual(len(self.rows()),len(self.plan))

    def test_safe_connection_failure_retries_after_five_seconds(self):
        self.plan=self.plan[:1]
        for variant in cloud.NVIDIA_EXPERIMENTS:
            self.select(variant)
            self.api.actions=[ConnectionRefusedError(),ConnectionRefusedError()]
            self.run_plan()
            self.assertEqual(self.sleeps,[5,5])
            self.assertEqual(len(self.api.posts),3)

    def test_unknown_timeout_requires_explicit_confirmation_and_preserves_prefix(self):
        self.select('glm');self.api.actions=[None,TimeoutError()]
        with self.assertRaises(TimeoutError):self.run_plan()
        first=self.rows()[0]
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),2)
        self.run_plan(resume=True,retry_uncertain=True)
        self.assertEqual(self.rows()[0],first)

    def test_legacy_nvidia_flag_cannot_write_new_models_into_lightning_files(self):
        self.select('bolt')
        with self.assertRaises(ValueError):
            runner.run(self.plan,self.output,self.history,'http://fixture',client=self.api,
                       api_mode=runner.NVIDIA_API,cloud_model=self.model)
        self.assertEqual(self.api.posts,[])
        self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})

    def test_local_model_alias_is_explicit_and_cli_selects_correct_template_and_paths(self):
        for variant in cloud.NVIDIA_EXPERIMENTS:
            settings=runner.nvidia_settings(variant=variant)
            self.assertIn(settings['cloud']['model'],cloud.NVIDIA_EXPERIMENTS[variant]['models'])
            with patch('sys.argv',['run_v6_questions.py','--nvidia-'+variant]),patch.object(runner,'run') as run:
                runner.main()
            self.assertEqual(run.call_args.kwargs['api_mode'],'nvidia_'+variant)
            self.assertEqual(run.call_args.kwargs['cloud_config_sha256'],fingerprint(settings))
            self.assertEqual(run.call_args.args[1].name,'v6_nvidia_%s_test_results.csv' % variant)
        self.select('bolt')
        path=self.root/'bolt.local.json'
        self.settings['cloud']['model']='nvidia/nemotron-3.5-bolt-e4b'
        path.write_text(json.dumps(self.settings),encoding='utf-8')
        self.assertEqual(runner.nvidia_model(path,'bolt'),'nvidia/nemotron-3.5-bolt-e4b')
        with self.assertRaises(ValueError):runner.nvidia_model(path,'glm')


if __name__=='__main__':unittest.main()
