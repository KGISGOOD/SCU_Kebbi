"""NVIDIA uses the existing Cloud runner; all resources are temporary mocks."""
import csv
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_run_v6_groq as shared

runner = shared.runner


class NvidiaRunnerTests(unittest.TestCase):
    def setUp(self):
        shared.GroqRunnerTests.setUp(self)
        # Treat the Groq files as an active run: NVIDIA must never read/write them.
        for path in (self.output,self.output.with_suffix('.state.json'),self.history):
            path.write_bytes(b'active Groq run must remain byte-for-byte unchanged')
            self.protected[path]=path.read_bytes()
        with patch.object(runner,'ROOT',self.root):
            self.mode,self.output,self.history=runner.run_paths(nvidia=True)
        with self.history.open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerow(runner.GROQ_HISTORY_HEADER)
        self.api=shared.FakeGroq(self.history)
        self.api.provider,self.api.model='nvidia','config-selected-model-A'
        self.model=self.api.model

    def run_plan(self,**kwargs):
        return runner.run(self.plan,self.output,self.history,'http://fixture',client=self.api,
                          api_mode=self.mode,cloud_model=self.model,sleep=self.sleeps.append,**kwargs)

    rows=shared.GroqRunnerTests.rows
    state=shared.GroqRunnerTests.state

    def test_same_200_questions_intervals_columns_and_all_groq_files_preserved(self):
        self.plan=runner.questions(runner.ROOT/'tests/questions')
        self.run_plan()
        rows=self.rows()
        self.assertEqual(len(rows),200)
        self.assertEqual([r[:2] for r in rows],[list(p) for p in self.plan])
        self.assertEqual(self.api.posts,[q for _,q in self.plan])
        self.assertEqual(self.sleeps,[20]*199)
        self.assertTrue(all(len(r)==21 and r[9]=='' for r in rows))
        self.assertEqual(rows[1][7:10],['0.0035','0.1235',''])
        self.assertEqual(rows[1][13:],['nvidia',self.model,'','stop','200','','','0'])
        self.assertTrue(self.output.read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(self.state()['api_mode'],'nvidia')
        self.assertEqual(self.state()['model'],self.model)
        self.assertNotIn('groq_failure',self.state())
        before=self.output.read_bytes(),len(self.api.posts)
        self.run_plan()
        self.assertEqual(before,(self.output.read_bytes(),len(self.api.posts)))
        self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})

    def test_interval_override_still_skips_the_last_question(self):
        self.run_plan(interval=3.5)
        self.assertEqual(self.sleeps,[3.5,3.5])
        self.assertEqual(len(self.api.posts),3)

    def test_nvidia_empty_answer_error_keeps_safe_diagnostic_and_can_resume_later(self):
        self.plan=self.plan[:1]
        diagnostic=dict(provider='nvidia',model=self.model,http_status=200,provider_code='cloud_empty_answer',
                        provider_message='Provider returned no usable answer; inspect finish_reason and token usage.',
                        finish_reason='length',completion_tokens=256,reasoning_tokens=256,max_tokens=256)
        self.api.actions=[runner.GroqHTTPError(502,dict(error='cloud_empty_answer',cloud_error=diagnostic))]
        with self.assertRaises(runner.GroqHTTPError):self.run_plan()
        self.assertEqual(self.rows(),[])
        self.assertEqual(len(self.api.posts),1)
        self.assertEqual(self.state()['nvidia_failure']['provider_code'],'cloud_empty_answer')
        self.assertEqual(self.state()['nvidia_failure']['diagnostic']['finish_reason'],'length')
        self.assertEqual(self.state()['nvidia_failure']['diagnostic']['reasoning_tokens'],256)
        self.assertEqual(self.sleeps,[])
        self.run_plan()
        self.assertEqual(len(self.rows()),1)

    def test_nvidia_model_comes_from_config_and_local_config_has_precedence(self):
        directory=self.root/'experiments/configs';directory.mkdir(parents=True)
        template=directory/'integrated_baseline_v1.cloud.nvidia.json'
        local=directory/'integrated_baseline_v1.cloud.nvidia.local.json'
        template.write_text(json.dumps(dict(cloud=dict(provider='nvidia',model='model-A'))))
        with patch.object(runner,'ROOT',self.root):
            self.assertEqual(runner.nvidia_model(),'model-A')
            local.write_text(json.dumps(dict(cloud=dict(provider='nvidia',model='model-B'))))
            self.assertEqual(runner.nvidia_model(),'model-B')
            self.assertEqual(runner.nvidia_model(template),'model-A')
            local.write_text(json.dumps(dict(cloud=dict(provider='groq',model='model-C'))))
            with self.assertRaises(ValueError):runner.nvidia_model()
        with self.assertRaises(ValueError):runner.run_paths(groq=True,nvidia=True)

    def test_wrong_provider_model_or_mode_refused_before_posts_or_output(self):
        for provider,model,mode in [('groq',self.model,'integrated_cloud'),
                                    ('nvidia','wrong-model','integrated_cloud'),
                                    ('nvidia',self.model,runner.THREE_B_API)]:
            self.api.provider,self.api.model,self.api.mode=provider,model,mode
            with self.assertRaises(ValueError):self.run_plan()
            self.assertEqual(self.api.posts,[])
            self.assertFalse(self.output.exists())

    def test_changed_model_cannot_reuse_completed_results(self):
        self.run_plan()
        before=self.output.read_bytes(),len(self.api.posts)
        self.model=self.api.model='new-model'
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(before,(self.output.read_bytes(),len(self.api.posts)))

    def test_429_wait_hints_then_502_retry_share_original_policy(self):
        self.plan=self.plan[:1]
        self.api.actions=[shared.failure(429,retry_after_seconds=3),shared.failure(502)]
        self.run_plan()
        self.assertEqual(self.sleeps,[3,10])
        self.assertEqual(len(self.api.posts),3)
        self.assertEqual(self.rows()[0][-1],'2')

    def test_explicit_daily_quota_stops_but_groq_specific_header_does_not_imply_nvidia_daily_quota(self):
        self.plan=self.plan[:1]
        self.api.actions=[shared.failure(429,'Daily quota exhausted.')]
        with self.assertRaisesRegex(RuntimeError,'每日'):self.run_plan()
        self.assertEqual(self.sleeps,[])
        self.api.actions=[shared.failure(429,daily_requests_remaining=0)]
        self.run_plan()
        self.assertEqual(self.sleeps,[10])
        self.assertEqual(len(self.rows()),1)

    def test_fatal_400_401_403_and_retry_limits_do_not_loop(self):
        self.plan=self.plan[:1]
        for status in (400,401,403):
            self.api.actions=[shared.failure(status)]
            before=len(self.api.posts)
            with self.assertRaises(runner.GroqHTTPError):self.run_plan()
            self.assertEqual(len(self.api.posts),before+1)
        self.api.actions=[shared.failure(429) for _ in range(4)]
        before=len(self.api.posts)
        with self.assertRaises(runner.GroqHTTPError):self.run_plan()
        self.assertEqual(len(self.api.posts),before+4)
        self.assertEqual(self.sleeps,[10,20,40])

    def test_interrupt_recovers_nvidia_answer_without_repeating_request(self):
        self.api.actions=[None,'interrupt_after_save']
        with self.assertRaises(KeyboardInterrupt):self.run_plan()
        self.assertEqual(len(self.rows()),1)
        self.run_plan()
        self.assertEqual(self.api.posts,[q for _,q in self.plan])
        self.assertEqual(self.rows()[1][13:15],['nvidia',self.model])
        self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})

    def test_unknown_timeout_requires_explicit_acknowledgement(self):
        self.api.actions=[None,TimeoutError()]
        with self.assertRaises(TimeoutError):self.run_plan()
        prefix=self.rows()[0]
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),2)
        self.run_plan(resume=True,retry_uncertain=True)
        self.assertEqual(self.rows()[0],prefix)
        self.assertEqual(len(self.rows()),3)

    def test_model_mismatch_in_response_forbids_history_only_recovery(self):
        self.plan=self.plan[:1]
        original=self.api
        def client(url,method,endpoint,timeout,payload=None):
            result=original(url,method,endpoint,timeout,payload)
            if method=='POST':result['cloud']['model']='wrong-model'
            return result
        with self.assertRaises(ValueError):
            runner.run(self.plan,self.output,self.history,'http://fixture',client=client,
                       api_mode=self.mode,cloud_model=self.model,sleep=self.sleeps.append)
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),1)


if __name__=='__main__':unittest.main()
