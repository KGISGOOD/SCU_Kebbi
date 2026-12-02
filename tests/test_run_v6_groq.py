"""Mock-only Groq 200-question runner; never contact a network or a model."""
import csv
from datetime import datetime, timezone, timedelta
from email.utils import format_datetime
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from test_run_v6_questions import runner
from baseline_api.cloud import rate_limit_info


class FakeGroq:
    def __init__(self, history):
        self.history, self.posts, self.actions = history, [], []
        self.provider, self.model, self.mode = 'groq', runner.GROQ_MODEL, 'integrated_cloud'
        self.last_response = None

    def __call__(self, url, method, endpoint, timeout, payload=None):
        if method == 'GET':
            return dict(status='ready',api_mode=self.mode,models_ready=True,accepting_requests=True,
                        provider=self.provider,model=self.model,api_key_configured=True,
                        speculative_decoding_enabled=False,greedy_verification_enabled=False)
        assert endpoint == '/chat' and method == 'POST' and list(payload)==['question']
        self.posts.append(payload['question'])
        action=self.actions.pop(0) if self.actions else None
        if isinstance(action,BaseException):raise action
        number=len(self.posts)
        source=('faq','rag','cache')[(number-1)%3]
        label={'faq':'FAQ','rag':'RAG + Cloud API','cache':'Cache'}[source]
        answer='完整回答, "繁體中文"\n第二行。'
        rag=source=='rag'
        row=[payload['question'],answer,label,'.001234','.002345','' if source=='faq' else '.000123',
             '.003456' if rag else '', '.123456' if rag else '', '', '.000012','.130456','22' if rag else '']
        with self.history.open('a',encoding='utf-8',newline='') as f:csv.writer(f).writerow(row)
        result=dict(success=True,error=None,request_id=str(number),answer=answer,answer_source=source,
                    api_mode=self.mode,speculative=None,
                    cloud=dict(provider=self.provider,model=self.model,request_seconds=.123456 if rag else None,
                               output_token_count=22 if rag else None,finish_reason='stop' if rag else None))
        self.last_response=result
        if action=='timeout_after_save':raise TimeoutError('response lost but CSV durable')
        if action=='interrupt_after_save':raise KeyboardInterrupt()
        return result


def failure(upstream, message='Try again later.', **info):
    return runner.GroqHTTPError(503 if upstream==429 else 502,
                               dict(error='cloud_http_'+str(upstream),cloud_error=dict(
                                   http_status=upstream,provider_code='rate_limit_exceeded' if upstream==429 else 'error',
                                   provider_message=message,**info)))


class GroqRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        with patch.object(runner,'ROOT',self.root):
            self.mode,self.output,self.history=runner.run_paths(groq=True)
            old=[runner.run_paths(),runner.run_paths(sd_only=True),runner.run_paths(three_b_only=True)]
        self.output.parent.mkdir(parents=True)
        self.history.parent.mkdir(parents=True)
        self.protected={}
        for _,output,history in old:
            for path in (output,output.with_suffix('.state.json'),history):
                path.write_bytes(b'preserve original local result')
                self.protected[path]=path.read_bytes()
        with self.history.open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerow(runner.GROQ_HISTORY_HEADER)
        self.api=FakeGroq(self.history)
        self.plan=[('A','完整問題一'),('B','重複問題'),('B','重複問題')]
        self.sleeps=[]
        for name in ('stdout','stderr'):
            p=patch('sys.'+name,new_callable=io.StringIO);p.start();self.addCleanup(p.stop)

    def run_plan(self,**kwargs):
        return runner.run(self.plan,self.output,self.history,'http://fixture',client=self.api,
                          api_mode=self.mode,sleep=self.sleeps.append,**kwargs)

    def rows(self):
        return runner.read_csv(self.output,['問題分類']+runner.GROQ_HISTORY_HEADER+runner.GROQ_EXTRA_HEADER)

    def state(self):
        return json.loads(self.output.with_suffix('.state.json').read_text(encoding='utf-8'))

    def test_all_200_fixed_questions_order_duplicates_columns_intervals_and_other_versions(self):
        self.plan=runner.questions(runner.ROOT/'tests/questions')
        self.assertEqual(len(self.plan),200)
        self.run_plan()
        rows=self.rows()
        self.assertEqual([r[:2] for r in rows],[list(p) for p in self.plan])
        self.assertEqual(self.api.posts,[q for _,q in self.plan])
        self.assertEqual(self.sleeps,[10]*199)
        self.assertTrue(self.output.read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(rows[1][7:10],['0.0035','0.1235',''])
        self.assertTrue(all(len(r)==21 and r[9]=='' for r in rows))
        self.assertEqual(rows[1][13:],['groq',runner.GROQ_MODEL,'','stop','200','','','0'])
        self.assertEqual(self.state()['api_mode'],'groq')
        before=self.output.read_bytes(),self.history.read_bytes(),len(self.api.posts)
        self.run_plan()  # Auto-resume completed set; zero POSTs or waits.
        self.assertEqual(before,(self.output.read_bytes(),self.history.read_bytes(),len(self.api.posts)))
        self.assertEqual(self.protected,{p:p.read_bytes() for p in self.protected})

    def test_provider_model_and_mode_are_checked_before_files_or_posts(self):
        for provider,model,mode in [('nvidia',runner.GROQ_MODEL,'integrated_cloud'),
                                    ('groq','another-model','integrated_cloud'),
                                    ('groq',runner.GROQ_MODEL,runner.SD_ONLY_API)]:
            self.api.provider,self.api.model,self.api.mode=provider,model,mode
            with self.assertRaises(ValueError):self.run_plan()
            self.assertFalse(self.output.exists())
            self.assertEqual(self.api.posts,[])

    def test_wrong_response_model_cannot_be_recovered_from_a_model_less_history_row(self):
        self.plan=self.plan[:1]
        original=self.api
        def client(url,method,endpoint,timeout,payload=None):
            result=original(url,method,endpoint,timeout,payload)
            if method=='POST':result['cloud']['model']='wrong-model'
            return result
        with self.assertRaises(ValueError):
            runner.run(self.plan,self.output,self.history,'http://fixture',client=client,
                       api_mode=self.mode,sleep=self.sleeps.append)
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),1)
        self.assertEqual(self.rows(),[])

    def test_429_retry_after_then_success_and_metadata(self):
        self.plan=self.plan[:1]
        self.api.actions=[failure(429,retry_after_seconds=7)]
        self.run_plan()
        self.assertEqual(self.sleeps,[7])
        self.assertEqual(len(self.api.posts),2)
        self.assertEqual(self.rows()[0][-1],'1')
        self.assertEqual(self.rows()[0][-3:-1],['rate_limit_exceeded','Try again later.'])

    def test_429_exponential_backoff_is_bounded_and_retryable_on_auto_resume(self):
        self.plan=self.plan[:1]
        self.api.actions=[failure(429) for _ in range(4)]
        with self.assertRaises(runner.GroqHTTPError):self.run_plan()
        self.assertEqual(self.sleeps,[10,20,40])
        self.assertEqual(len(self.api.posts),4)
        self.assertEqual(self.rows(),[])
        self.assertTrue(self.state()['groq_failure']['confirmed'])
        self.run_plan()
        self.assertEqual(len(self.rows()),1)

    def test_502_503_and_preconnect_failures_retry_twice(self):
        self.plan=self.plan[:1]
        self.api.actions=[failure(502),failure(503)]
        self.run_plan()
        self.assertEqual(len(self.api.posts),3)
        self.assertEqual(self.sleeps,[10,20])
        self.assertEqual(self.rows()[0][-1],'2')

    def test_connection_refused_retry_and_ambiguous_timeout_does_not_blindly_replay(self):
        self.plan=self.plan[:1]
        self.api.actions=[urllib.error.URLError(ConnectionRefusedError())]
        self.run_plan()
        self.assertEqual(self.sleeps,[10])
        self.assertEqual(len(self.api.posts),2)

    def test_transient_retry_limit_does_not_send_a_fourth_request(self):
        self.plan=self.plan[:1]
        self.api.actions=[failure(503) for _ in range(4)]
        with self.assertRaises(runner.GroqHTTPError):self.run_plan()
        self.assertEqual(len(self.api.posts),3)
        self.assertEqual(self.sleeps,[10,20])
        self.assertEqual(self.rows(),[])

    def test_ctrl_c_during_interval_keeps_success_without_marking_request_pending(self):
        def sleep(seconds):raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            runner.run(self.plan,self.output,self.history,'http://fixture',client=self.api,
                       api_mode=self.mode,sleep=sleep)
        self.assertEqual(len(self.rows()),1)
        self.assertIsNone(self.state()['pending'])
        self.run_plan()
        self.assertEqual(self.api.posts,[q for _,q in self.plan])

    def test_upstream_cloud_timeout_stays_uncertain_instead_of_being_retried(self):
        self.plan=self.plan[:1]
        self.api.actions=[runner.GroqHTTPError(504,dict(error='cloud_timeout_not_retried'))]
        with self.assertRaises(runner.GroqHTTPError):self.run_plan()
        self.assertEqual(len(self.api.posts),1)
        self.assertEqual(self.sleeps,[])
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),1)

    def test_fatal_400_401_403_are_not_retried_despite_local_502(self):
        self.plan=self.plan[:1]
        for status in (400,401,403):
            self.api.actions=[failure(status,'Permission or parameter error.')]
            before=len(self.api.posts)
            with self.assertRaises(runner.GroqHTTPError):self.run_plan()
            self.assertEqual(len(self.api.posts),before+1)
            self.assertEqual(self.rows(),[])
            self.assertEqual(self.sleeps,[])

    def test_daily_token_or_request_exhaustion_stops_without_waiting(self):
        self.plan=self.plan[:1]
        for info in [dict(message='Rate limit reached on tokens per day (TPD).'),
                     dict(daily_requests_remaining=0)]:
            self.api.actions=[failure(429,**info)]
            with self.assertRaisesRegex(RuntimeError,'每日'):self.run_plan()
            self.assertEqual(self.sleeps,[])
            self.assertTrue(self.state()['groq_failure']['daily_quota'])
        self.assertEqual(self.rows(),[])

    def test_interrupt_after_success_recovers_history_without_resending(self):
        self.api.actions=[None,'interrupt_after_save']
        with self.assertRaises(KeyboardInterrupt):self.run_plan()
        self.assertEqual(len(self.rows()),1)
        self.assertEqual(len(self.api.posts),2)
        self.run_plan()
        self.assertEqual(self.api.posts,[q for _,q in self.plan])
        self.assertEqual(len(self.rows()),3)
        # Recovered response status/finish reason were not observed: leave blank.
        self.assertEqual(self.rows()[1][16:18],['',''])

    def test_timeout_after_history_commit_recovers_without_another_post(self):
        self.plan=self.plan[:1]
        self.api.actions=['timeout_after_save']
        self.run_plan()
        self.assertEqual(len(self.api.posts),1)
        self.assertEqual(len(self.rows()),1)

    def test_unknown_timeout_stops_and_resume_needs_explicit_uncertain_acknowledgement(self):
        self.api.actions=[None,TimeoutError()]
        with self.assertRaises(TimeoutError):self.run_plan()
        prefix=self.rows()[0]
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),2)
        self.run_plan(resume=True,retry_uncertain=True)
        self.assertEqual(self.rows()[0],prefix)
        self.assertEqual(len(self.rows()),3)

    def test_resume_rejects_changed_order_other_history_and_overwrite(self):
        self.run_plan()
        original=self.output.read_bytes()
        with self.assertRaises(ValueError):self.run_plan(restart=True)
        self.plan.reverse()
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(self.output.read_bytes(),original)

    def test_history_foreign_append_does_not_get_paired_or_retried(self):
        self.api.actions=['interrupt_after_save']
        with self.assertRaises(KeyboardInterrupt):self.run_plan()
        with self.history.open('a',encoding='utf-8',newline='') as f:
            csv.writer(f).writerow(['foreign','answer','FAQ','.1','.2','','','','','.1','.4',''])
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(len(self.api.posts),1)
        self.assertEqual(self.rows(),[])

    def test_durable_csv_precedes_checkpoint_and_resume_does_not_duplicate(self):
        self.run_plan()
        state=self.state();state['pending']=len(self.plan)-1
        runner.write_state(self.output.with_suffix('.state.json'),state)
        before=self.output.read_bytes(),len(self.api.posts)
        self.run_plan()
        self.assertEqual(before,(self.output.read_bytes(),len(self.api.posts)))

    def test_safe_http_error_transport_and_rate_hint_parsing(self):
        body=dict(success=False,error='cloud_http_429',cloud_error=dict(http_status=429,retry_after_seconds=12))
        error=urllib.error.HTTPError('http://fixture/chat',503,'failed',{'Retry-After':'9'},
                                    io.BytesIO(json.dumps(body).encode()))
        with patch.object(runner.urllib.request,'urlopen',side_effect=error):
            with self.assertRaises(runner.GroqHTTPError) as caught:
                runner.groq_http_json('http://fixture','POST','/chat',180,{'question':'問題'})
        self.assertEqual(caught.exception.body['cloud_error']['http_status'],429)
        self.assertEqual(runner.groq_retry_delay(caught.exception,1),12)
        hints=rate_limit_info({'Retry-After':'3','x-ratelimit-reset-tokens':'1m2.5s',
                               'x-ratelimit-remaining-requests':'0','Authorization':'secret'})
        self.assertEqual(hints,dict(retry_after_seconds=3.,token_reset_seconds=62.5,daily_requests_remaining=0))
        self.assertNotIn('secret',json.dumps(hints))
        date=format_datetime(datetime.now(timezone.utc)+timedelta(seconds=60),usegmt=True)
        self.assertGreater(rate_limit_info({'Retry-After':date})['retry_after_seconds'],55)


if __name__=='__main__':unittest.main()
