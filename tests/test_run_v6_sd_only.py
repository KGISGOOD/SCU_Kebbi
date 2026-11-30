"""SD Only runner mocks: fixed questions, isolated files and safe resume; no GPU."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_run_v6_questions import runner, FakeAPI


class SDOnlyAPI:
    def __init__(self, history):
        self.history = history
        self.calls = []
        self.health_mode = runner.SD_ONLY_API
        self.response_mode = runner.SD_ONLY_API
        self.greedy_enabled = False
        self.greedy_csv = ''
        self.greedy_seconds = None
        self.fail_at = None
        self.post_count = 0

    def __call__(self, url, method, endpoint, timeout, payload=None):
        self.calls.append((method, endpoint, payload))
        if method == 'GET':
            return dict(status='ready', api_mode=self.health_mode, models_ready=True,
                        accepting_requests=True, greedy_verification_enabled=self.greedy_enabled)
        self.post_count += 1
        assert method == 'POST' and endpoint == '/chat' and list(payload) == ['question']
        if self.post_count == self.fail_at:
            raise TimeoutError('mock timeout; request may already have affected cache')
        source = ('faq', 'rag', 'cache')[(self.post_count-1) % 3]
        label = {'faq': 'FAQ', 'rag': 'RAG + SD', 'cache': 'Cache'}[source]
        answer = '繁體回答, "完整"\n第二行。'
        if source == 'rag':
            sd = dict(used=True, final_generation_source='sd', greedy_verification_enabled=False,
                      greedy_verification_seconds=self.greedy_seconds, lossless_status='not_checked_sd_only')
            retrieval, generation, tokens = '.003456', '.123456', '22'
        else:
            sd = dict(used=False)
            retrieval = generation = tokens = ''
        with self.history.open('a', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow([payload['question'], answer, label, '.001234', '.002345',
                                        '' if source == 'faq' else '.000123', retrieval, generation,
                                        self.greedy_csv, '.000012', '.130456', tokens])
        return dict(success=True, error=None, request_id=str(self.post_count), answer=answer,
                    answer_source=source, api_mode=self.response_mode, speculative=sd)


class SDOnlyRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        with patch.object(runner, 'ROOT', self.root):
            self.mode, self.output, self.history = runner.run_paths(True)
            _, self.old_output, self.old_history = runner.run_paths(False)
        self.history.parent.mkdir(parents=True)
        with self.history.open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream).writerow(runner.HISTORY_HEADER)
        self.old_output.parent.mkdir(parents=True)
        self.old_output.write_bytes(b'original results must not be modified')
        self.old_output.with_suffix('.state.json').write_bytes(b'original checkpoint')
        self.old_history.write_bytes(b'original history')
        self.protected = {p: p.read_bytes() for p in (self.old_output, self.old_output.with_suffix('.state.json'), self.old_history)}
        self.api = SDOnlyAPI(self.history)
        self.plan = [('A', '問題一'), ('B', '重複問題'), ('B', '重複問題')]
        for name in ('stdout', 'stderr'):
            patched = patch('sys.'+name, new_callable=io.StringIO)
            patched.start()
            self.addCleanup(patched.stop)

    def run_plan(self, **kwargs):
        return runner.run(self.plan, self.output, self.history, 'http://fixture', client=self.api,
                          api_mode=self.mode, **kwargs)

    def assert_originals_unchanged(self):
        self.assertEqual(self.protected, {p: p.read_bytes() for p in self.protected})

    def test_independent_default_paths_and_complete_200_mock_run(self):
        _, original, original_history = runner.run_paths()
        self.assertEqual(original.name, 'v6_test_results.csv')
        self.assertEqual(original_history.name, 'v6_chat_history.csv')
        self.assertEqual(self.output.name, 'v6_sd_only_test_results.csv')
        self.assertEqual(self.history.name, 'v6_sd_only_chat_history.csv')
        self.plan = runner.questions(runner.ROOT/'tests/questions')
        self.assertEqual(len(self.plan), 200)
        self.run_plan()
        rows = runner.read_csv(self.output, runner.HEADER)
        self.assertEqual([row[:2] for row in rows], [list(p) for p in self.plan])
        self.assertTrue(self.output.read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertTrue(all(len(row) == 13 and row[9] == '' for row in rows))
        self.assertEqual(self.api.calls[0][:2], ('GET', '/health'))
        self.assertEqual([call[2]['question'] for call in self.api.calls if call[0] == 'POST'], [q for _, q in self.plan])
        self.assertEqual(rows[1][7:9], ['0.0035', '0.1235'])
        self.assertEqual(rows[1][-1], '22')
        self.assertEqual(rows[0][-1], '')
        state = json.loads(self.output.with_suffix('.state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['api_mode'], runner.SD_ONLY_API)
        self.assertEqual(len(state['diagnostics']), 200)
        self.assert_originals_unchanged()

    def test_wrong_health_mode_or_greedy_flag_stops_before_files_and_post(self):
        for mode, enabled in [(runner.VERIFIED_API, False), (runner.SD_ONLY_API, True), (runner.SD_ONLY_API, None)]:
            self.api.health_mode, self.api.greedy_enabled = mode, enabled
            with self.subTest(mode=mode, enabled=enabled), self.assertRaises(ValueError):
                self.run_plan(restart=True)
            self.assertFalse(self.output.exists())
            self.assertFalse(self.output.with_suffix('.state.json').exists())
        self.assertFalse(any(call[0] == 'POST' for call in self.api.calls))
        self.assert_originals_unchanged()

    def test_timeout_preserves_rows_and_requires_explicit_uncertain_retry(self):
        self.api.fail_at = 2
        with self.assertRaises(TimeoutError):
            self.run_plan()
        self.assertEqual(len(runner.read_csv(self.output, runner.HEADER)), 1)
        with self.assertRaises(ValueError):
            self.run_plan(resume=True)
        self.assertEqual(self.api.post_count, 2)
        self.api.fail_at = None
        self.run_plan(resume=True, retry_uncertain=True)
        self.assertEqual([row[:2] for row in runner.read_csv(self.output, runner.HEADER)], [list(p) for p in self.plan])
        self.assert_originals_unchanged()

    def test_resume_checks_order_and_api_mode(self):
        self.api.fail_at = 2
        with self.assertRaises(TimeoutError):
            self.run_plan()
        original = list(self.plan)
        self.plan = list(reversed(self.plan))
        with self.assertRaises(ValueError):
            self.run_plan(resume=True, retry_uncertain=True)
        self.plan = original
        state_path = self.output.with_suffix('.state.json')
        state = json.loads(state_path.read_text(encoding='utf-8'))
        state['api_mode'] = runner.VERIFIED_API
        runner.write_state(state_path, state)
        with self.assertRaises(ValueError):
            self.run_plan(resume=True, retry_uncertain=True)
        self.assertEqual(self.api.post_count, 2)

    def test_unexpected_response_mode_stops_without_saving_answer(self):
        self.api.response_mode = runner.VERIFIED_API
        with self.assertRaises(ValueError):
            self.run_plan()
        self.assertEqual(runner.read_csv(self.output, runner.HEADER), [])

    def test_greedy_measurements_are_rejected_not_fabricated_or_erased(self):
        self.plan = [('B', '重複問題')]*2  # Second mock response uses RAG.
        self.api.greedy_seconds = 0.0
        with self.assertRaises(ValueError):
            self.run_plan()
        self.assertEqual(len(runner.read_csv(self.output, runner.HEADER)), 1)
        self.assert_originals_unchanged()

    def test_nonblank_csv_greedy_is_rejected_even_when_json_is_null(self):
        self.api.greedy_csv = '0.0000'
        with self.assertRaises(ValueError):
            self.run_plan()
        self.assertEqual(runner.read_csv(self.output, runner.HEADER), [])

    def test_existing_result_requires_resume_or_explicit_restart(self):
        self.run_plan()
        before = self.output.read_bytes()
        with self.assertRaises(ValueError):
            self.run_plan()
        self.assertEqual(self.output.read_bytes(), before)
        self.run_plan(restart=True)
        self.assertEqual(len(runner.read_csv(self.output, runner.HEADER)), len(self.plan))
        self.assert_originals_unchanged()

    def test_original_mode_can_resume_legacy_checkpoint_without_mode_field(self):
        output, history = self.root/'legacy.csv', self.root/'legacy_history.csv'
        with history.open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream).writerow(runner.HISTORY_HEADER)
        api = FakeAPI(history)
        runner.run(self.plan, output, history, 'http://legacy', client=api)
        state_path = output.with_suffix('.state.json')
        state = json.loads(state_path.read_text(encoding='utf-8'))
        state.pop('api_mode')
        runner.write_state(state_path, state)
        before = output.read_bytes(), history.read_bytes(), len(api.calls)
        runner.run(self.plan, output, history, 'http://legacy', client=api, resume=True)
        self.assertEqual(before, (output.read_bytes(), history.read_bytes(), len(api.calls)))
        self.assertEqual(json.loads(state_path.read_text(encoding='utf-8'))['api_mode'], runner.VERIFIED_API)


if __name__ == '__main__':
    unittest.main()
