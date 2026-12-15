"""Run Final Benchmark over HTTP with a durable, per-model journal."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from itertools import product
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import uuid

from benchmark_configs import (EXPERIMENTS, GEMINI_EXPERIMENT, LIGHTNING_EXPERIMENTS, LIGHTNING_VERSION,
                               ROOT, experiment, read_json)

sys.path.insert(0, str(ROOT / 'tests'))
from run_v6_questions import (GroqHTTPError, exclusive, groq_http_json, nvidia_variant_retry_delay,
                              expectations, read_csv, write_state)
from experiments.shared.identity import fingerprint

OUTPUT = ROOT / 'tests/results/final_benchmark'
RUNNER_FILES = ('tests/final_benchmark/run_benchmark.py', 'tests/final_benchmark/benchmark_configs.py',
                'tests/run_v6_questions.py')
# Reviewed pre-migration runner. Its formal Lightning submission and measurements match.
LEGACY_LIGHTNING_COMMIT = 'a871643322cb2ab60863d75cd9fd1497a23e2d13'
LIGHTNING_03_CSV = '03_cloud_models_comparison.csv'
FIELDS = (
    'experiment', 'experiment_name', 'question_number', 'category', 'question', 'answer',
    'answer_source', 'provider', 'model_id', 'faq_enabled', 'cache_enabled', 'decoding',
    'embedding_seconds', 'faq_seconds', 'cache_lookup_seconds', 'retrieval_seconds',
    'generation_seconds', 'cloud_request_seconds', 'sd_seconds', 'greedy_seconds',
    'greedy_verification_seconds', 'resource_validation_seconds', 'cache_write_seconds',
    'total_seconds', 'output_tokens', 'reasoning_tokens', 'finish_reason', 'accepted_tokens',
    'target_forward_calls', 'faq_accepted', 'cache_hit', 'http_status', 'provider_http_status',
    'error_type', 'error_message', 'retries', 'measured_at_utc', 'prompt_version',
    'prompt_sha256', 'config_sha256', 'resource_sha256', 'rag_sha256', 'git_commit', 'suite_sha256',
    'run_id', 'request_id', 'server_session', 'source_experiment', 'source_run_id',
)


def now():
    return datetime.now(timezone.utc).isoformat()


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def journal_path(directory, number, alias):
    return directory / f'{number}.{alias}.state.json'


def journals(directory, number):
    return [read_json(path) for path in sorted(directory.glob(f'{number}.*.state.json'))]


def publish(number, path):
    rows = []
    for state in journals(path.parent, number):
        rows.extend(state['rows'])
        if state['failure'] is not None:
            rows.append(state['failure'])
    if not rows:
        return
    rows.sort(key=lambda row: (row['model_id'], row['question_number']))
    keys = {(row['model_id'], row['question_number']) for row in rows}
    if len(keys) != len(rows):
        raise ValueError('紀錄中有重複模型／題號，已停止輸出。')
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def health(args, expected):
    value = groq_http_json(args.base_url, 'GET', '/health', min(args.timeout, 15))
    metadata = value.get('benchmark') or {}
    if (value.get('models_ready') is not True or value.get('accepting_requests') is not True
            or value.get('loaded_prompt_version') != expected['prompt_version']
            or any(metadata.get(key) != required for key, required in expected.items() if key != 'prompt_version')
            or not re.fullmatch(r'[0-9a-f]{32}', str(metadata.get('session')))
            or not metadata.get('resource_sha256')
            or any(not metadata.get(key) for key in ('prompt_sha256', 'rag_sha256', 'comparison_sha256'))
            or type(metadata.get('completed')) is not int
            or (expected['provider'] in ('nvidia', 'gemini') and value.get('api_key_configured') is not True)):
        raise ValueError('API 未就緒，或模型、Prompt、設定與所選實驗不符。')
    scope = 'smoke' if args.smoke_only else 'formal'
    if metadata.get('scope') != scope:
        raise ValueError('Server session 用途不符。請重啟 Server，並依測試用途選用 --benchmark-smoke。')
    return metadata


def validate_rows(state, plan):
    rows = state['rows']
    if (len(rows) > len(plan)
            or any((row['question_number'], row['category'], row['question'])
                   != (number, item['category'], item['question'])
                   or row['model_id'] != state['identity']['model']
                   or row['run_id'] != state['run_id']
                   or row['http_status'] != 200 or not row['answer'].strip()
                   or any(row[key] != state['identity'][key] for key in (
                       'config_sha256', 'prompt_sha256', 'resource_sha256', 'rag_sha256', 'suite_sha256'))
                   for number, (row, item) in enumerate(zip(rows, plan), 1))):
        raise ValueError('續跑紀錄與題庫、模型或 run ID 不一致。')


def reviewed_legacy_runner(digest):
    # A Windows checkout may have CRLF even though Git stores LF.
    choices = {}
    for name in RUNNER_FILES:
        blob = subprocess.check_output(
            ['git', 'show', f'{LEGACY_LIGHTNING_COMMIT}:{name}'], cwd=ROOT, stderr=subprocess.DEVNULL)
        lf = blob.replace(b'\r\n', b'\n')
        choices[Path(name).name] = {hashlib.sha256(value).hexdigest() for value in
                                   (blob, lf, lf.replace(b'\n', b'\r\n'))}
    return any(fingerprint(dict(zip(choices, hashes))) == digest for hashes in product(*choices.values()))


def reuse_lightning(identity, state, plan, manifest):
    model = identity['model']
    candidate = OUTPUT / LIGHTNING_VERSION
    if not (candidate / LIGHTNING_03_CSV).exists() and not journal_path(candidate, '03', 'lightning').exists():
        candidate = OUTPUT
    try:
        source = read_json(journal_path(candidate, '03', 'lightning'))
        validate_rows(source, plan)
        original = source['identity']
        expected = identity
        if candidate == OUTPUT and original['git_commit'] == LEGACY_LIGHTNING_COMMIT:
            if reviewed_legacy_runner(original['runner_sha256']):
                expected = dict(identity, git_commit=LEGACY_LIGHTNING_COMMIT, runner_sha256=original['runner_sha256'])
        rows = source['rows']
        if (not identity['git_commit'] or original != expected
                or len(plan) != 200 or len(rows) != 200
                or source['pending'] is not False or source['failure'] is not None
                or any(row['experiment'] != '03' or row['provider'] != 'nvidia'
                       or row['decoding'] != 'Cloud' or row['prompt_version'] != identity['prompt_version']
                       or row['git_commit'] != original['git_commit']
                       or row['faq_enabled'] is not False or row['cache_enabled'] is not False
                       or row['answer_source'] != 'rag' or not row['request_id']
                       or not re.fullmatch(r'[0-9a-f]{32}', str(row['server_session']))
                       or row['source_experiment'] is not None or row['source_run_id'] is not None
                       for row in rows)
                or len({row['request_id'] for row in rows}) != 200):
            raise ValueError('03 State 的版本、設定或完整性不符')
        csv_rows = read_csv(candidate / LIGHTNING_03_CSV, list(FIELDS))
        lightning_rows = [row for row in csv_rows if row[FIELDS.index('model_id')] == model]
        recorded = [['' if row.get(field) is None else str(row[field]) for field in FIELDS] for row in rows]
        if lightning_rows != recorded:
            raise ValueError('03 CSV 的 Lightning 紀錄與 State 不一致')
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as error:
        raise ValueError(f'無法重用 03 Lightning（{error}）。請移除 --reuse-lightning 重新執行第 04 組正式 200 題。') from None

    # Keep the original measurement's code version and provenance in the exported rows.
    state['rows'] = [dict(row, experiment='04', experiment_name=manifest['name'],
                          run_id=state['run_id'], source_experiment='03', source_run_id=source['run_id'])
                     for row in rows]


def row_base(args, state, item, number, retries):
    identity = state['identity']
    return dict(
        experiment=args.experiment, experiment_name=args.manifest['name'],
        question_number=number, category=item['category'], question=item['question'],
        provider=identity['provider'], model_id=identity['model'], decoding=identity['decoding'],
        faq_enabled=identity['faq_enabled'], cache_enabled=identity['cache_enabled'],
        prompt_version=identity['prompt_version'], prompt_sha256=identity['prompt_sha256'],
        config_sha256=identity['config_sha256'], resource_sha256=identity['resource_sha256'],
        rag_sha256=identity['rag_sha256'],
        git_commit=identity['git_commit'], suite_sha256=identity['suite_sha256'],
        run_id=state['run_id'], server_session=state['session'], retries=retries, measured_at_utc=now(),
        source_experiment=None, source_run_id=None,
    )


def success_row(row, response, session, sequence):
    metadata = response.get('benchmark') or {}
    stages = response.get('stage_timings') or {}
    cloud = response.get('cloud') or {}
    sd = response.get('speculative') or {}
    source = response.get('answer_source')
    answer = response.get('answer')
    if (response.get('success') is not True or not isinstance(answer, str) or not answer.strip()
            or metadata.get('session') != session or metadata.get('sequence') != sequence
            or source not in ('faq', 'cache', 'rag')
            or (source == 'faq' and not row['faq_enabled'])
            or (source == 'cache' and not row['cache_enabled'])
            or (row['decoding'] == 'Cloud' and (cloud.get('model') != row['model_id']
                                               or cloud.get('provider') != row['provider']))):
        raise ValueError('回應模型、來源或請求序號與實驗不符，請求狀態已保留。')
    if source == 'rag' and row['decoding'] != 'Cloud':
        expected = 'sd' if row['decoding'] == 'SD' else 'target_greedy'
        if sd.get('final_generation_source') != expected or sd.get('greedy_verification_enabled'):
            raise ValueError('API 回傳的本機解碼方式與實驗不符。')
    return dict(
        row, answer=answer, answer_source=source, http_status=200,
        request_id=response.get('request_id'), total_seconds=metadata.get('total_seconds'),
        **{key: stages.get(key) for key in (
            'embedding_seconds', 'faq_seconds', 'cache_lookup_seconds', 'retrieval_seconds',
            'generation_seconds', 'resource_validation_seconds', 'cache_write_seconds')},
        cloud_request_seconds=cloud.get('request_seconds'),
        sd_seconds=sd.get('generation_seconds'),
        greedy_seconds=sd.get('greedy_generation_seconds'),
        greedy_verification_seconds=sd.get('greedy_verification_seconds'),
        output_tokens=(cloud if row['decoding'] == 'Cloud' else sd).get('output_token_count') if source == 'rag' else None,
        reasoning_tokens=cloud.get('reasoning_tokens') if source == 'rag' else None,
        finish_reason=cloud.get('finish_reason') or sd.get('stop_reason'),
        accepted_tokens=sd.get('accepted_tokens'), target_forward_calls=sd.get('target_forward_calls'),
        faq_accepted=response.get('faq_accepted'), cache_hit=response.get('cache_hit'),
    )


def failure_row(row, error):
    if isinstance(error, GroqHTTPError):
        detail = error.body.get('cloud_error') or {}
        code = error.body.get('error')
        code = code if isinstance(code, str) and re.fullmatch(r'[a-z0-9_]{1,100}', code) else 'http_error'
        upstream = detail.get('http_status')
        rate_limited = upstream == 429 and code == 'cloud_http_429'
        gemini_unavailable = (row['provider'] == 'gemini' and upstream == 503 and code == 'cloud_http_503')
        gemini_empty = row['provider'] == 'gemini' and code == 'cloud_empty_answer'
        message = detail.get('provider_message')
        daily = isinstance(message, str) and re.search(r'\b(?:TPD|RPD)\b|per day|daily|每日', message, re.I)
        rejected = (rate_limited or gemini_unavailable or gemini_empty or upstream in (400, 401, 403, 404, 422)
                    or error.status in (400, 401, 403, 404, 409, 422)
                    or (error.status == 503 and code in ('busy', 'model_not_ready')))
        retry = ((rate_limited and not daily) or gemini_unavailable
                 or (error.status == 503 and code in ('busy', 'model_not_ready')))
        safe_message = message if isinstance(message, str) else code
        return (dict(row, http_status=error.status, provider_http_status=upstream,
                     error_type=code, error_message=safe_message, request_id=error.body.get('request_id')),
                rejected, retry, nvidia_variant_retry_delay(error) if rate_limited or gemini_unavailable else 5)
    rejected = isinstance(getattr(error, 'reason', error), (ConnectionRefusedError, socket.gaierror))
    message = '連線尚未建立' if rejected else '請求結果不明，已停止以避免重複送出'
    return dict(row, error_type=type(error).__name__, error_message=message), rejected, rejected, 5


def submit(args, plan, state, save):
    for index in range(len(state['rows']), len(plan)):
        number = index + 1
        sequence = number - state['session_offset']
        previous = state['failure']
        prior_attempts = [failure for failure in state['failures'] if failure['question_number'] == number]
        retries = (max(failure['retries'] for failure in prior_attempts) + 1) if previous else 0
        while True:
            row = row_base(args, state, plan[index], number, retries)
            state['pending'] = True
            save()
            try:
                response = groq_http_json(
                    args.base_url, 'POST', '/chat', args.timeout, {'question': row['question']},
                    headers={'X-Benchmark-Session': state['session'], 'X-Benchmark-Sequence': str(sequence),
                             'X-Benchmark-Scope': 'smoke' if args.smoke_only else 'formal'})
                completed_row = success_row(row, response, state['session'], sequence)
            except (GroqHTTPError, urllib.error.URLError, OSError, ValueError) as error:
                failure, confirmed, retry, delay = failure_row(row, error)
                state['failures'].append(failure)
                state['failure'], state['pending'] = failure, not confirmed
                save()
                if not retry or retries >= 3:
                    raise RuntimeError(f"第 {number} 題停止（{failure['error_type']}），進度已保存。") from None
                time.sleep(delay)
                retries += 1
            else:
                state['rows'].append(completed_row)
                state['failure'], state['pending'] = None, False
                save()
                print(f"{args.experiment} {row['model_id']} {number}/{len(plan)}", flush=True)
                break
        if number < len(plan) and args.interval:
            time.sleep(args.interval)


def run(args):
    args.manifest, alias, model, config = experiment(args.experiment, args.model, args.server_config)
    if args.reuse_lightning and (args.experiment != '04' or args.resume or args.smoke_only):
        raise ValueError('--reuse-lightning 僅適用於新的 04 正式紀錄。')
    plan = expectations(ROOT / 'tests/questions')
    suite_sha256 = fingerprint(plan)
    if args.smoke_only:
        plan = plan[:2]
    elif args.limit is not None:
        plan = plan[:args.limit]
    expected = dict(config['benchmark'], provider=model['provider'], model=model['model'],
                    decoding=model['decoding'], config_sha256=fingerprint(config),
                    prompt_version=config['prompt_version'])
    live = health(args, expected)
    directory = OUTPUT / 'smoke' / live['session'] if args.smoke_only else OUTPUT
    if args.experiment == GEMINI_EXPERIMENT:
        directory = OUTPUT / GEMINI_EXPERIMENT
        if args.smoke_only:
            directory = directory / 'smoke' / live['session']
        elif args.limit is not None:
            directory /= f'first_{args.limit}'
    elif args.experiment in LIGHTNING_EXPERIMENTS:
        directory /= LIGHTNING_VERSION
    implementation = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT / name for name in RUNNER_FILES)
    }
    identity = dict(expected, schema=1, prompt_sha256=live['prompt_sha256'],
                    resource_sha256=live['resource_sha256'], suite_sha256=suite_sha256,
                    rag_sha256=live['rag_sha256'], comparison_sha256=live['comparison_sha256'],
                    git_commit=git_commit(), runner_sha256=fingerprint(implementation),
                    interval=args.interval, timeout=args.timeout)
    # Keep Gemini's journals independent of the numbered benchmark journals.
    numbers = (GEMINI_EXPERIMENT,) if args.experiment == GEMINI_EXPERIMENT else EXPERIMENTS
    for number in numbers:
        group_directory = directory if args.smoke_only else (
            OUTPUT / LIGHTNING_VERSION if number in LIGHTNING_EXPERIMENTS else OUTPUT)
        if number == GEMINI_EXPERIMENT:
            group_directory = directory
        for recorded in journals(group_directory, number):
            other = recorded['identity']
            keys = ['rag_sha256', 'suite_sha256', 'prompt_sha256']
            if (other['provider'], other['model']) == (identity['provider'], identity['model']):
                keys.append('comparison_sha256')
            if any(other[key] != identity[key] for key in keys):
                raise ValueError('與既有 Final Benchmark 的共用 RAG、題庫、Prompt 或同模型設定不一致。')
    state_file = journal_path(directory, args.experiment, alias)
    output = directory / args.manifest['csv']
    if output.exists() and not journals(directory, args.experiment):
        raise ValueError('輸出已有 CSV 但缺續跑紀錄，停止以保護既有結果。')

    def save():
        directory.mkdir(parents=True, exist_ok=True)
        write_state(state_file, state)
        publish(args.experiment, output)

    if state_file.exists():
        if not args.resume:
            raise ValueError('此模型已有紀錄，請使用 --resume。')
        state = read_json(state_file)
        if state['identity'] != identity:
            raise ValueError('續跑設定、資源、Prompt、程式版本或題庫已變更。')
        validate_rows(state, plan)
        publish(args.experiment, output)
        if state['pending']:
            raise ValueError('上次請求結果不明，停止續跑以避免重複推論或改變 Cache。')
        if len(state['rows']) == len(plan):
            return
        if state['session'] != live['session']:
            if identity['cache_enabled']:
                raise ValueError('Server 已重啟，RAM Cache 遺失，不能接續此紀錄。')
            state.update(session=live['session'], session_offset=len(state['rows']))
    else:
        if args.resume:
            raise ValueError('所選模型在此 Smoke Server session 沒有續跑紀錄。' if args.smoke_only
                             else '所選模型沒有續跑紀錄。')
        state = dict(identity=identity, run_id=uuid.uuid4().hex, session=live['session'],
                     session_offset=0, rows=[], failures=[], failure=None, pending=False)
        if args.reuse_lightning:
            reuse_lightning(identity, state, plan, args.manifest)
            save()
            print(f'已匯入 03 的完整 Lightning 結果：{output}')
            return
        if identity['cache_enabled'] and live.get('cache_size') != 0:
            raise ValueError('新實驗需要空白 RAM Cache，請使用剛啟動的 Server。')
    if live['completed'] != len(state['rows']) - state['session_offset']:
        raise ValueError('Server 完成題數與續跑紀錄不一致。')
    submit(args, plan, state, save)
    if args.smoke_only:
        print(f'Smoke Test 已完成：{output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, choices=(*EXPERIMENTS, GEMINI_EXPERIMENT))
    parser.add_argument('--model', choices=('lightning', 'gemini'))
    parser.add_argument('--server-config', type=Path)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--interval', type=float, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--reuse-lightning', action='store_true', help='驗證並匯入 03 的正式 Lightning 200 題')
    parser.add_argument('--smoke-only', action='store_true', help='只執行題庫前兩題，使用獨立的 Smoke Server session')
    parser.add_argument('--limit', type=int, help='僅 Gemini：執行題庫前 N 題，寫入獨立目錄')
    args = parser.parse_args()
    if (not math.isfinite(args.timeout) or args.timeout <= 0
            or not math.isfinite(args.interval) or args.interval < 0):
        parser.error('--timeout 須為正數，--interval 須為非負數。')
    if args.reuse_lightning and (args.experiment != '04' or args.resume or args.smoke_only):
        parser.error('--reuse-lightning 僅適用於新的 04 正式紀錄。')
    if args.limit is not None and (args.experiment != GEMINI_EXPERIMENT or args.smoke_only
                                   or not 1 <= args.limit < 200):
        parser.error('--limit 只適用於 Gemini 的 1 至 199 題，且不可搭配 --smoke-only。')
    lock_directory = OUTPUT / 'smoke' if args.smoke_only else OUTPUT
    if args.experiment == GEMINI_EXPERIMENT:
        lock_directory = OUTPUT / GEMINI_EXPERIMENT
    try:
        lock_directory.mkdir(parents=True, exist_ok=True)
        with exclusive(lock_directory / 'benchmark.lock'):
            run(args)
    except (GroqHTTPError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
