"""Sequential V6 HTTP runner. Reads authoritative API history; never writes it."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import socket
import time
import urllib.error
from email.utils import parsedate_to_datetime
from pathlib import Path
import sys
import urllib.request
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from baseline_api.timing_output import seconds_text, timing_json
from baseline_api.cloud import NVIDIA_EXPERIMENTS, nvidia_history_filename, nvidia_variant
from experiments.shared.identity import fingerprint
FILES = [('A', 'A_standard.csv', 35), ('B', 'B_similar_same.csv', 35),
         ('C', 'C_similar_different.csv', 35), ('D', 'D_no_answer.csv', 35),
         ('E', 'E_unrelated.csv', 30), ('F', 'F_ambiguous.csv', 30)]
HISTORY_HEADER = ['問題', '答案', '回答來源', 'Embedding 耗時（秒）', 'FAQ 耗時（秒）',
                  'Cache 耗時（秒）', 'RAG 檢索耗時（秒）', 'SD 生成耗時（秒）',
                  'Greedy 驗證耗時（秒）', '資源驗證耗時（秒）', '總耗時（秒）', 'Output Tokens']
HEADER = ['問題分類'] + HISTORY_HEADER
VERIFIED_API = 'integrated_speculative'
SD_ONLY_API = 'integrated_speculative_sd_only'
THREE_B_API = 'integrated_3b_only'
THREE_B_HISTORY_HEADER = list(HISTORY_HEADER)
THREE_B_HISTORY_HEADER[8] = 'Greedy 生成耗時（秒）'
GROQ_API = 'groq'
GROQ_MODEL = 'openai/gpt-oss-20b'
NVIDIA_API = 'nvidia'
NVIDIA_APIS = {NVIDIA_API} | {'nvidia_'+name for name in NVIDIA_EXPERIMENTS}
GROQ_HISTORY_HEADER = list(HISTORY_HEADER)
GROQ_HISTORY_HEADER[7] = 'Cloud API 請求耗時（秒）'
GROQ_EXTRA_HEADER = ['Provider', 'Model ID', 'Reasoning Tokens', 'Finish Reason', 'HTTP Status',
                    'Provider 錯誤代碼', 'Provider 安全錯誤訊息', '重試次數']


def run_paths(sd_only=False, three_b_only=False, groq=False, nvidia=False, nvidia_variant=None):
    """Keep original defaults; SD Only has its own CSV, checkpoint and lock."""
    if sum((sd_only, three_b_only, groq, nvidia, nvidia_variant is not None)) > 1:
        raise ValueError('SD Only、3B Only、Groq 與 NVIDIA 不可同時選取')
    if nvidia_variant is not None:
        if nvidia_variant not in NVIDIA_EXPERIMENTS:
            raise ValueError('unknown NVIDIA experiment')
        return ('nvidia_'+nvidia_variant, ROOT/('tests/results/v6_nvidia_%s_test_results.csv' % nvidia_variant),
                ROOT/('experiments/results/api_logs/v6_nvidia_%s_chat_history.csv' % nvidia_variant))
    if nvidia:
        return (NVIDIA_API, ROOT/'tests/results/v6_nvidia_test_results.csv',
                ROOT/'experiments/results/api_logs/v6_nvidia_chat_history.csv')
    if groq:
        return (GROQ_API, ROOT/'tests/results/v6_groq_test_results.csv',
                ROOT/'experiments/results/api_logs/v6_cloud_chat_history.csv')
    if three_b_only:
        return (THREE_B_API, ROOT/'tests/results/v6_3b_only_test_results.csv',
                ROOT/'experiments/results/api_logs/v6_3b_only_chat_history.csv')
    if sd_only:
        return (SD_ONLY_API, ROOT/'tests/results/v6_sd_only_test_results.csv',
                ROOT/'experiments/results/api_logs/v6_sd_only_chat_history.csv')
    return (VERIFIED_API, ROOT/'tests/results/v6_test_results.csv',
            ROOT/'experiments/results/api_logs/v6_chat_history.csv')


def nvidia_settings(config_path=None, variant=None):
    if variant is not None and variant not in NVIDIA_EXPERIMENTS:
        raise ValueError('unknown NVIDIA experiment')
    if config_path is None:
        stem = NVIDIA_EXPERIMENTS[variant]['config_stem'] if variant else 'integrated_baseline_v1.cloud.nvidia'
        config_path = ROOT/('experiments/configs/'+stem+'.local.json')
        if not config_path.exists():
            config_path = ROOT/('experiments/configs/'+stem+'.json')
    path = Path(config_path)
    if not path.is_absolute():
        path = ROOT/path
    settings = json.loads(path.read_text(encoding='utf-8-sig'))
    options = settings.get('cloud') or {}
    if options.get('provider') != 'nvidia' or not isinstance(options.get('model'), str) or not options['model'].strip():
        raise ValueError('NVIDIA 測試必須指定包含 cloud.provider=nvidia 與明確 cloud.model 的 API 設定檔')
    if variant and options['model'] not in NVIDIA_EXPERIMENTS[variant]['models']:
        raise ValueError('所選 NVIDIA Model ID 與 --nvidia-%s 不符' % variant)
    return settings


def nvidia_model(config_path=None, variant=None):
    return nvidia_settings(config_path,variant)['cloud']['model']


def check_health(health, api_mode, model=None, config_sha256=None):
    if api_mode in NVIDIA_APIS - {NVIDIA_API}:
        if not config_sha256 or health.get('cloud_config_sha256') != config_sha256:
            raise ValueError('API 實際載入設定與測試設定的 SHA-256 不符，拒絕混用結果')
        if health.get('nvidia_experiment') != api_mode[len('nvidia_'):]:
            raise ValueError('NVIDIA experiment 不符')
    if api_mode == GROQ_API or api_mode in NVIDIA_APIS:
        provider = 'groq' if api_mode == GROQ_API else 'nvidia'
        model = GROQ_MODEL if api_mode == GROQ_API else model or nvidia_model()
        if (health.get('provider') != provider or health.get('model') != model
                or health.get('api_key_configured') is not True
                or health.get('speculative_decoding_enabled') is not False
                or health.get('greedy_verification_enabled') is not False):
            raise ValueError('Cloud 測試必須連接 %s / %s，且關閉本機 SD/Greedy' % (provider,model))
        api_mode = 'integrated_cloud'
    if (health.get('status') != 'ready' or health.get('api_mode') != api_mode
            or health.get('models_ready') is not True or health.get('accepting_requests') is not True):
        raise ValueError('V6 API 未 ready、仍忙碌或模式不符；預期 ' + api_mode)
    if api_mode == SD_ONLY_API and health.get('greedy_verification_enabled') is not False:
        raise ValueError('SD Only API 必須明確顯示 greedy_verification_enabled=false')
    if api_mode == THREE_B_API and (health.get('greedy_verification_enabled') is not False
                                   or health.get('speculative_decoding_enabled') is not False):
        raise ValueError('3B Only 必須明確關閉 SD 與額外 Greedy 驗證')


def check_3b_only_response(response):
    if response.get('api_mode') != THREE_B_API:
        raise ValueError('回應模式不是 3B Only')
    if response.get('answer_source') == 'rag':
        generation = response.get('speculative') or {}
        seconds = generation.get('greedy_generation_seconds')
        if (generation.get('used') is not False or generation.get('final_generation_source') != 'target_greedy'
                or generation.get('generation_mode') != 'greedy_search' or generation.get('draft_model') is not None
                or generation.get('draft_forward_calls') != 0 or generation.get('greedy_verification_enabled') is not False
                or generation.get('generation_seconds') is not None or generation.get('greedy_verification_seconds') is not None
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError('3B Only 必須只有一次 Target Greedy 與實際生成耗時，不能包含 SD 或 Draft')


def check_3b_only_record(row):
    if row[7] != '' or row[2] == 'RAG + Target Greedy Fallback':
        raise ValueError('3B Only 不應記錄 SD 耗時或備援來源')
    if row[2] not in ('FAQ', 'Cache') and (row[2] != 'RAG + 3B Greedy' or row[8] == '' or row[11] == ''):
        raise ValueError('3B Only 必須保留 Greedy 生成耗時及 Output Tokens')


def check_sd_only_response(response):
    if response.get('api_mode') != SD_ONLY_API:
        raise ValueError('回應模式不是 SD Only，停止以免混用結果')
    if response.get('answer_source') == 'rag':
        sd = response.get('speculative') or {}
        if (sd.get('used') is not True or sd.get('final_generation_source') != 'sd'
                or sd.get('greedy_verification_enabled') is not False
                or 'greedy_verification_seconds' not in sd or sd['greedy_verification_seconds'] is not None
                or sd.get('lossless_status') != 'not_checked_sd_only'):
            raise ValueError('SD Only 生成紀錄不符：必須使用 SD，且 Greedy 耗時為 null、對照未執行')


def expectations(directory, category=None):
    """Client-side references only; bind this fixed suite to its FAQ snapshot."""
    manifest = json.loads((Path(directory) / 'expectations.json').read_text(encoding='utf-8'))
    faq = ROOT / manifest['faq_file']
    if hashlib.sha256(faq.read_bytes()).hexdigest() != manifest['faq_sha256']:
        raise ValueError('FAQ 已更新，請先重新核對固定題庫與預期答案，不能沿用舊對應')
    records = manifest['questions']
    if [(r['category'], r['question']) for r in records] != questions(directory):
        raise ValueError('預期資訊與題庫分類、順序不一致')
    return [r for r in records if category is None or r['category'] == category]


def questions(directory, category=None):
    plan = []
    for label, filename, count in FILES:
        rows = read_csv(Path(directory) / filename, ['問題'])
        if len(rows) != count or any(not r[0].strip() for r in rows):
            raise ValueError('題數或問題內容不符: ' + filename)
        if category is None or label == category:
            plan.extend((label, r[0]) for r in rows)
    return plan


def read_csv(path, header):
    with Path(path).open('rb') as f:
        raw = f.read()
    if not raw.startswith(b'\xef\xbb\xbf'):
        raise ValueError('CSV 缺少 UTF-8 BOM: ' + str(path))
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('CSV 不是有效的 UTF-8 編碼: ' + str(path)) from exc
    try:
        rows = list(csv.reader(io.StringIO(text, newline=''), strict=True))
    except csv.Error as exc:
        raise ValueError('CSV 資料不完整或語法錯誤: %s (%s)' % (path, exc)) from exc
    if not rows or rows[0] != header:
        raise ValueError('CSV 欄位名稱不相容: ' + str(path))
    for index, row in enumerate(rows[1:], 2):
        if len(row) != len(header):
            raise ValueError('CSV 資料不完整或欄位數不符: %s (第 %d 筆紀錄)' % (path, index))
    if not raw.endswith(b'\n'):
        raise ValueError('CSV 缺少結尾換行符號（資料可解析，但尚未符合完整寫入格式）: ' + str(path))
    return rows[1:]


def validate_record(row):
    if len(row) != 12 or not row[0].strip() or not row[1].strip() or row[2] not in ('FAQ', 'Cache', 'RAG + SD', 'RAG + Target Greedy Fallback', 'RAG + 3B Greedy', 'RAG + Cloud API'):
        raise ValueError('不完整或不成功的歷史紀錄')
    for value in row[3:]:
        if value and (not math.isfinite(float(value)) or float(value) < 0):
            raise ValueError('無效計時或 Token 數')
    if row[2] in ('FAQ', 'Cache') and any(row[i] for i in (6, 7, 8, 11)):
        raise ValueError('FAQ/Cache 不應有新的生成紀錄')
    if row[11] and (not row[11].isdigit()):
        raise ValueError('Output Tokens 必須為非負整數或空白')


def http_json(base_url, method, endpoint, timeout, payload=None, *, headers=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request = urllib.request.Request(base_url.rstrip('/') + endpoint, data=data,
                                     headers={'Content-Type': 'application/json; charset=utf-8', **(headers or {})}, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError('API 未回傳 JSON 物件')
    return value


class GroqHTTPError(RuntimeError):
    def __init__(self, status, body, retry_after=None):
        self.status, self.body, self.retry_after = status, body, retry_after
        super().__init__('本機 API HTTP %s / %s' % (status, body.get('error', 'http_error')))


def groq_http_json(base_url, method, endpoint, timeout, payload=None, *, headers=None):
    try:
        if headers is None:
            return http_json(base_url, method, endpoint, timeout, payload)
        return http_json(base_url, method, endpoint, timeout, payload, headers=headers)
    except urllib.error.HTTPError as exc:
        status, retry = exc.code, (exc.headers or {}).get('Retry-After')
        try:
            body = json.loads(exc.read(32768).decode('utf-8-sig'))
        except (ValueError, UnicodeError, OSError):
            body = {}
        finally:
            exc.close()
        raise GroqHTTPError(status, body if isinstance(body, dict) else {}, retry) from None


def check_groq_response(response, provider='groq', model=GROQ_MODEL):
    """Shared Cloud checks; default arguments preserve the original Groq contract."""
    cloud = response.get('cloud') or {}
    if (response.get('api_mode') != 'integrated_cloud' or cloud.get('provider') != provider
            or cloud.get('model') != model or (response.get('speculative') or {}).get('used')):
        raise ValueError('Cloud 回應的模式、Provider 或模型不符，停止以免混用結果')
    if response.get('answer_source') == 'rag':
        seconds = cloud.get('request_seconds')
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('RAG + Cloud 必須有實際 Cloud API 請求耗時')
    elif cloud.get('request_seconds') is not None or cloud.get('output_token_count') is not None:
        raise ValueError('FAQ/Cache 不應包含新的雲端生成紀錄')


def check_groq_record(row):
    validate_record(row)
    if row[2] not in ('FAQ', 'Cache', 'RAG + Cloud API') or row[8] != '':
        raise ValueError('Cloud 歷史來源不符或含 Greedy 耗時')
    if row[2] == 'RAG + Cloud API' and row[7] == '':
        raise ValueError('Cloud 歷史缺少 Cloud API 請求耗時')


def history_digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode('utf-8')).hexdigest()


def recovered_groq(before, after, question, provider='groq', model=GROQ_MODEL):
    if len(after) != len(before)+1 or after[:-1] != before:
        raise ValueError('中斷後歷史無法唯一配對；請人工確認，禁止自動重送')
    row = after[-1]
    check_groq_record(row)
    if row[0] != question:
        raise ValueError('中斷後歷史題目不符，禁止重送或配對其他請求')
    return {'success': True, 'api_mode': 'integrated_cloud', 'request_id': None,
            'answer': row[1], 'answer_source': {'FAQ':'faq','Cache':'cache','RAG + Cloud API':'rag'}[row[2]],
            'cloud': {'provider':provider,'model':model,
                      'request_seconds': float(row[7]) if row[7] else None,
                      'output_token_count': int(row[11]) if row[11] else None},
            '_history_recovered': True}


def groq_retry_delay(error, retries):
    info = error.body.get('cloud_error') or {}
    delay = info.get('retry_after_seconds')
    if delay is None and error.retry_after is not None:
        try:
            delay = float(error.retry_after)
        except (TypeError, ValueError):
            try:
                delay = parsedate_to_datetime(error.retry_after).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                delay = None
    if type(delay) in (float, int) and math.isfinite(delay) and delay >= 0:
        return delay
    hints = [info.get(name) for name in ('token_reset_seconds','request_reset_seconds')]
    hints = [v for v in hints if type(v) in (int,float) and math.isfinite(v) and v >= 0]
    return max(hints) if hints else 10 * 2 ** (retries-1)


def nvidia_variant_retry_delay(error):
    """Five-second minimum; never retry before an explicit rate-limit reset."""
    info = error.body.get('cloud_error') or {}
    hints = [info.get(name) for name in
             ('retry_after_seconds', 'token_reset_seconds', 'request_reset_seconds')]
    if error.retry_after is not None:
        try:
            hints.append(float(error.retry_after))
        except (TypeError, ValueError):
            try:
                hints.append(parsedate_to_datetime(error.retry_after).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    return max([5] + [v for v in hints if type(v) in (int, float) and math.isfinite(v) and v >= 0])


def groq_submit(client, base_url, timeout, question, history, before, state, state_path, sleep,
                provider='groq', model=GROQ_MODEL, api_mode=None, config_sha256=None):
    retries, rate_retries, transient_retries = 0, 0, 0
    fast_nvidia = api_mode in NVIDIA_APIS - {NVIDIA_API}
    failure_key, last_error_key = provider+'_failure', provider+'_last_error'
    while True:
        try:
            state[failure_key] = None
            write_state(state_path, state)  # Ctrl+C after sending must remain an uncertain POST.
            result = client(base_url, 'POST', '/chat', timeout, {'question':question})
            if result.get('success') is not True or result.get('error'):
                raise GroqHTTPError(500, result)
            return result, retries
        except (GroqHTTPError, urllib.error.URLError, ConnectionError, TimeoutError) as error:
            after = read_csv(history, GROQ_HISTORY_HEADER)
            if after != before:
                return recovered_groq(before, after, question, provider, model), retries
            if isinstance(error, GroqHTTPError):
                info = error.body.get('cloud_error') or {}
                status = info.get('http_status', error.status)
                message = info.get('provider_message') or ''
                # Groq's remaining-requests header refers to the DAILY request budget.
                daily = status == 429 and ((provider == 'groq' and info.get('daily_requests_remaining') == 0) or bool(
                    re.search(r'\b(?:TPD|RPD)\b|per day|daily|每日', str(message), re.I)))
                uncertain = (error.status == 504 or error.body.get('error') in
                             ('csv_recording_failed', 'cloud_connection_failed_not_retried', 'cloud_timeout_not_retried'))
                safe = not uncertain
                state[failure_key] = {'confirmed':safe, 'status':status, 'daily_quota':daily,
                                         'provider_code':info.get('provider_code'),
                                         'provider_message':message, 'retry_count':retries}
                if provider == 'nvidia':
                    # Preserve the server's safe usage evidence for failed rows,
                    # without adding a failed answer to the successful-results CSV.
                    state[failure_key]['diagnostic'] = {k:info[k] for k in
                        ('provider','model','http_status','finish_reason','completion_tokens',
                         'reasoning_tokens','max_tokens','reasoning_effort') if k in info}
                state[last_error_key] = dict(state[failure_key])
                write_state(state_path, state)
                if daily:
                    raise RuntimeError('已確認 %s 每日額度耗盡，停止整批並保留進度' % provider) from None
                if not safe or status not in (429,502,503):
                    raise
                if status == 429:
                    if rate_retries >= 3:raise
                    rate_retries += 1
                else:
                    if transient_retries >= 2:raise
                    transient_retries += 1
                retries += 1
                delay = (nvidia_variant_retry_delay(error) if status == 429 else 5) if fast_nvidia else groq_retry_delay(
                    error, rate_retries if status==429 else transient_retries)
            else:
                # A refused connection/DNS failure proves the POST was not sent.
                # Read timeouts/resets may already have generated and must not be blindly replayed.
                reason = getattr(error, 'reason', error)
                safe = isinstance(reason, (ConnectionRefusedError, socket.gaierror))
                state[failure_key] = {'confirmed':safe, 'retry_count':retries,
                                         'provider_message':'連線尚未建立' if safe else '請求結果不明，先確認歷史與 Cache 狀態'}
                write_state(state_path, state)
                if not safe or transient_retries >= 2:raise
                transient_retries += 1; retries += 1
                delay = 5 if fast_nvidia else 10 * 2 ** (transient_retries-1)
            print('API 限制／暫時失敗：等待 %.4f 秒，重試第 %d 次。' % (delay,retries),flush=True)
            state[failure_key]['retry_count'] = retries
            write_state(state_path,state)
            sleep(delay)
            check_health(client(base_url,'GET','/health',min(timeout,15)),api_mode or provider,model,config_sha256)
            after = read_csv(history,GROQ_HISTORY_HEADER)
            if after != before:
                return recovered_groq(before,after,question,provider,model),retries


def write_state(path, state):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(timing_json(state))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


@contextmanager
def exclusive(path):
    """A separate OS lock prevents two runners from appending the same result."""
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run(plan, output, history, base_url, timeout=180, resume=False, restart=False,
        retry_uncertain=False, client=http_json, references=None, api_mode=VERIFIED_API,
        interval=None, sleep=time.sleep, cloud_model=None, cloud_config_sha256=None):
    started = time.perf_counter()
    variant = api_mode[len('nvidia_'):] if api_mode in NVIDIA_APIS - {NVIDIA_API} else None
    cloud_test = api_mode == GROQ_API or api_mode in NVIDIA_APIS
    if interval is None:
        interval = 0 if variant else 20 if api_mode in NVIDIA_APIS else 10
    provider = 'nvidia' if api_mode in NVIDIA_APIS else 'groq' if api_mode == GROQ_API else None
    model = GROQ_MODEL if api_mode == GROQ_API else (cloud_model or nvidia_model(variant=variant)) if api_mode in NVIDIA_APIS else None
    label = 'Groq' if provider == 'groq' else 'NVIDIA' + (' '+variant if variant else '')
    failure_key, last_error_key = str(provider)+'_failure', str(provider)+'_last_error'
    recovery_key = str(provider)+'_recovery_forbidden'
    if api_mode not in {VERIFIED_API, SD_ONLY_API, THREE_B_API, GROQ_API} | NVIDIA_APIS:
        raise ValueError('不支援的 API 模式')
    if variant:
        if model not in NVIDIA_EXPERIMENTS[variant]['models']:
            raise ValueError('Model ID 與選取的 NVIDIA experiment 不符')
        if not isinstance(cloud_config_sha256,str) or not re.fullmatch('[0-9a-f]{64}',cloud_config_sha256):
            raise ValueError('新的 NVIDIA experiment 必須綁定完整 API 設定的 SHA-256')
    elif api_mode == NVIDIA_API and nvidia_variant(model):
        raise ValueError('此模型請使用 --nvidia-%s，避免寫入 Lightning 的結果' % nvidia_variant(model))
    if cloud_test and (type(interval) not in (int,float) or not math.isfinite(interval) or interval < 0):
        raise ValueError('interval 必須為有限且非負秒數')
    if cloud_test and client is http_json:
        client = groq_http_json
    history_header = GROQ_HISTORY_HEADER if cloud_test else THREE_B_HISTORY_HEADER if api_mode == THREE_B_API else HISTORY_HEADER
    result_header = ['問題分類'] + history_header + (GROQ_EXTRA_HEADER if cloud_test else [])
    if references is not None and [(r['category'], r['question']) for r in references] != list(plan):
        raise ValueError('參考資料與執行題目不符')
    output, history = Path(output).resolve(), Path(history).resolve()
    if output == history or output.with_suffix('.state.json') == history:
        raise ValueError('結果路徑不可指向 API 歷史紀錄')
    if resume and restart:
        raise ValueError('resume 與 restart 不可同時使用')
    preflight = None
    if api_mode in {SD_ONLY_API, THREE_B_API, GROQ_API} | NVIDIA_APIS:
        # Refuse a wrong server before creating or overwriting SD Only results.
        preflight = client(base_url, 'GET', '/health', min(timeout, 15))
        check_health(preflight, api_mode,model,cloud_config_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = output.with_suffix('.state.json')
    with exclusive(output.with_suffix('.lock')):
        digest = hashlib.sha256(json.dumps(plan, ensure_ascii=False).encode('utf-8')).hexdigest()
        expected = {'plan_sha256': digest, 'base_url': base_url, 'history_file': str(history), 'api_mode': api_mode}
        if cloud_test:
            expected.update(provider=provider,model=model)
            if variant:
                expected['cloud_config_sha256'] = cloud_config_sha256
            if restart and output.exists():
                raise ValueError('Cloud 不覆寫既有成功答案；請使用自動續跑，或先自行保存既有結果')
            if output.exists() and not restart:
                resume = True  # Groq re-runs always preserve completed answers.
        if references is not None:
            expected['expectations_sha256'] = hashlib.sha256(json.dumps(references, ensure_ascii=False).encode('utf-8')).hexdigest()
        if output.exists() and not (resume or restart):
            raise ValueError('結果已存在：使用 --resume 續跑，或 --restart 明確重測並覆寫結果')
        if restart:
            print('警告：重測會覆寫本執行器結果，但不會清空 API Cache 或歷史；不是 Cold Cache 測試。', flush=True)
        recovery = None
        if resume:
            print('續跑只驗證題目與結果前綴；無法確認 API 是否曾重啟或 Cache 是否曾被其他用戶改變。', flush=True)
            saved = read_csv(output, result_header)
            state = json.loads(state_path.read_text(encoding='utf-8'))
            # Checkpoints written before mode selection existed belong only to the original API.
            if any(state.get(k, VERIFIED_API if k == 'api_mode' else None) != v for k, v in expected.items()):
                raise ValueError('題庫、分類、API 或歷史路徑變動，拒絕混用結果')
            if len(saved) > len(plan):
                raise ValueError('結果筆數超過題庫')
            for i, row in enumerate(saved):
                if row[:2] != list(plan[i]):
                    raise ValueError('續跑問題分類或順序不符，第 %d 筆' % (i+1))
                if cloud_test:
                    check_groq_record(row[1:13])
                    if row[13:15] != [provider,model]:
                        raise ValueError('Cloud 續跑 CSV 的 Provider/Model 不符')
                else:
                    validate_record(row[1:])
                if api_mode == THREE_B_API:
                    check_3b_only_record(row[1:])
                if api_mode == SD_ONLY_API and (row[9] != '' or row[3] == 'RAG + Target Greedy Fallback'):
                    raise ValueError('SD Only 續跑資料含 Greedy 耗時或備援來源，拒絕混用')
            pending = state.get('pending')
            if pending is not None:
                if cloud_test and state.get(recovery_key):
                    raise ValueError('上次 API 回應的模式／模型不符，不能僅憑歷史 CSV 復原，請先人工確認')
                if pending == len(saved)-1:
                    state['pending'] = None  # CSV was durable before checkpoint completion.
                elif pending != len(saved):
                    raise ValueError('請求檢查點與結果不一致')
                elif cloud_test and (state.get(failure_key) or {}).get('confirmed'):
                    state['pending'] = None  # Explicit failure, safe to retry on a subsequent invocation.
                elif cloud_test:
                    snapshot = state.get('pending_history') or {}
                    current = read_csv(history,history_header)
                    length = snapshot.get('length')
                    if type(length) is not int or history_digest(current[:length]) != snapshot.get('sha256'):
                        raise ValueError('Cloud 中斷檢查點缺少可核對的歷史前綴，請人工確認')
                    if len(current) != length:
                        recovery = recovered_groq(current[:length],current,plan[len(saved)][1],provider,model)
                        print('已從 API 歷史復原成功回答；不重送該題。',flush=True)
                    elif not retry_uncertain:
                        raise ValueError('Cloud 上次請求結果不明且歷史尚無答案；Cache 可能改變。確認後用 --resume --retry-uncertain')
                elif not retry_uncertain:
                    raise ValueError('上次請求狀態不明，Cache 可能已改變；確認後用 --resume --retry-uncertain 重試該題')
                else:
                    print('警告：重試狀態不明請求，可能重複生成／改變 Cache，不能視為未中斷的效能測量。', flush=True)
        else:
            if state_path.exists() and not restart:
                raise ValueError('已有檢查點但缺少結果，請檢查或使用 --restart')
            saved, state = [], dict(expected, pending=None)
            with output.open('w' if restart else 'x', encoding='utf-8-sig', newline='') as stream:
                csv.writer(stream).writerow(result_header)
                stream.flush()
                os.fsync(stream.fileno())
        state['api_mode'] = api_mode
        write_state(state_path, state)
        if len(saved) == len(plan):
            print('所有題目已完成，未呼叫 API。', flush=True)
            if cloud_test:
                print('%s 完成：成功 %d｜失敗 0｜執行 %.4f 秒｜CSV: %s' %
                      (label,len(saved),time.perf_counter()-started,output),flush=True)
            return len(saved)
        if preflight is None:
            check_health(client(base_url, 'GET', '/health', min(timeout, 15)), api_mode,model,cloud_config_sha256)
        with output.open('a', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            for index in range(len(saved), len(plan)):
                category, question = plan[index]
                if variant:
                    check_health(client(base_url,'GET','/health',min(timeout,15)),api_mode,model,cloud_config_sha256)
                before = read_csv(history, history_header)
                state['pending'] = index
                if cloud_test and recovery is None:
                    state['pending_history'] = {'length':len(before),'sha256':history_digest(before)}
                    state[failure_key] = None
                    state[last_error_key] = None
                    state[recovery_key] = False
                write_state(state_path, state)  # Must precede sending the non-idempotent POST.
                try:
                    retries = 0
                    if cloud_test and recovery is not None:
                        response, recovery = recovery, None
                    elif cloud_test:
                        response, retries = groq_submit(client,base_url,timeout,question,history,before,state,state_path,sleep,
                                                       provider,model,api_mode,cloud_config_sha256)
                    else:
                        response = client(base_url, 'POST', '/chat', timeout, {'question': question})
                    if response.get('success') is not True or response.get('error'):
                        raise ValueError('API 問答失敗: ' + str(response.get('error')))
                    if api_mode == SD_ONLY_API:
                        check_sd_only_response(response)
                    if api_mode == THREE_B_API:
                        check_3b_only_response(response)
                    if cloud_test:
                        try:
                            check_groq_response(response,provider,model)
                        except ValueError:
                            state[recovery_key] = True
                            write_state(state_path,state)
                            raise
                    answer = response.get('answer')
                    recovered = cloud_test and response.get('_history_recovered') is True
                    if not isinstance(answer, str) or not answer.strip() or (not response.get('request_id') and not recovered):
                        raise ValueError('API 成功回應不完整')
                    after = read_csv(history, history_header)
                    if not recovered and (len(after) != len(before)+1 or after[:-1] != before):
                        raise ValueError('歷史 CSV 未恰好追加一筆或有其他請求，拒絕配對')
                    row = after[-1]
                    source = {'faq': 'FAQ', 'cache': 'Cache', 'rag': 'RAG + SD'}.get(response.get('answer_source'))
                    if response.get('answer_source') == 'rag' and (response.get('speculative') or {}).get('final_generation_source') == 'target_greedy_fallback':
                        source = 'RAG + Target Greedy Fallback'
                    if api_mode == THREE_B_API and response.get('answer_source') == 'rag':
                        source = 'RAG + 3B Greedy'
                    if cloud_test and response.get('answer_source') == 'rag':
                        source = 'RAG + Cloud API'
                    validate_record(row)
                    if api_mode == THREE_B_API:
                        check_3b_only_record(row)
                    if cloud_test:
                        check_groq_record(row)
                    if api_mode == SD_ONLY_API and row[8] != '':
                        raise ValueError('SD Only 歷史 CSV 的 Greedy 耗時必須留空，不得為0或其他數值')
                    if row[:3] != [question, answer, source]:
                        raise ValueError('API 回應與歷史 CSV 不一致')
                    row = list(row)
                    row[3:11] = [seconds_text(v) for v in row[3:11]]
                    offset = stream.tell()
                    extra = []
                    if cloud_test:
                        cloud = response['cloud']
                        error = state.get(last_error_key) or {}
                        extra = [provider,model,cloud.get('reasoning_tokens'),cloud.get('finish_reason'),
                                 None if recovered else 200,error.get('provider_code'),
                                 error.get('provider_message'),retries]
                    try:
                        writer.writerow([category] + row + extra)
                        stream.flush()
                        os.fsync(stream.fileno())
                    except Exception:
                        stream.seek(offset)
                        stream.truncate()
                        raise
                    state['pending'] = None
                    diagnostic = {'request_id': response.get('request_id'), 'category': category,
                                  'question': question, 'actual': response}
                    if references is not None:
                        diagnostic['expected'] = references[index]
                        if category == 'A':
                            diagnostic['reference_answer_exact_match'] = answer == references[index]['reference_answer']
                    state.setdefault('diagnostics', {})[str(index)] = diagnostic
                    write_state(state_path, state)
                    print('[%d/%d] %s 完成｜%s｜%s 秒｜%s' %
                          (index+1, len(plan), category, source, row[10], question), flush=True)
                    if cloud_test:
                        print('成功 %d 題｜失敗 0 題（待測 %d 題）' % (index+1,len(plan)-index-1),flush=True)
                    if category == 'A' and response.get('faq_accepted') is not True:
                        print('FAQ未命中：%s；Top1=%s Top2=%s margin=%s' %
                              (response.get('faq_rejection_reason') or 'not_exposed_by_api',
                               response.get('faq_top1_score'), response.get('faq_top2_score'),
                               response.get('faq_score_margin')), flush=True)
                    if cloud_test and index+1 < len(plan) and (interval > 0 or not variant):
                        sleep(interval)
                except BaseException as exc:
                    if cloud_test:
                        count = len(read_csv(output,result_header))
                        failed = int(count <= index and not isinstance(exc, KeyboardInterrupt))
                        print('[%d/%d] %s 失敗／中止｜%s｜總耗時未取得｜成功 %d｜失敗 %d｜未完成 %d｜CSV: %s｜執行 %.4f 秒' %
                              (index+1,len(plan),category,question,count,failed,len(plan)-count,output,time.perf_counter()-started),file=sys.stderr)
                    print('已停止，成功資料已保留。請求可能已執行；尤其 timeout 後 Cache 狀態可能已改變。不要直接重送。', file=sys.stderr)
                    raise
        if cloud_test:
            print('%s 完成：成功 %d｜失敗 0｜執行 %.4f 秒｜CSV: %s' %
                  (label,len(plan),time.perf_counter()-started,output),flush=True)
        return len(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--category', choices=list('ABCDEF'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sd-only', action='store_true', help='要求 SD Only API，使用獨立結果及續跑檔')
    mode.add_argument('--3b-only', dest='three_b_only', action='store_true', help='要求 3B Only API，使用獨立結果及續跑檔')
    mode.add_argument('--groq', action='store_true', help='固定 groq / openai/gpt-oss-20b，自動續跑獨立結果')
    mode.add_argument('--nvidia', action='store_true', help='NVIDIA Cloud，模型綁定所選 API 設定檔，獨立結果')
    for variant in NVIDIA_EXPERIMENTS:
        mode.add_argument('--nvidia-'+variant, dest='nvidia_variant', action='store_const', const=variant,
                          help='NVIDIA %s，獨立 CSV/state，綁定模型與完整設定' % variant)
    parser.add_argument('--nvidia-config', type=Path, help='NVIDIA API 使用的 JSON；預設優先選 .local.json，否則範本')
    parser.add_argument('--interval', type=float, default=None,
                        help='Cloud 題間秒數：Bolt 預設0，Groq 預設10，Lightning 預設20；可自行指定')
    parser.add_argument('--history-file', type=Path, default=None,
                        help='API 實際歷史 CSV；遠端 API 必須提供可讀取的共用路徑')
    parser.add_argument('--timeout', type=float, default=180)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--resume', action='store_true')
    group.add_argument('--restart', action='store_true', help='覆寫本執行器結果，重新提問；不清空 API Cache 或歷史')
    parser.add_argument('--retry-uncertain', action='store_true', help='明確允許重試上一個狀態不明請求，須搭配 resume')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0 or (args.retry_uncertain and not args.resume):
        parser.error('timeout 必須為正數；retry-uncertain 必須搭配 resume')
    if args.interval is not None and (not math.isfinite(args.interval) or args.interval < 0):
        parser.error('interval 必須是有限且非負的秒數')
    if args.nvidia_config is not None and not (args.nvidia or args.nvidia_variant):
        parser.error('--nvidia-config 必須搭配 --nvidia 或模型專用旗標')
    try:
        api_mode, output, history = run_paths(args.sd_only, args.three_b_only,args.groq,args.nvidia,args.nvidia_variant)
        settings = nvidia_settings(args.nvidia_config,args.nvidia_variant) if args.nvidia or args.nvidia_variant else None
        run(questions(ROOT/'tests/questions', args.category), output,
            args.history_file if args.history_file is not None else history,
            args.base_url, args.timeout, args.resume, args.restart, args.retry_uncertain,
            references=expectations(ROOT/'tests/questions', args.category), api_mode=api_mode,interval=args.interval,
            cloud_model=settings['cloud']['model'] if settings else None,
            cloud_config_sha256=fingerprint(settings) if args.nvidia_variant else None)
    except (Exception, KeyboardInterrupt) as exc:
        parser.exit(1, '測試停止: %s\n' % exc)


if __name__ == '__main__':
    main()
