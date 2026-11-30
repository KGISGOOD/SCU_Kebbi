"""Sequential V6 HTTP runner. Reads authoritative API history; never writes it."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import urllib.request
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from baseline_api.timing_output import seconds_text, timing_json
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


def run_paths(sd_only=False, three_b_only=False):
    """Keep original defaults; SD Only has its own CSV, checkpoint and lock."""
    if sd_only and three_b_only:
        raise ValueError('SD Only 與 3B Only 不可同時選取')
    if three_b_only:
        return (THREE_B_API, ROOT/'tests/results/v6_3b_only_test_results.csv',
                ROOT/'experiments/results/api_logs/v6_3b_only_chat_history.csv')
    if sd_only:
        return (SD_ONLY_API, ROOT/'tests/results/v6_sd_only_test_results.csv',
                ROOT/'experiments/results/api_logs/v6_sd_only_chat_history.csv')
    return (VERIFIED_API, ROOT/'tests/results/v6_test_results.csv',
            ROOT/'experiments/results/api_logs/v6_chat_history.csv')


def check_health(health, api_mode):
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
    if len(row) != 12 or not row[0].strip() or not row[1].strip() or row[2] not in ('FAQ', 'Cache', 'RAG + SD', 'RAG + Target Greedy Fallback', 'RAG + 3B Greedy'):
        raise ValueError('不完整或不成功的歷史紀錄')
    for value in row[3:]:
        if value and (not math.isfinite(float(value)) or float(value) < 0):
            raise ValueError('無效計時或 Token 數')
    if row[2] in ('FAQ', 'Cache') and any(row[i] for i in (6, 7, 8, 11)):
        raise ValueError('FAQ/Cache 不應有新的生成紀錄')
    if row[11] and (not row[11].isdigit()):
        raise ValueError('Output Tokens 必須為非負整數或空白')


def http_json(base_url, method, endpoint, timeout, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request = urllib.request.Request(base_url.rstrip('/') + endpoint, data=data,
                                     headers={'Content-Type': 'application/json; charset=utf-8'}, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError('API 未回傳 JSON 物件')
    return value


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
        retry_uncertain=False, client=http_json, references=None, api_mode=VERIFIED_API):
    if api_mode not in (VERIFIED_API, SD_ONLY_API, THREE_B_API):
        raise ValueError('不支援的 API 模式')
    history_header = THREE_B_HISTORY_HEADER if api_mode == THREE_B_API else HISTORY_HEADER
    result_header = ['問題分類'] + history_header
    if references is not None and [(r['category'], r['question']) for r in references] != list(plan):
        raise ValueError('參考資料與執行題目不符')
    output, history = Path(output).resolve(), Path(history).resolve()
    if output == history or output.with_suffix('.state.json') == history:
        raise ValueError('結果路徑不可指向 API 歷史紀錄')
    if resume and restart:
        raise ValueError('resume 與 restart 不可同時使用')
    preflight = None
    if api_mode in (SD_ONLY_API, THREE_B_API):
        # Refuse a wrong server before creating or overwriting SD Only results.
        preflight = client(base_url, 'GET', '/health', min(timeout, 15))
        check_health(preflight, api_mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = output.with_suffix('.state.json')
    with exclusive(output.with_suffix('.lock')):
        digest = hashlib.sha256(json.dumps(plan, ensure_ascii=False).encode('utf-8')).hexdigest()
        expected = {'plan_sha256': digest, 'base_url': base_url, 'history_file': str(history), 'api_mode': api_mode}
        if references is not None:
            expected['expectations_sha256'] = hashlib.sha256(json.dumps(references, ensure_ascii=False).encode('utf-8')).hexdigest()
        if output.exists() and not (resume or restart):
            raise ValueError('結果已存在：使用 --resume 續跑，或 --restart 明確重測並覆寫結果')
        if restart:
            print('警告：重測會覆寫本執行器結果，但不會清空 API Cache 或歷史；不是 Cold Cache 測試。', flush=True)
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
                validate_record(row[1:])
                if api_mode == THREE_B_API:
                    check_3b_only_record(row[1:])
                if api_mode == SD_ONLY_API and (row[9] != '' or row[3] == 'RAG + Target Greedy Fallback'):
                    raise ValueError('SD Only 續跑資料含 Greedy 耗時或備援來源，拒絕混用')
            pending = state.get('pending')
            if pending is not None:
                if pending == len(saved)-1:
                    state['pending'] = None  # CSV was durable before checkpoint completion.
                elif pending != len(saved):
                    raise ValueError('請求檢查點與結果不一致')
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
            return len(saved)
        if preflight is None:
            check_health(client(base_url, 'GET', '/health', min(timeout, 15)), api_mode)
        with output.open('a', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            for index in range(len(saved), len(plan)):
                category, question = plan[index]
                before = read_csv(history, history_header)
                state['pending'] = index
                write_state(state_path, state)  # Must precede sending the non-idempotent POST.
                try:
                    response = client(base_url, 'POST', '/chat', timeout, {'question': question})
                    if response.get('success') is not True or response.get('error'):
                        raise ValueError('API 問答失敗: ' + str(response.get('error')))
                    if api_mode == SD_ONLY_API:
                        check_sd_only_response(response)
                    if api_mode == THREE_B_API:
                        check_3b_only_response(response)
                    answer = response.get('answer')
                    if not isinstance(answer, str) or not answer.strip() or not response.get('request_id'):
                        raise ValueError('API 成功回應不完整')
                    after = read_csv(history, history_header)
                    if len(after) != len(before)+1 or after[:-1] != before:
                        raise ValueError('歷史 CSV 未恰好追加一筆或有其他請求，拒絕配對')
                    row = after[-1]
                    source = {'faq': 'FAQ', 'cache': 'Cache', 'rag': 'RAG + SD'}.get(response.get('answer_source'))
                    if response.get('answer_source') == 'rag' and (response.get('speculative') or {}).get('final_generation_source') == 'target_greedy_fallback':
                        source = 'RAG + Target Greedy Fallback'
                    if api_mode == THREE_B_API and response.get('answer_source') == 'rag':
                        source = 'RAG + 3B Greedy'
                    validate_record(row)
                    if api_mode == THREE_B_API:
                        check_3b_only_record(row)
                    if api_mode == SD_ONLY_API and row[8] != '':
                        raise ValueError('SD Only 歷史 CSV 的 Greedy 耗時必須留空，不得為0或其他數值')
                    if row[:3] != [question, answer, source]:
                        raise ValueError('API 回應與歷史 CSV 不一致')
                    row = list(row)
                    row[3:11] = [seconds_text(v) for v in row[3:11]]
                    offset = stream.tell()
                    try:
                        writer.writerow([category] + row)
                        stream.flush()
                        os.fsync(stream.fileno())
                    except Exception:
                        stream.seek(offset)
                        stream.truncate()
                        raise
                    state['pending'] = None
                    diagnostic = {'request_id': response['request_id'], 'category': category,
                                  'question': question, 'actual': response}
                    if references is not None:
                        diagnostic['expected'] = references[index]
                        if category == 'A':
                            diagnostic['reference_answer_exact_match'] = answer == references[index]['reference_answer']
                    state.setdefault('diagnostics', {})[str(index)] = diagnostic
                    write_state(state_path, state)
                    print('[%d/%d] %s 完成｜%s｜%s 秒｜%s' %
                          (index+1, len(plan), category, source, row[10], question), flush=True)
                    if category == 'A' and response.get('faq_accepted') is not True:
                        print('FAQ未命中：%s；Top1=%s Top2=%s margin=%s' %
                              (response.get('faq_rejection_reason') or 'not_exposed_by_api',
                               response.get('faq_top1_score'), response.get('faq_top2_score'),
                               response.get('faq_score_margin')), flush=True)
                except BaseException:
                    print('已停止，成功資料已保留。請求可能已執行；尤其 timeout 後 Cache 狀態可能已改變。不要直接重送。', file=sys.stderr)
                    raise
        return len(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--category', choices=list('ABCDEF'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sd-only', action='store_true', help='要求 SD Only API，使用獨立結果及續跑檔')
    mode.add_argument('--3b-only', dest='three_b_only', action='store_true', help='要求 3B Only API，使用獨立結果及續跑檔')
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
    try:
        api_mode, output, history = run_paths(args.sd_only, args.three_b_only)
        run(questions(ROOT/'tests/questions', args.category), output,
            args.history_file if args.history_file is not None else history,
            args.base_url, args.timeout, args.resume, args.restart, args.retry_uncertain,
            references=expectations(ROOT/'tests/questions', args.category), api_mode=api_mode)
    except (Exception, KeyboardInterrupt) as exc:
        parser.exit(1, '測試停止: %s\n' % exc)


if __name__ == '__main__':
    main()
