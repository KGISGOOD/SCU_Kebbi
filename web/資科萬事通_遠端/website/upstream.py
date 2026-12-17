"""One-shot HTTP transport to V6; no retries, model imports, or answer rewriting."""
import http.client
import json
import math
import socket
from urllib.parse import urlsplit

from django.conf import settings

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class UpstreamError(Exception):
    def __init__(self, status, message, uncertain=False):
        self.status, self.message, self.uncertain = status, message, uncertain
        super().__init__(message)


def request(method, endpoint, body=None):
    url = urlsplit(settings.FASTAPI_BASE_URL)
    connection_type = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
    timeout = settings.FASTAPI_HEALTH_TIMEOUT_SECONDS if method == 'GET' else settings.FASTAPI_TIMEOUT_SECONDS
    connection = connection_type(url.hostname, url.port, timeout=timeout)
    payload = json.dumps(body, ensure_ascii=False).encode('utf-8') if body is not None else None
    try:
        connection.request(method, url.path.rstrip('/') + endpoint, payload,
                           {'Content-Type': 'application/json', 'Accept': 'application/json', 'Connection': 'close'})
        response = connection.getresponse()
        if response.status != 200:
            if response.status == 503:
                raise UpstreamError(503, '問答服務忙碌或尚未就緒，請稍後再試。')
            if response.status == 504:
                raise UpstreamError(504, '問答逾時；上游可能仍在處理，請勿立即重送。', uncertain=True)
            if response.status in (400, 422):
                raise UpstreamError(400, '問答服務拒絕此輸入，請調整問題。')
            raise UpstreamError(502, '問答服務未成功回覆，請確認服務狀態。')
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise UpstreamError(502, '問答服務回應過大，請確認服務狀態。', uncertain=method == 'POST')
        data = json.loads(raw.decode('utf-8-sig'))
        if not isinstance(data, dict):
            raise ValueError
        return data
    except UpstreamError:
        raise
    except (TimeoutError, socket.timeout):
        raise UpstreamError(504, '問答逾時；上游可能仍在處理，請勿立即重送。', uncertain=method == 'POST') from None
    except (ConnectionRefusedError, socket.gaierror):
        raise UpstreamError(503, '無法連線到問答服務，請確認 FastAPI 已啟動。') from None
    except (OSError, http.client.HTTPException):
        raise UpstreamError(502, '問答連線中斷；請求可能已執行，請先確認服務狀態。', uncertain=method == 'POST') from None
    except (ValueError, UnicodeError, RecursionError):
        raise UpstreamError(502, '問答服務未提供有效 JSON，請確認服務狀態。', uncertain=method == 'POST') from None
    finally:
        connection.close()


def ask(question):
    data = request('POST', '/chat', {'question': question})
    if data.get('success') is not True or not isinstance(data.get('answer'), str) or not data['answer'].strip():
        raise UpstreamError(502, '問答服務沒有提供成功且非空白的答案。')
    stats = {}
    for key, name in (('answer_source', 'source'), ('api_mode', 'mode')):
        if isinstance(data.get(key), str):
            stats[name] = data[key]
    for key, name in (('faq_accepted', 'faq'), ('cache_hit', 'cache')):
        if type(data.get(key)) is bool:
            stats[name] = data[key]
    def measured(value):
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1e12
    if measured(data.get('latency_seconds')):
        stats['latency'] = data['latency_seconds']
    stages = data.get('stage_timings')
    if isinstance(stages, dict):
        stats['stages'] = {k: v for k, v in list(stages.items())[:30] if measured(v)}
    return {'answer': data['answer'], 'stats': stats}
