import atexit
import hashlib
import importlib
import json
import sys
import threading
import uuid
from urllib.parse import urlsplit

from django.conf import settings
from django.core.cache import cache
from django.core.exceptions import RequestDataTooBig
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from . import upstream
from . import speech_diagnostics

_requests_lock = threading.Lock()
_speech_lock = threading.Lock()
_speech_module = None


def reply(data, status=200):
    response = JsonResponse(data, status=status, json_dumps_params={'ensure_ascii': False, 'allow_nan': False})
    response['Cache-Control'] = 'no-store'
    if status == 503:
        response['Retry-After'] = '2'
    return response


def csrf_failure(request, reason=''):
    return reply({'error': '網站驗證失敗，請重新整理網頁後再試。'}, 403)


def read_json(request):
    if request.content_type != 'application/json':
        raise ValueError('請送出 JSON。')
    try:
        result = json.loads(request.body.decode('utf-8'))
    except (ValueError, UnicodeError, RequestDataTooBig, RecursionError):
        raise ValueError('訊息格式或長度不正確。') from None
    if not isinstance(result, dict):
        raise ValueError('請送出 JSON 物件。')
    return result


@require_GET
@ensure_csrf_cookie
def home(request):
    return render(request, 'website/index.html')


@require_POST
def chat(request):
    try:
        body = read_json(request)
        question = body.get('message')
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 4000:
            raise ValueError('請輸入 1 至 4,000 字的問題。')
    except ValueError as exc:
        return reply({'error': str(exc)}, 400)
    try:
        request_id = str(uuid.UUID(request.headers.get('X-Request-ID', '')))
    except (ValueError, AttributeError):
        return reply({'error': '請重新整理網頁後再送出有效問題。'}, 400)
    identity = request.COOKIES.get(settings.CSRF_COOKIE_NAME, '')
    key = 'chat:' + hashlib.sha256((identity + ':' + request_id).encode()).hexdigest()
    digest = hashlib.sha256(question.encode('utf-8')).hexdigest()
    with _requests_lock:
        previous = cache.get(key)
        if previous:
            if previous['digest'] != digest:
                return reply({'error': '請求編號已被其他問題使用。'}, 409)
            if previous['state'] == 'pending':
                return reply({'error': '此問題仍在處理，請勿重複送出。'}, 503)
            return reply(previous['result'], previous['status'])
        cache.set(key, {'state': 'pending', 'digest': digest})
    try:
        result, status = upstream.ask(question), 200
    except upstream.UpstreamError as exc:
        result, status = {'error': exc.message, 'uncertain': exc.uncertain}, exc.status
    except Exception:
        result, status = {'error': '網站暫時無法完成問答；請勿立即重送。', 'uncertain': True}, 502
    with _requests_lock:
        cache.set(key, {'state': 'complete', 'digest': digest, 'result': result, 'status': status})
    return reply(result, status)


@require_GET
def health(request):
    try:
        data = upstream.request('GET', '/health')
        ready = data.get('status') == 'ready' and data.get('models_ready') is True
        qa = {k: data[k] for k in ('status', 'busy', 'accepting_requests') if k in data}
        return reply({'website': 'ready', 'qa': qa, 'status': 'ready' if ready else 'degraded'}, 200 if ready else 503)
    except upstream.UpstreamError:
        return reply({'website': 'ready', 'qa': {'status': 'unavailable'}, 'status': 'degraded'}, 503)


@require_GET
def site(request):
    return reply({'app': 'scu-django', 'v6_port': urlsplit(settings.FASTAPI_BASE_URL).port})


def get_speech():
    global _speech_module
    with _speech_lock:
        if _speech_module is None:
            path = str(settings.BASE_DIR / '02_語音服務')
            if path not in sys.path:
                sys.path.insert(0, path)
            _speech_module = importlib.import_module('speech_api')
            atexit.register(_speech_module.speech_pool.close)
        return _speech_module


@require_http_methods(['GET', 'POST'])
def speech(request):
    service = get_speech()
    if request.method == 'GET':
        try:
            return reply(speech_diagnostics.status(service))
        except Exception:
            return reply({'error': '無法讀取語音設定，請確認網站環境與設定檔權限。'}, 503)
    try:
        body = read_json(request)
        state = service.status()
        if not state['configured']:
            return reply({'error': state['message']}, 503)
        return reply(service.speak(body.get('sentences')))
    except service.SpeechError as exc:
        return reply({'error': str(exc)}, exc.status)
    except ValueError:
        return reply({'error': '請提供有效的朗讀內容。'}, 400)
    except Exception:
        return reply({'error': '語音服務暫時無法使用。'}, 502)


@require_POST
def speech_warm(request):
    service = get_speech()
    try:
        if not service.status()['configured']:
            return reply({'warmed': 0})
        return reply(service.speech_pool.warm(service.speech_settings()))
    except Exception:
        return reply({'error': '語音預連線暫時無法使用。'}, 502)
