"""OpenAI-compatible text generation only; routing and RAG stay in IntegratedQA."""
from copy import deepcopy
from email.utils import parsedate_to_datetime
import http.client
import json
import logging
import math
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

PROVIDERS = {'groq': 'GROQ_API_KEY', 'nvidia': 'NVIDIA_API_KEY'}
GROQ_GPT_OSS_MODELS = {'openai/gpt-oss-20b', 'openai/gpt-oss-120b'}
# NVIDIA's model-specific NIM references document this same parameter for these
# two models. This is NOT a blanket permission for other NVIDIA reasoning models.
NVIDIA_REASONING_MODELS = {'openai/gpt-oss-20b', 'openai/gpt-oss-120b'}
NVIDIA_THINKING_MODELS = {'nvidia/nemotron-3.5-lightning-30b-a3b'}
# One registry for API history routing, CLI selection and batch output paths.
# Bolt: Build adds stg/ automatically; direct gateway calls require the prefix.
# Keep BOTH documented IDs explicit; never silently rewrite a configured ID.
NVIDIA_EXPERIMENTS = {
    'bolt': {
        'models': ('nvidia/nemotron-3.5-bolt-e4b', 'stg/nvidia/nemotron-3.5-bolt-e4b'),
        'config_stem': 'integrated_baseline_v1.cloud.nvidia.bolt_e4b',
    },
    'glm': {
        'models': ('z-ai/glm-5.3-flash',),
        'config_stem': 'integrated_baseline_v1.cloud.nvidia.glm_5_3_flash',
    },
    'mistral': {
        'models': ('mistralai/mistral-large-4-1t-a52b',),
        'config_stem': 'integrated_baseline_v1.cloud.nvidia.mistral_large_4',
    },
}
NVIDIA_THINKING_MODELS.update(NVIDIA_EXPERIMENTS['bolt']['models'])
NVIDIA_REASONING_VALUES = {model: ('low', 'medium', 'high') for model in NVIDIA_REASONING_MODELS}
NVIDIA_REASONING_VALUES['mistralai/mistral-large-4-1t-a52b'] = ('none', 'high')
# GLM's model card describes low/high/max and chat-template clear_thinking,
# but the HOSTED request schema lists neither reasoning_effort nor template kwargs:
# https://docs.api.nvidia.com/nim/reference/z-ai-glm-5-3-flash-infer
# Do not guess wire fields from a self-hosted/upstream template. The GLM profile
# sends only confirmed common fields and does NOT claim low reasoning is active.


def nvidia_variant(model):
    return next((name for name, spec in NVIDIA_EXPERIMENTS.items() if model in spec['models']), None)


def nvidia_history_filename(model):
    variant = nvidia_variant(model)
    return 'v6_nvidia_%s_chat_history.csv' % variant if variant else 'v6_nvidia_chat_history.csv'


LOG = logging.getLogger('baseline_api.cloud')
REQUEST_HEADERS = {'Content-Type': 'application/json', 'Accept': 'application/json',
                   'User-Agent': 'SCU-Kebbi-V6/1.0'}


class CloudError(RuntimeError):
    """Sanitized, transient request failure; never an answer or Cache entry."""
    def __init__(self, code, status=502, diagnostic=None):
        self.code, self.status, self.diagnostic = code, status, diagnostic
        super().__init__(code)


def safe_error_text(value, messages, key):
    """Return a bounded single-line field, never a request/body/header dump."""
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return None
    text = str(value)
    # Never retain excerpts from a provider which echoes the submitted prompt.
    # Treat any 16-character overlap as sensitive, even inside escaped JSON.
    decoded = text.replace('\\n', '\n').replace('\\"', '"')
    for message in messages:
        content = message['content']
        if content and (content in decoded or (len(content) >= 16 and any(
                content[i:i+16] in decoded for i in range(len(content)-15)))):
            return '[omitted: provider echoed request content]'
    for secret in (key, *(os.environ.get(name, '') for name in PROVIDERS.values())):
        if secret:
            text = text.replace(secret, '[REDACTED]')
    text = re.sub(r'(?i)\b(?:gsk_|nvapi-|sk-)[A-Za-z0-9_-]+', '[REDACTED]', text)
    text = re.sub(r'(?i)\bBearer\s+[^\s,;"<>]+', '[REDACTED]', text)
    # Header or request-field echoes may contain credentials or partial context
    # that cannot be reliably reconstructed. Omit the whole field conservatively.
    if re.search(r'(?i)authorization|["\'](?:messages|prompt|context|api_key)["\']\s*:', text):
        return '[omitted: provider echoed sensitive request fields]'
    return re.sub(r'[\x00-\x1f\x7f-\x9f]+', ' ', text)[:512]


def provider_error(raw, messages, key):
    """Allowlist JSON error fields only; never log raw JSON, HTML or headers."""
    try:
        body = json.loads(raw.decode('utf-8'))
    except (ValueError, UnicodeError):
        body = None
    error = body.get('error') if isinstance(body, dict) else None
    if isinstance(error, dict):
        return {name: safe_error_text(error.get(field), messages, key) for name, field in
                [('provider_code', 'code'), ('provider_type', 'type'), ('provider_message', 'message')]}
    # Common gateway/WAF plain-text error, without copying its HTML/error page.
    match = re.search(rb'(?i)\berror\s+code\s*:\s*([0-9]{3,5})\b', raw)
    if match:
        return {'provider_code': match.group(1).decode('ascii'),
                'provider_message': 'Upstream gateway returned this error code (non-JSON response).'}
    return {'provider_message': 'Non-standard provider error body omitted; no request content logged.'}


def rate_limit_info(headers):
    """Allowlist numeric waiting hints only; never forward arbitrary headers."""
    result = {}
    value = headers.get('Retry-After', '')
    try:
        delay = float(value)
    except (ValueError, TypeError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            delay = None
    if delay is not None and math.isfinite(delay):
        result['retry_after_seconds'] = max(0., delay)
    for header, name in [('x-ratelimit-reset-tokens', 'token_reset_seconds'),
                         ('x-ratelimit-reset-requests', 'request_reset_seconds')]:
        value = headers.get(header, '')
        if isinstance(value, str) and re.fullmatch(r'(?:\d+(?:\.\d+)?[hms])+', value):
            result[name] = sum(float(n)*{'h':3600,'m':60,'s':1}[u]
                               for n,u in re.findall(r'(\d+(?:\.\d+)?)([hms])', value))
    remaining = headers.get('x-ratelimit-remaining-requests', '')
    if isinstance(remaining, str) and remaining.isdigit():
        result['daily_requests_remaining'] = int(remaining)
    return result


def validate_cloud(config):
    options = config.get('cloud')
    keys = {'provider', 'model', 'base_url', 'timeout_seconds', 'max_retries', 'generation'}
    if not isinstance(options, dict) or set(options) != keys:
        raise ValueError('cloud requires provider/model/base_url/timeout_seconds/max_retries/generation; no API keys in JSON')
    if options['provider'] not in PROVIDERS:
        raise ValueError('cloud provider must be groq or nvidia')
    if not isinstance(options['base_url'], str):
        raise ValueError('cloud base_url must be a string')
    url = urllib.parse.urlsplit(options['base_url'])
    if (url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment
            or not url.path.rstrip('/').endswith('/v1')):
        raise ValueError('cloud base_url must be HTTPS, end in /v1 and contain no credentials/query')
    if not isinstance(options['model'], str) or not options['model'].strip():
        raise ValueError('explicit Cloud Model ID required')
    timeout = options['timeout_seconds']
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 180:
        raise ValueError('cloud timeout_seconds must be in (0,180]')
    retries = options['max_retries']
    if type(retries) is not int or retries not in (0, 1):
        raise ValueError('cloud max_retries must be 0 or 1 (only explicit HTTP 429 is retried)')
    if timeout * (retries + 1) + 2 * retries >= config['request_timeout_seconds']:
        raise ValueError('local request_timeout_seconds must exceed the complete Cloud timeout/retry budget')
    params = options['generation']
    # Only a small common, explicit API subset. Never silently remove unsupported parameters.
    if not isinstance(params, dict) or set(params) - {'reasoning_effort', 'enable_thinking'} != {'temperature', 'top_p'}:
        raise ValueError('Cloud generation requires temperature/top_p; reasoning options must match documented provider/model support')
    if 'enable_thinking' in params:
        if options['provider'] != 'nvidia' or options['model'] not in NVIDIA_THINKING_MODELS:
            raise ValueError('enable_thinking requires a documented NVIDIA Lightning or Bolt model ID')
        if type(params['enable_thinking']) is not bool:
            raise ValueError('enable_thinking must be a JSON boolean, true or false')
    if 'reasoning_effort' in params:
        allowed = ({model: ('low', 'medium', 'high') for model in GROQ_GPT_OSS_MODELS}
                   if options['provider'] == 'groq' else NVIDIA_REASONING_VALUES)
        if options['model'] not in allowed:
            raise ValueError('reasoning_effort is not confirmed for this hosted provider/model; GLM overrides are deliberately omitted')
        if params['reasoning_effort'] not in allowed[options['model']]:
            raise ValueError('invalid reasoning_effort for selected provider/model: ' + options['model'])
    for key, lower, upper in [('temperature', 0, 1), ('top_p', 0, 1)]:
        value = params[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper or (key == 'top_p' and value == 0):
            raise ValueError('invalid Cloud ' + key)
    if 'speculative' in config or 'model' in config:
        raise ValueError('Cloud config must not request local Target/Draft resources')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward Authorization to another endpoint.


class CloudLLM:
    def __init__(self, config):
        validate_cloud(config)
        self.options = deepcopy(config['cloud'])
        self.env_name = PROVIDERS[self.options['provider']]
        if not os.environ.get(self.env_name, '').strip():
            raise ValueError('請先在啟動 API 的 PowerShell 設定環境變數 ' + self.env_name + '；金鑰不應寫入設定檔。')
        self.max_new_tokens = config['max_new_tokens']
        self.strict_max_input_tokens = config['max_input_tokens']
        self.identity = dict(self.options, max_new_tokens=self.max_new_tokens,
                             prompt_transport='structured_system_user_messages',
                             input_token_count='unavailable_without_provider_tokenizer',
                             local_token_budget_enforced=False, truncation=False)
        self.opener = urllib.request.build_opener(NoRedirect())
        self.last = None
        LOG.info('Cloud configured provider=%s model=%s endpoint=%s key_env=%s key_configured=True',
                 self.options['provider'], self.options['model'],
                 self.options['base_url'].rstrip('/') + '/chat/completions', self.env_name)

    def prepare_prompt(self, context, question, version):
        from experiments.baselines.rag_baseline.prompts import build_messages
        return build_messages(context, question, prompt_version=version)

    def generate(self, messages, **overrides):
        if overrides:
            raise ValueError('Cloud uses configured parameters only')
        self.last = None
        if (not isinstance(messages, list) or len(messages) != 2
                or [m.get('role') for m in messages] != ['system', 'user']):
            raise ValueError('Cloud requires the shared full System/User prompt')
        key = os.environ.get(self.env_name, '').strip()
        if not key:
            raise CloudError('cloud_api_key_missing')
        params = dict(self.options['generation'])
        thinking = params.pop('enable_thinking', None)
        token_key = 'max_completion_tokens' if self.options['provider'] == 'groq' else 'max_tokens'
        payload = dict(model=self.options['model'], messages=messages, stream=False, **params)
        if thinking is not None:
            payload['chat_template_kwargs'] = {'enable_thinking': thinking}
        payload[token_key] = self.max_new_tokens
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        start = time.perf_counter()
        for attempt in range(self.options['max_retries'] + 1):
            request = urllib.request.Request(self.options['base_url'].rstrip('/') + '/chat/completions', data=data,
                headers=dict(REQUEST_HEADERS, Authorization='Bearer ' + key), method='POST')
            try:
                with self.opener.open(request, timeout=self.options['timeout_seconds']) as response:
                    if response.status != 200:
                        raise CloudError('cloud_unexpected_http_status')
                    raw = response.read(8 * 1024 * 1024 + 1)
                    if len(raw) > 8 * 1024 * 1024:
                        raise CloudError('cloud_response_too_large')
                    result = json.loads(raw.decode('utf-8'))
                break
            except urllib.error.HTTPError as exc:
                status = exc.code
                retry_after = exc.headers.get('Retry-After', '1') if exc.headers else '1'
                try:
                    raw_error = exc.read(16 * 1024)
                except (OSError, http.client.HTTPException):
                    raw_error = b''
                finally:
                    exc.close()
                diagnostic = {'provider': self.options['provider'], 'model': self.options['model'],
                              'endpoint': request.full_url, 'http_status': status,
                              'api_key_env': self.env_name, 'api_key_configured': bool(key),
                              'request_headers': dict(REQUEST_HEADERS),
                              'generation': dict(params, **{token_key: self.max_new_tokens}, stream=False,
                                                 **({'chat_template_kwargs': payload['chat_template_kwargs']}
                                                    if thinking is not None else {})),
                              'message_roles': [m['role'] for m in messages],
                              'message_char_counts': [len(m['content']) for m in messages],
                              **rate_limit_info(exc.headers or {}),
                              **provider_error(raw_error, messages, key)}
                LOG.warning('Cloud request rejected: %s', json.dumps(diagnostic, ensure_ascii=False))
                if status == 429 and attempt < self.options['max_retries']:
                    try:
                        delay = float(retry_after)
                    except (ValueError, TypeError):
                        delay = 1
                    if math.isfinite(delay) and 0 <= delay <= 2:
                        time.sleep(delay)
                        continue
                suffix = '_check_model_and_parameters' if status in (400, 404, 422) else ''
                raise CloudError('cloud_http_' + str(status) + suffix, 503 if status == 429 else 502,
                                 diagnostic=diagnostic) from None
            except (TimeoutError, socket.timeout):
                raise CloudError('cloud_timeout_not_retried', 504) from None
            except urllib.error.URLError as exc:
                timeout = isinstance(exc.reason, (TimeoutError, socket.timeout))
                raise CloudError('cloud_timeout_not_retried' if timeout else 'cloud_connection_failed_not_retried',
                                 504 if timeout else 502) from None
            except (OSError, http.client.HTTPException):
                raise CloudError('cloud_connection_failed_not_retried') from None
            except (ValueError, UnicodeError):
                raise CloudError('cloud_invalid_json') from None
        try:
            choice = result['choices'][0]
            answer, finish = choice['message']['content'], choice['finish_reason']
            usage = result.get('usage') or {}
            tokens = usage.get('completion_tokens')
            details = usage.get('completion_tokens_details')
            reasoning = details.get('reasoning_tokens') if isinstance(details, dict) else None
            reasoning = reasoning if type(reasoning) is int and reasoning >= 0 else None
            if not isinstance(answer, str) or not answer.strip():
                if self.options['provider'] in ('groq', 'nvidia'):
                    # Provider fields are untrusted: only numeric usage and known
                    # stop labels are safe. Never log message/reasoning/raw usage.
                    diagnostic = {
                        'provider': self.options['provider'], 'model': self.options['model'], 'http_status': 200,
                        'provider_code': 'cloud_empty_answer',
                        'provider_message': 'Provider returned no usable answer; inspect finish_reason and token usage.',
                        'finish_reason': finish if finish in ('stop', 'length', 'content_filter', 'tool_calls', 'function_call')
                                         else None if finish is None else 'unrecognized',
                        'completion_tokens': tokens if type(tokens) is int and tokens >= 0 else None,
                        'reasoning_tokens': reasoning,
                        token_key: payload[token_key],
                        'reasoning_effort': params.get('reasoning_effort'),
                    }
                    if thinking is not None:
                        diagnostic['enable_thinking'] = thinking
                    LOG.warning('Cloud empty answer: %s', json.dumps(diagnostic, ensure_ascii=False))
                    raise CloudError('cloud_empty_answer', diagnostic=diagnostic)
                raise CloudError('cloud_empty_answer')
            if finish not in ('stop', 'length'):
                raise CloudError('cloud_unsupported_finish_reason')
            if tokens is not None and (type(tokens) is not int or tokens < 0):
                raise CloudError('cloud_invalid_usage')
        except (KeyError, IndexError, TypeError, AttributeError):
            raise CloudError('cloud_invalid_completion') from None
        self.last = {'provider': self.options['provider'], 'model': self.options['model'],
                     'response_model': result.get('model'),
                     'request_seconds': time.perf_counter() - start, 'attempts': attempt + 1,
                     'output_token_count': tokens, 'finish_reason': finish, 'truncated': finish == 'length'}
        if (self.options['provider'] == 'nvidia' or
                (self.options['provider'] == 'groq' and self.options['model'] in GROQ_GPT_OSS_MODELS)):
            self.last['reasoning_tokens'] = reasoning
        return answer  # Never rewrite, strip or truncate the provider's answer.


def create_cloud_adapter(root, config):
    from experiments.shared.a0_adapter import A0Adapter
    llm = CloudLLM(config)  # Check credentials before hashing/loading local BGE resources.
    return A0Adapter(root, config, llm_factory=lambda _: llm)
