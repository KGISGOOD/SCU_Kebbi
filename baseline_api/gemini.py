"""Gemini generation adapter for the shared A0 retrieval pipeline."""
from importlib.metadata import version
import os
import time

from .cloud import CloudError, CloudLLM, rate_limit_info, validate_cloud

MODEL = 'gemini-3.5-flash-lite'
ENDPOINT = 'https://generativelanguage.googleapis.com'
API_VERSION = 'v1beta'
SDK_VERSION = '4.6.0'
KEY_ENV = 'GEMINI_API_KEY'


def validate_gemini(config):
    options = config['cloud']
    params = options['generation']
    if (options['model'] != MODEL or options['base_url'] != ENDPOINT or options['max_retries'] != 0
            or not isinstance(params, dict) or params != {'temperature': 0, 'thinking_level': 'minimal'}
            or type(params['temperature']) is not int
            or config.get('benchmark') != {'faq_enabled': False, 'cache_enabled': False}
            or 'model' in config or 'speculative' in config):
        raise ValueError('Gemini requires the RAG-only benchmark configuration and native Gemini endpoint')


def create_client(key, config):
    try:
        if version('langchain-google-genai') != SDK_VERSION:
            raise ValueError('Unsupported Gemini SDK version')
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=MODEL, api_key=key, client_options=ENDPOINT, api_version=API_VERSION, vertexai=False,
            temperature=config['cloud']['generation']['temperature'],
            thinking_level=config['cloud']['generation']['thinking_level'],
            max_tokens=config['max_new_tokens'], max_retries=1,
            use_interactions_api=False, cache=False,
        )
    except Exception:
        # SDK validation errors may include the constructor inputs.
        raise RuntimeError(f'無法初始化 Gemini，請確認已安裝 langchain-google-genai=={SDK_VERSION}。') from None


def provider_failure(error):
    """Translate SDK failures using status codes only, never their raw messages."""
    status = None
    headers = {}
    timeout = False
    for _ in range(8):
        if error is None:
            break
        response = getattr(error, 'response', None)
        for code in (getattr(error, 'code', None), getattr(error, 'status_code', None),
                     getattr(response, 'status_code', None)):
            if isinstance(code, int) and 400 <= code <= 599:
                status = int(code)
                headers = getattr(response, 'headers', None) or {}
                break
        name = type(error).__name__
        timeout |= isinstance(error, TimeoutError) or 'Timeout' in name
        if status is not None:
            break
        status = {'ModelAuthenticationError': 401, 'ModelPermissionDeniedError': 403,
                  'ModelNotFoundError': 404, 'ModelRateLimitError': 429}.get(name)
        # Prefer the underlying HTTP response, which may have Retry-After.
        cause = error.__cause__
        if cause is None:
            break
        error = cause
    if timeout or status in (408, 504):
        return CloudError('cloud_timeout_not_retried', 504,
                          {'http_status': status, 'provider_message': 'Gemini request timed out; outcome unknown.'})
    if status is None:
        return CloudError('cloud_connection_failed_not_retried')
    message = {
        400: 'Gemini rejected the request or API key.',
        401: 'Gemini authentication failed.',
        403: 'Gemini access denied for this key or model.',
        404: 'Gemini model is unavailable or inaccessible to this project.',
        429: 'Gemini quota or rate limit reached.',
        503: 'Gemini service unavailable.',
    }.get(status, 'Gemini rejected the request.')
    return CloudError(f'cloud_http_{status}', 503 if status in (429, 503) else 502,
                      {'http_status': status, 'provider_message': message, **rate_limit_info(headers)})


def answer_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(
            block if isinstance(block, str) else block['text']
            for block in content
            if isinstance(block, str) or (
                isinstance(block, dict) and block.get('type') == 'text'
                and isinstance(block.get('text'), str))
        )
    return ''


def token_count(value):
    return value if type(value) is int and value >= 0 else None


class GeminiLLM:
    prepare_prompt = CloudLLM.prepare_prompt

    def __init__(self, config):
        validate_cloud(config)
        key = os.environ.get(KEY_ENV, '').strip()
        if not key:
            raise ValueError('請先設定環境變數 GEMINI_API_KEY。')
        self.client = create_client(key, config)
        self.max_new_tokens = config['max_new_tokens']
        self.strict_max_input_tokens = config['max_input_tokens']
        self.timeout_ms = int(config['cloud']['timeout_seconds'] * 1000)
        self.last = None
        self.identity = dict(config['cloud'], max_new_tokens=self.max_new_tokens,
                             api_version=API_VERSION,
                             langchain_google_genai=SDK_VERSION,
                             google_genai=version('google-genai'),
                             prompt_transport='structured_system_user_messages',
                             local_token_budget_enforced=False, truncation=False,
                             sampling_policy='provider_defaults_temperature_ignored')

    def generate(self, messages, **overrides):
        from langsmith import tracing_context

        self.last = None
        if (overrides or not isinstance(messages, list) or len(messages) != 2
                or [message.get('role') for message in messages] != ['system', 'user']):
            raise ValueError('Gemini requires the shared full System/User prompt')
        start = time.perf_counter()
        try:
            with tracing_context(enabled=False):
                response = self.client.invoke(
                    messages, http_options={'timeout': self.timeout_ms, 'retry_options': {'attempts': 1}})
        except Exception as error:
            raise provider_failure(error) from None
        answer = answer_text(response.content)
        if not answer.strip():
            raise CloudError('cloud_empty_answer', diagnostic={
                'provider_message': 'Gemini returned no visible answer text.'})
        usage = response.usage_metadata or {}
        output_details = usage.get('output_token_details') or {}
        finish = response.response_metadata.get('finish_reason')
        finish = getattr(finish, 'name', finish)
        finish = finish if finish in ('STOP', 'MAX_TOKENS', 'SAFETY', 'RECITATION', 'OTHER') else None
        self.last = {'provider': 'gemini', 'model': MODEL, 'request_seconds': time.perf_counter() - start,
                     'attempts': 1, 'output_token_count': token_count(usage.get('output_tokens')),
                     'reasoning_tokens': token_count(output_details.get('reasoning')),
                     'finish_reason': finish, 'truncated': finish == 'MAX_TOKENS'}
        return answer
