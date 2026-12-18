"""Website integration only: mock HTTP/Azure; never contact a model or Azure."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.conf import settings
from django.core.cache import cache
from django.core.management import call_command
from django.test import Client, SimpleTestCase, override_settings

from . import upstream


class SpeechFailure(Exception):
    status = 429


class WebsiteTests(SimpleTestCase):
    def setUp(self):
        cache.clear()
        self.client = Client(enforce_csrf_checks=True)
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.csrf = self.client.cookies['csrftoken'].value
        self.identifier = str(uuid.uuid4())

    def post_chat(self, question='完整中文問題？', **kwargs):
        options = {'HTTP_X_CSRFTOKEN': self.csrf, 'HTTP_X_REQUEST_ID': self.identifier}
        options.update(kwargs)
        return self.client.post('/api/chat', json.dumps({'message': question}),
                                content_type='application/json', **options)

    def test_original_react_template_and_bridge_order(self):
        body = self.client.get('/').content.decode()
        self.assertIn('id="root"', body)
        self.assertIn('/app.css', body)
        self.assertLess(body.index('/website/django_bridge.js'), body.index('/app.js'))

    def test_public_assets_and_glb_are_served_without_exposing_secrets(self):
        for path in ('/app.js', '/app.css', '/favicon.svg', '/models/character-controls.json',
                     '/models/professor.glb', '/models/professor-su-hands-20261203.glb'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                if path.endswith('.glb'):
                    self.assertEqual(response['Content-Type'], 'model/gltf-binary')
                response.close()
        self.assertEqual(self.client.get('/.env.speech').status_code, 404)
        self.assertEqual(self.client.get('/server.py').status_code, 404)
        response = self.client.get('/models/professor.glb', HTTP_RANGE='bytes=0-19')
        self.assertEqual(response.status_code, 206)
        self.assertEqual(b''.join(response.streaming_content)[:4], b'glTF')
        response.close()

    @patch('website.upstream.ask')
    def test_answer_and_original_stats_are_returned_verbatim(self, ask):
        ask.return_value = {'answer': ' 原始繁體中文，\n完整回答。 ', 'stats': {'source': 'rag', 'latency': 1.2345}}
        response = self.post_chat()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), ask.return_value)
        ask.assert_called_once_with('完整中文問題？')

    @patch('website.upstream.ask')
    def test_duplicate_request_id_replays_once_without_extra_generation(self, ask):
        ask.return_value = {'answer': '完整答案', 'stats': {}}
        self.assertEqual(self.post_chat().status_code, 200)
        self.assertEqual(self.post_chat().json(), ask.return_value)
        ask.assert_called_once()
        self.assertEqual(self.post_chat('不同問題').status_code, 409)
        ask.assert_called_once()

    def test_concurrent_duplicate_is_busy_without_second_upstream_call(self):
        started, release = threading.Event(), threading.Event()
        def answer(question):
            started.set()
            if not release.wait(5):
                raise AssertionError('test did not release the mock')
            return {'answer': '完成', 'stats': {}}
        other = Client(enforce_csrf_checks=True)
        other.cookies = self.client.cookies.copy()
        with patch('website.upstream.ask', side_effect=answer) as ask, ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.post_chat)
            try:
                self.assertTrue(started.wait(3))
                duplicate = other.post('/api/chat', json.dumps({'message': '完整中文問題？'}),
                                       content_type='application/json', HTTP_X_CSRFTOKEN=self.csrf,
                                       HTTP_X_REQUEST_ID=self.identifier)
                self.assertEqual(duplicate.status_code, 503)
                ask.assert_called_once()
            finally:
                release.set()
            self.assertEqual(future.result().status_code, 200)

    def test_csrf_is_required_and_cross_origin_submission_is_rejected(self):
        payload = json.dumps({'message': '問題'})
        self.assertEqual(self.client.post('/api/chat', payload, content_type='application/json').status_code, 403)
        with patch('website.upstream.ask') as ask:
            response = self.post_chat(HTTP_ORIGIN='https://untrusted.example')
            self.assertEqual(response.status_code, 403)
            ask.assert_not_called()

    @patch('website.upstream.ask')
    def test_invalid_and_missing_request_ids_do_not_send_questions(self, ask):
        self.assertEqual(self.post_chat(HTTP_X_REQUEST_ID='bad').status_code, 400)
        self.assertEqual(self.post_chat(HTTP_X_REQUEST_ID='').status_code, 400)
        self.assertEqual(self.post_chat('').status_code, 400)
        self.assertEqual(self.post_chat('x' * 4001).status_code, 400)
        ask.assert_not_called()

    @patch('website.upstream.ask')
    def test_busy_connection_failure_and_uncertain_timeout_remain_errors(self, ask):
        for status, uncertain in ((503, False), (502, True), (504, True)):
            cache.clear()
            ask.reset_mock()
            ask.side_effect = upstream.UpstreamError(status, '安全錯誤，不可當答案', uncertain)
            response = self.post_chat()
            self.assertEqual(response.status_code, status)
            self.assertNotIn('answer', response.json())
            self.assertEqual(response.json()['uncertain'], uncertain)
            self.assertEqual(self.post_chat().status_code, status)
            ask.assert_called_once()  # No automatic replay after an uncertain result.

    @patch('website.upstream.request')
    def test_health_only_queries_health_without_a_question(self, request):
        request.return_value = {'status': 'ready', 'models_ready': True, 'busy': False,
                                'accepting_requests': True, 'private': 'DO_NOT_EXPOSE'}
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('DO_NOT_EXPOSE', response.content.decode())
        request.assert_called_once_with('GET', '/health')
        request.side_effect = upstream.UpstreamError(503, 'unavailable')
        self.assertEqual(self.client.get('/api/health').status_code, 503)

    def test_existing_azure_payload_and_cues_are_preserved_without_real_synthesis(self):
        audio = {'audioBase64': 'TEST_ONLY', 'mimeType': 'audio/wav',
                 'subtitles': [{'index': 0, 'time': 0.1}], 'visemes': [{'id': 2, 'time': 0.2}]}
        service = SimpleNamespace(status=Mock(return_value={'configured': True, 'voice': 'fixture', 'message': 'ok'}),
                                  speak=Mock(return_value=audio), SpeechError=SpeechFailure,
                                  speech_pool=SimpleNamespace(warm=Mock(return_value={'warmed': 2})),
                                  speech_settings=Mock(return_value={}), BASE_DIR=settings.BASE_DIR / 'website')
        with patch('website.views.get_speech', return_value=service):
            response = self.client.post('/api/speech', json.dumps({'sentences': ['中文字幕']}),
                                        content_type='application/json', HTTP_X_CSRFTOKEN=self.csrf)
            self.assertEqual(response.json(), audio)
            service.speak.assert_called_once_with(['中文字幕'])
            self.assertEqual(self.client.get('/api/speech').status_code, 200)
            self.assertEqual(self.client.post('/api/speech/warm', HTTP_X_CSRFTOKEN=self.csrf).json(), {'warmed': 2})
            service.status.return_value = {'configured': False, 'message': '未設定'}
            self.assertEqual(self.client.post('/api/speech/warm', HTTP_X_CSRFTOKEN=self.csrf).json(), {'warmed': 0})

    def test_collected_assets_are_served_with_debug_false(self):
        with tempfile.TemporaryDirectory(prefix='scu_django_static_') as folder, override_settings(
                STATIC_ROOT=folder, DEBUG=False, WHITENOISE_USE_FINDERS=False, WHITENOISE_AUTOREFRESH=False):
            call_command('collectstatic', interactive=False, verbosity=0)
            client = Client()
            for path in ('/', '/app.js', '/app.css', '/favicon.svg', '/website/django_bridge.js',
                         '/professor-fallback.png', '/professor-su-hands-20261203-fallback.png',
                         '/models/professor.glb', '/models/professor-su-hands-20261203.glb',
                         '/models/character-controls.json', '/models/PROFESSOR_NOTICE.md',
                         '/models/PROFESSOR_SU_NOTICE.md'):
                response = client.get(path)
                self.assertEqual(response.status_code, 200)
                response.close()
            with patch('website.upstream.request', return_value={'status': 'ready', 'models_ready': True}):
                self.assertEqual(client.get('/api/health').status_code, 200)


@override_settings(FASTAPI_BASE_URL='http://mock.invalid:8001', FASTAPI_TIMEOUT_SECONDS=55)
class TransportTests(SimpleTestCase):
    def connection(self, data=None, status=200):
        response = Mock(status=status)
        response.read.return_value = json.dumps(data).encode('utf-8') if data is not None else b'not JSON'
        connection = Mock()
        connection.getresponse.return_value = response
        return connection

    @patch('website.upstream.http.client.HTTPConnection')
    def test_exact_request_contract_and_no_answer_rewriting(self, factory):
        data = {'success': True, 'answer': ' 中文原文。 ', 'answer_source': 'faq', 'latency_seconds': 0.1234,
                'faq_accepted': True, 'stage_timings': {'faq_seconds': .01, 'not_measured': None}}
        factory.return_value = self.connection(data)
        result = upstream.ask('原始問題？')
        factory.assert_called_once_with('mock.invalid', 8001, timeout=55)
        args = factory.return_value.request.call_args.args
        self.assertEqual(args[:2], ('POST', '/chat'))
        self.assertEqual(json.loads(args[2]), {'question': '原始問題？'})
        self.assertEqual(result['answer'], data['answer'])
        self.assertNotIn('not_measured', result['stats']['stages'])
        factory.return_value.request.assert_called_once()
        factory.return_value.close.assert_called_once()

    @patch('website.upstream.http.client.HTTPConnection')
    def test_http_status_mapping_and_no_retries(self, factory):
        for status, expected in ((503, 503), (504, 504), (401, 502), (400, 400), (500, 502)):
            connection = self.connection(status=status)
            factory.return_value = connection
            with self.assertRaises(upstream.UpstreamError) as caught:
                upstream.ask('問題')
            self.assertEqual(caught.exception.status, expected)
            connection.request.assert_called_once()
            connection.close.assert_called_once()

    @patch('website.upstream.http.client.HTTPConnection')
    def test_failed_empty_and_invalid_json_are_never_answers(self, factory):
        for data in ({'success': False, 'answer': 'error'}, {'success': True, 'answer': ' '}, None):
            factory.return_value = self.connection(data)
            with self.assertRaises(upstream.UpstreamError):upstream.ask('問題')

    @patch('website.upstream.http.client.HTTPConnection')
    def test_connection_and_timeout_failures_close_socket_without_retry(self, factory):
        for error, expected, uncertain in ((ConnectionRefusedError(), 503, False),
                                           (socket.timeout(), 504, True), (ConnectionResetError(), 502, True)):
            connection = Mock()
            connection.request.side_effect = error
            factory.return_value = connection
            with self.assertRaises(upstream.UpstreamError) as caught:upstream.ask('問題')
            self.assertEqual((caught.exception.status, caught.exception.uncertain), (expected, uncertain))
            connection.request.assert_called_once()
            connection.close.assert_called_once()

    @override_settings(FASTAPI_BASE_URL='https://mock.invalid/qa')
    @patch('website.upstream.http.client.HTTPSConnection')
    def test_https_remote_api_and_path_prefix_are_configurable(self, factory):
        factory.return_value = self.connection({'status': 'ready'})
        upstream.request('GET', '/health')
        self.assertEqual(factory.return_value.request.call_args.args[:2], ('GET', '/qa/health'))


class ConfigurationTests(SimpleTestCase):
    @override_settings(DEBUG=True, STATIC_URL='/')
    def test_debug_home_can_load_avatar_assets(self):
        from django.contrib.staticfiles.storage import StaticFilesStorage

        self.assertEqual(StaticFilesStorage().url('app.js'), '/app.js')
        response = Client().get('/')
        self.assertContains(response, 'src="/app.js"')
        self.assertContains(response, 'src="/website/django_bridge.js"')

    def test_runserver_defaults_to_website_port_2330(self):
        from django.core.management import get_commands, load_command_class
        command = load_command_class(get_commands()['runserver'], 'runserver')
        self.assertEqual(command.default_port, '2330')

    def test_windows_launcher_uses_waitress_http_all_interfaces_and_port_2330(self):
        script = (settings.BASE_DIR / '啟動Django.cmd').read_text(encoding='utf-8')
        for expected in ('DJANGO_DEBUG=0', 'DJANGO_HTTPS=0', 'DJANGO_TRUST_PROXY=0',
                         'DJANGO_BIND_HOST=0.0.0.0', '--listen=%DJANGO_BIND_HOST%:2330',
                         'manage.py collectstatic --noinput', 'waitress-serve.exe'):
            self.assertIn(expected, script)
        self.assertNotIn('/3Dmodel', script)
        self.assertNotIn('starklab.tw', script)
        self.assertNotIn('baseline_api.server', script)

    def test_production_requires_secret_and_does_not_start_models(self):
        env = dict(os.environ, DJANGO_SETTINGS_MODULE='scu_site.settings', DJANGO_DEBUG='0',
                   DJANGO_ALLOWED_HOSTS='example.test', FASTAPI_BASE_URL='http://mock.invalid:8001',
                   PYTHONDONTWRITEBYTECODE='1')
        env.pop('DJANGO_SECRET_KEY', None)
        failed = subprocess.run([sys.executable, '-B', 'manage.py', 'check'], cwd=settings.BASE_DIR,
                                env=env, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('Set DJANGO_SECRET_KEY', failed.stderr)
        env['DJANGO_SECRET_KEY'] = 'test-only-not-a-real-production-secret-' * 2
        passed = subprocess.run([sys.executable, '-B', 'manage.py', 'check'], cwd=settings.BASE_DIR,
                                env=env, capture_output=True, text=True)
        self.assertEqual(passed.returncode, 0, passed.stderr)


@override_settings(DEBUG=False, ALLOWED_HOSTS=['192.0.2.10', 'testserver', '127.0.0.1'],
                   CSRF_COOKIE_SECURE=False, SECURE_PROXY_SSL_HEADER=None, FORCE_SCRIPT_NAME=None)
class HttpIpTests(SimpleTestCase):
    def setUp(self):
        cache.clear()
        self.client = Client(enforce_csrf_checks=True)
        self.headers = {'HTTP_HOST': '192.0.2.10:2330'}  # Reserved test IP, never a network destination.
        response = self.client.get('/', **self.headers)
        self.assertEqual(response.status_code, 200)
        self.token = self.client.cookies['csrftoken'].value
        self.assertFalse(response.cookies['csrftoken']['secure'])
        self.assertEqual(response.cookies['csrftoken']['path'], '/')

    def post(self, path, payload):
        return self.client.post(path, json.dumps(payload), content_type='application/json',
                                HTTP_X_CSRFTOKEN=self.token, HTTP_X_REQUEST_ID=str(uuid.uuid4()),
                                HTTP_ORIGIN='http://192.0.2.10:2330', **self.headers)

    @patch('website.upstream.ask')
    def test_http_ip_question_succeeds_with_same_origin_csrf_and_root_assets(self, ask):
        ask.return_value = {'answer': '原始回答，不改寫。', 'stats': {'source': 'rag'}}
        response = self.post('/api/chat', {'message': '中文問題'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), ask.return_value)
        ask.assert_called_once_with('中文問題')
        page = self.client.get('/', **self.headers).content.decode()
        self.assertIn('src="/app.js"', page)
        self.assertNotIn('/3Dmodel', page)
        self.assertEqual(self.client.get('/', HTTP_HOST='invalid.example').status_code, 400)

    def test_http_ip_speech_and_warm_preserve_original_cues(self):
        payload = {'audioBase64': 'TEST_ONLY', 'mimeType': 'audio/wav',
                   'subtitles': [{'index': 0, 'time': .1}], 'visemes': [{'id': 2, 'time': .2}]}
        service = SimpleNamespace(status=Mock(return_value={'configured': True}),
                                  speak=Mock(return_value=payload), SpeechError=SpeechFailure,
                                  speech_settings=Mock(return_value={}),
                                  speech_pool=SimpleNamespace(warm=Mock(return_value={'warmed': 2})))
        with patch('website.views.get_speech', return_value=service):
            self.assertEqual(self.post('/api/speech', {'sentences': ['中文字幕']}).json(), payload)
            self.assertEqual(self.post('/api/speech/warm', {}).json(), {'warmed': 2})
            service.speak.assert_called_once_with(['中文字幕'])

    @patch('website.upstream.ask')
    def test_http_ip_upstream_busy_timeout_and_cross_origin_remain_errors(self, ask):
        for status in (503, 504):
            ask.side_effect = upstream.UpstreamError(status, '服務暫時不可用', uncertain=status == 504)
            response = self.post('/api/chat', {'message': '中文問題'})
            self.assertEqual(response.status_code, status)
            self.assertNotIn('answer', response.json())
        ask.reset_mock()
        response = self.client.post('/api/chat', json.dumps({'message': '問題'}),
                                    content_type='application/json', HTTP_X_CSRFTOKEN=self.token,
                                    HTTP_X_REQUEST_ID=str(uuid.uuid4()), HTTP_ORIGIN='http://untrusted.example',
                                    **self.headers)
        self.assertEqual(response.status_code, 403)
        ask.assert_not_called()


class WaitressSmokeTests(SimpleTestCase):
    def test_local_http_roundtrip_uses_fake_fastapi_and_closes_both_servers(self):
        from http.cookiejar import CookieJar
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import urllib.request
        from django.core.wsgi import get_wsgi_application
        from waitress import create_server

        questions = []
        class FakeV6(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def respond(self, value):
                body = json.dumps(value, ensure_ascii=False).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def do_GET(self):
                assert self.path == '/health'
                self.respond({'status': 'ready', 'models_ready': True})
            def do_POST(self):
                assert self.path == '/chat'
                question = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                questions.append(question)
                self.respond({'success': True, 'answer': '完整繁體中文，保留原始答案。', 'answer_source': 'rag'})

        fake = ThreadingHTTPServer(('127.0.0.1', 0), FakeV6)
        fake_thread = threading.Thread(target=fake.serve_forever, daemon=True)
        fake_thread.start()
        server = None
        thread = None
        try:
            with tempfile.TemporaryDirectory(prefix='scu_waitress_static_') as folder, override_settings(
                    DEBUG=False, ALLOWED_HOSTS=['127.0.0.1'], CSRF_COOKIE_SECURE=False,
                    SECURE_PROXY_SSL_HEADER=None, STATIC_ROOT=folder, WHITENOISE_USE_FINDERS=False,
                    WHITENOISE_AUTOREFRESH=False,
                    FASTAPI_BASE_URL='http://127.0.0.1:' + str(fake.server_port)):
                call_command('collectstatic', interactive=False, verbosity=0)
                server = create_server(get_wsgi_application(), host='127.0.0.1', port=0,
                                       threads=2, asyncore_loop_timeout=.1, map={})
                thread = threading.Thread(target=server.run, daemon=True)
                thread.start()
                base = 'http://127.0.0.1:' + str(server.effective_port)
                cookies = CookieJar()
                opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookies))
                with opener.open(base + '/', timeout=5) as response:
                    self.assertIn('id="root"', response.read().decode())
                token = next(cookie.value for cookie in cookies if cookie.name == 'csrftoken')
                with opener.open(base + '/api/health', timeout=5) as response:
                    self.assertEqual(json.load(response)['status'], 'ready')
                request = urllib.request.Request(base + '/api/chat', method='POST',
                    data=json.dumps({'message': '中文測試問題'}).encode('utf-8'),
                    headers={'Content-Type': 'application/json', 'Origin': base,
                             'X-CSRFToken': token, 'X-Request-ID': str(uuid.uuid4())})
                with opener.open(request, timeout=5) as response:
                    self.assertEqual(json.load(response)['answer'], '完整繁體中文，保留原始答案。')
                with opener.open(base + '/models/professor.glb', timeout=5) as response:
                    self.assertEqual(response.read(4), b'glTF')
                self.assertEqual(questions, [{'question': '中文測試問題'}])
        finally:
            if server is not None:
                server.task_dispatcher.shutdown()
                server.close()
            if thread is not None:
                thread.join(3)
                self.assertFalse(thread.is_alive())
            fake.shutdown()
            fake.server_close()
            fake_thread.join(3)
