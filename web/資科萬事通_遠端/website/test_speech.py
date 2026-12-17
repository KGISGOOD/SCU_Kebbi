"""No credentials or live Azure: exercise the original parser and mocked SDK."""
import base64
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import wave
from unittest.mock import Mock, patch

from django.conf import settings
from django.core.management import call_command, CommandError
from django.test import Client, SimpleTestCase

from . import speech_diagnostics
from .views import get_speech


def audio_fixture():
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b'\0' * 4800)
    return {'provider': 'azure', 'voice': 'zh-TW-YunJheNeural', 'mimeType': 'audio/wav',
            'audioBase64': base64.b64encode(stream.getvalue()).decode(),
            'subtitles': [{'index': 0, 'time': 0}], 'visemes': [{'id': 2, 'time': .05}]}


class SpeechTests(SimpleTestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='scu_speech_fixture_')
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.original = get_speech()
        self.keys = {'SPEECH_KEY': '', 'SPEECH_REGION': '', 'SPEECH_VOICE': ''}
        for manager in (patch.dict(os.environ, self.keys), patch.object(self.original, 'BASE_DIR', self.root)):
            manager.start()
            self.addCleanup(manager.stop)

    def write_config(self, voice=True):
        content = 'SPEECH_KEY=TEST_SECRET_NOT_A_REAL_KEY\nSPEECH_REGION=eastasia\n'
        if voice:
            content += 'SPEECH_VOICE=zh-TW-YunJheNeural\n'
        (self.root / '.env.speech').write_text(content, encoding='utf-8')

    def service(self, configured=True):
        return SimpleNamespace(BASE_DIR=self.root, status=lambda: {'provider': 'azure', 'configured': configured,
                               'voice': 'zh-TW-YunJheNeural' if configured else '', 'message': '設定狀態'},
                               speech_settings=self.original.speech_settings, speak=Mock(return_value=audio_fixture()),
                               SpeechError=self.original.SpeechError)

    def test_original_settings_parser_uses_file_and_environment_precedence(self):
        self.write_config()
        selected = self.original.speech_settings()
        self.assertEqual(selected['SPEECH_VOICE'], 'zh-TW-YunJheNeural')
        with patch.dict(os.environ, {'SPEECH_VOICE': 'zh-TW-HsiaoChenNeural'}):
            self.assertEqual(self.original.speech_settings()['SPEECH_VOICE'], 'zh-TW-HsiaoChenNeural')

    def test_original_default_voice_ssml_and_audio_format_unchanged(self):
        self.write_config(voice=False)
        self.assertEqual(self.original.speech_settings()['SPEECH_VOICE'], 'zh-TW-YunJheNeural')
        ssml = self.original.build_ssml(['中文字幕'], 'zh-TW-YunJheNeural')
        self.assertIn('rate="-3%"', ssml)
        self.assertIn('bookmark mark="subtitle-0"', ssml)
        self.assertIn('zh-TW-YunJheNeural', ssml)
        result = speech_diagnostics.verify_synthesis(audio_fixture(), 'zh-TW-YunJheNeural', 1)
        self.assertTrue(result['synthesis_verified'])
        self.assertEqual((result['sample_rate'], result['channels'], result['sample_width_bytes']), (24000, 1, 2))

    def test_safe_readiness_distinguishes_sdk_configuration_and_synthesis(self):
        self.write_config()
        service = self.service()
        with patch.object(speech_diagnostics.importlib, 'import_module', return_value=object()), \
                patch.object(speech_diagnostics.metadata, 'version', return_value='1.52.0'):
            result = speech_diagnostics.status(service)
        self.assertTrue(result['configured'])
        self.assertFalse(result['synthesis_verified'])
        self.assertTrue(result['diagnostics']['sdk_available'])
        self.assertEqual(result['diagnostics']['key_source'], 'file')
        self.assertNotIn('TEST_SECRET_NOT_A_REAL_KEY', json.dumps(result))
        service.speak.assert_not_called()
        with patch.object(speech_diagnostics.importlib, 'import_module', side_effect=ImportError), \
                patch.object(speech_diagnostics.metadata, 'version', side_effect=speech_diagnostics.metadata.PackageNotFoundError):
            result = speech_diagnostics.status(self.service(configured=False))
        self.assertFalse(result['configured'])
        self.assertFalse(result['diagnostics']['sdk_available'])

    def test_check_command_default_is_offline_and_synthesize_is_explicit(self):
        self.write_config()
        service = self.service()
        state = {'configured': True, 'voice': 'zh-TW-YunJheNeural', 'synthesis_verified': False}
        target = 'website.management.commands.speech_check'
        with patch(target + '.get_speech', return_value=service), \
                patch.object(speech_diagnostics, 'status', return_value=state.copy()):
            output = io.StringIO()
            call_command('speech_check', stdout=output)
            self.assertFalse(json.loads(output.getvalue())['synthesis_verified'])
            service.speak.assert_not_called()
            output = io.StringIO()
            call_command('speech_check', synthesize=True, stdout=output)
            result = json.loads(output.getvalue())
            self.assertTrue(result['synthesis_verified'])
            self.assertEqual(result['viseme_count'], 1)
            self.assertNotIn('audioBase64', result)
            service.speak.assert_called_once()
        with patch(target + '.get_speech', return_value=service), \
                patch.object(speech_diagnostics, 'status', return_value={'configured': False}), \
                self.assertRaises(CommandError):
            call_command('speech_check', require_azure=True, stdout=io.StringIO(), stderr=io.StringIO())

    def test_http_diagnostic_route_never_exposes_credentials_or_synthesizes(self):
        self.write_config()
        service = self.service()
        with patch('website.views.get_speech', return_value=service), \
                patch.object(speech_diagnostics.importlib, 'import_module', return_value=object()):
            response = Client().get('/api/speech')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['provider'], 'azure')
        self.assertFalse(response.json()['synthesis_verified'])
        self.assertNotIn('TEST_SECRET_NOT_A_REAL_KEY', response.content.decode())
        service.speak.assert_not_called()

    def test_http_audio_preserves_same_original_payload(self):
        self.write_config()
        service = self.service()
        with patch('website.views.get_speech', return_value=service):
            response = Client().post('/api/speech', json.dumps({'sentences': ['相同測試回答']}),
                                     content_type='application/json')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), audio_fixture())
        service.speak.assert_called_once_with(['相同測試回答'])

    def test_missing_cues_empty_audio_or_wrong_provider_cannot_verify_success(self):
        for change in ({'visemes': []}, {'subtitles': []}, {'audioBase64': ''}, {'provider': 'browser'},
                       {'voice': 'different'}, {'visemes': [{'id': 2, 'time': -1}]}):
            data = deepcopy(audio_fixture())
            data.update(change)
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                speech_diagnostics.verify_synthesis(data, 'zh-TW-YunJheNeural', 1)

    def test_raw_sdk_errors_are_not_printed_by_manual_verification(self):
        service = self.service()
        service.speak.side_effect = ValueError('RAW_SDK_TEST_SECRET_NOT_FOR_OUTPUT')
        target = 'website.management.commands.speech_check'
        with patch(target + '.get_speech', return_value=service), \
                patch.object(speech_diagnostics, 'status', return_value={'configured': True, 'voice': 'fixture'}):
            with self.assertRaises(CommandError) as caught:
                call_command('speech_check', synthesize=True, stdout=io.StringIO())
        self.assertNotIn('RAW_SDK_TEST_SECRET_NOT_FOR_OUTPUT', str(caught.exception))
