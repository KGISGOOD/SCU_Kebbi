"""Safe readiness and explicit synthesis checks; never return keys or audio."""
import base64
import importlib
import io
import math
import os
import sys
import wave
from importlib import metadata


def status(service):
    original = service.status()
    resolved = service.speech_settings()
    path = service.BASE_DIR / '.env.speech'
    fields = set()
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.strip().partition('=')
            if sep and value.strip().strip('\'"'):
                fields.add(name.strip())
    def source(name):
        if os.environ.get(name):
            return 'environment'
        if name in fields:
            return 'file'
        return 'default' if name == 'SPEECH_VOICE' else 'missing'
    try:
        importlib.import_module('azure.cognitiveservices.speech')
        sdk_available = True
    except (ImportError, OSError):
        sdk_available = False
    try:
        sdk_version = metadata.version('azure-cognitiveservices-speech')
    except metadata.PackageNotFoundError:
        sdk_version = None
    return {**original, 'synthesis_verified': False,
            'diagnostics': {'sdk_available': sdk_available, 'sdk_version': sdk_version,
                            'key_present': bool(resolved.get('SPEECH_KEY')),
                            'region_present': bool(resolved.get('SPEECH_REGION')),
                            'env_file_present': path.is_file(),
                            'key_source': source('SPEECH_KEY'), 'region_source': source('SPEECH_REGION'),
                            'voice_source': source('SPEECH_VOICE')}}


def verify_synthesis(result, voice, sentence_count):
    """Check real Azure payload and native cues, not just HTTP 200 or readiness."""
    if (result.get('provider') != 'azure' or result.get('voice') != voice
            or result.get('mimeType') != 'audio/wav'):
        raise ValueError('未收到指定 Azure Voice 的 WAV 回應。')
    try:
        audio = base64.b64decode(result['audioBase64'], validate=True)
        with wave.open(io.BytesIO(audio), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 24000):
                raise ValueError
            frames = wav.getnframes()
            if frames <= 0 or len(wav.readframes(frames)) != frames * 2:
                raise ValueError
            duration = frames / 24000
    except (KeyError, TypeError, ValueError, wave.Error, EOFError):
        raise ValueError('Azure 音訊不是完整的24kHz／16-bit／單聲道WAV。') from None
    subtitles, visemes = result.get('subtitles'), result.get('visemes')
    if (not isinstance(subtitles, list) or any(not isinstance(cue, dict) for cue in subtitles)
            or [cue.get('index') for cue in subtitles] != list(range(sentence_count))
            or not isinstance(visemes, list) or not visemes or any(not isinstance(cue, dict) for cue in visemes)):
        raise ValueError('未收到完整 Azure 字幕或嘴型資料，不能確認原版同步效果。')
    for cues in (subtitles, visemes):
        previous = -1
        for cue in cues:
            value = cue.get('time')
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or not previous <= value <= duration + .25):
                raise ValueError('Azure 時間資料不完整，不能確認同步效果。')
            previous = value
    return {'provider': 'azure', 'voice': voice, 'synthesis_verified': True,
            'sample_rate': 24000, 'channels': 1, 'sample_width_bytes': 2,
            'audio_bytes': len(audio), 'audio_duration_seconds': round(duration, 4),
            'subtitle_count': len(subtitles), 'viseme_count': len(visemes)}


def runtime_python():
    return sys.executable
