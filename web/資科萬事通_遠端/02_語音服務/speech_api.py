"""Optional Azure synthesis. Settings stay outside the directory served by HTTP."""
from __future__ import annotations

import base64
import importlib.util
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from speech_pool import speech_pool, SpeechPoolBusy

_slots = threading.BoundedSemaphore(2)
logger = logging.getLogger("speech")
BASE_DIR = Path(__file__).resolve().parent


class SpeechError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def speech_settings():
    local = {}
    config = BASE_DIR / ".env.speech"
    if config.is_file():
        for line in config.read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip() in ("SPEECH_KEY", "SPEECH_REGION", "SPEECH_VOICE"):
                local[k.strip()] = v.strip().strip("'\"")
    return {k: (os.environ.get(k) or local.get(k) or default).strip()
            for k, default in (("SPEECH_KEY", ""), ("SPEECH_REGION", ""),
                               ("SPEECH_VOICE", "zh-TW-YunJheNeural"))}


def status():
    settings = speech_settings()
    voice = settings["SPEECH_VOICE"]
    reason = ""
    if not settings["SPEECH_KEY"] or not settings["SPEECH_REGION"]:
        reason = "尚未設定 Azure 語音。"
    elif not re.fullmatch(r"[a-z][a-z0-9-]{1,50}", settings["SPEECH_REGION"]):
        reason = "請確認 Azure 語音區域。"
    elif not re.fullmatch(r"[a-zA-Z0-9:-]{4,100}", voice):
        reason = "請確認語音名稱。"
    else:
        try:
            import azure.cognitiveservices.speech
        except (ImportError, OSError):
            reason = "請先執行安裝環境，再重新啟動網站。"
    return {"configured": not reason, "voice": voice if not reason else "",
            "provider": "azure", "message": reason or "已設定 Azure，請實際試聽。"}


def speak(sentences):
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= 100 or any(
        not isinstance(s, str) or not s.strip() or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", s)
        for s in sentences
    ) or sum(map(len, sentences)) > 4000:
        raise SpeechError(400, "請提供有效的朗讀內容。")
    settings = speech_settings()
    if not _slots.acquire(blocking=False):
        raise SpeechError(429, "語音服務忙碌中，請稍後再試。")
    # synthesize releases the slot in its finally block.
    return synthesize([s.strip() for s in sentences], settings)


def build_ssml(sentences: list[str], voice: str) -> str:
    # Bookmarks change subtitles without restarting synthesis for each short caption.
    content = "".join(f'<bookmark mark="subtitle-{index}"/>{escape(sentence)}'
                      for index, sentence in enumerate(sentences))
    return ('<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            'xml:lang="zh-TW">'
            f'<voice name={quoteattr(voice)}><prosody rate="-3%">'
            f'{content}</prosody></voice></speak>')


def synthesize(sentences: list[str], settings: dict[str, str]) -> dict:
    """A lease owns all callbacks until native work ends, including after HTTP timeout."""
    started = time.perf_counter()
    lease = None
    healthy = False
    try:
        import azure.cognitiveservices.speech as speechsdk
        acquire_started = time.perf_counter()
        try:
            lease = speech_pool.acquire(settings)
        except SpeechPoolBusy:
            raise SpeechError(429, "語音服務忙碌中，請稍後再試。") from None
        acquire_ms = (time.perf_counter()-acquire_started)*1000
        synthesizer = lease.entry.synthesizer
        subtitles: list[dict] = []
        visemes: list[dict] = []
        first_audio: list[float] = []
        speaking_started = time.perf_counter()

        def on_bookmark(event):
            if re.fullmatch(r"subtitle-\d+", event.text):
                subtitles.append({"index": int(event.text.split("-")[1]), "time": event.audio_offset / 10_000_000})

        def on_viseme(event):
            visemes.append({"id": event.viseme_id, "time": event.audio_offset / 10_000_000})

        def on_audio(event):
            if not first_audio and event.result.audio_data:
                first_audio.append((time.perf_counter()-speaking_started)*1000)

        synthesizer.bookmark_reached.connect(on_bookmark)
        synthesizer.viseme_received.connect(on_viseme)
        synthesizer.synthesizing.connect(on_audio)
        timeout_fired = threading.Event()
        timer_guard = threading.Lock()
        completed = False

        def abort_native():
            with timer_guard:
                if not completed:
                    timeout_fired.set()
                    synthesizer.stop_speaking_async()

        timer = threading.Timer(40, abort_native)
        timer.daemon = True
        timer.start()
        try:
            result = synthesizer.speak_ssml_async(build_ssml(sentences, settings["SPEECH_VOICE"])).get()
        finally:
            with timer_guard:
                completed = True
            timer.cancel()
            synthesizer.bookmark_reached.disconnect_all()
            synthesizer.viseme_received.disconnect_all()
            synthesizer.synthesizing.disconnect_all()
        synthesis_ms = (time.perf_counter()-speaking_started)*1000
        if timeout_fired.is_set() or result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted or not result.audio_data:
            # Only SDK enums and a whitelisted status code; never log raw service
            # details, subscription keys, request IDs, SSML or user text.
            cancellation = result.cancellation_details if result.reason == speechsdk.ResultReason.Canceled else None
            detail = cancellation.error_details if cancellation else ""
            status_match = re.search(r"\b(400|401|403|408|429|500|502|503|504)\b", detail or "")
            logger.warning(
                "Azure synthesis incomplete; elapsed_ms=%.1f timeout=%s result=%s cancellation=%s error=%s http=%s audio_bytes=%d",
                synthesis_ms, timeout_fired.is_set(), result.reason,
                cancellation.reason if cancellation else "none",
                cancellation.error_code if cancellation else "none",
                status_match.group(1) if status_match else "unknown", len(result.audio_data))
            raise SpeechError(502, "Azure 語音合成失敗，請確認金鑰、資源區域、額度與網路。")
        subtitles.sort(key=lambda cue: cue["index"])
        if [cue["index"] for cue in subtitles] != list(range(len(sentences))):
            raise SpeechError(502, "Azure 未回傳完整字幕時間，請重新試聽。")
        encoding_started = time.perf_counter()
        encoded = base64.b64encode(result.audio_data).decode("ascii")
        diagnostics = {
            "backendMs": round((time.perf_counter()-started)*1000, 1),
            "acquireMs": round(acquire_ms, 1), "synthesisMs": round(synthesis_ms, 1),
            "encodingMs": round((time.perf_counter()-encoding_started)*1000, 1),
            "audioBytes": len(result.audio_data),
            "connectionReused": lease.reused, "connectionReady": lease.connection_ready,
            "preconnected": lease.preconnected,
        }
        if first_audio:
            diagnostics["firstAudioMs"] = round(first_audio[0], 1)
        for name, property_name in {
            "sdkFirstByteMs": "SpeechServiceResponse_SynthesisFirstByteLatencyMs",
            "sdkFinishMs": "SpeechServiceResponse_SynthesisFinishLatencyMs",
            "networkMs": "SpeechServiceResponse_SynthesisNetworkLatencyMs",
            "serviceFirstByteMs": "SpeechServiceResponse_SynthesisServiceLatencyMs",
        }.items():
            prop = getattr(speechsdk.PropertyId, property_name, None)
            value = result.properties.get_property(prop) if prop is not None else None
            if value and value.isdigit():
                diagnostics[name] = int(value)
        logger.info("Azure synthesis timing %s", json.dumps(diagnostics))
        healthy = True
        return {"provider": "azure", "voice": settings["SPEECH_VOICE"], "mimeType": "audio/wav",
                "audioBase64": encoded, "subtitles": subtitles,
                "visemes": sorted(visemes, key=lambda cue: cue["time"]), "diagnostics": diagnostics}
    finally:
        if lease is not None:
            speech_pool.release(lease, healthy=healthy)
        _slots.release()


