"""Two exclusive Azure synthesizers, shared by pre-connect and synthesis workers."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import threading
import time
from typing import Any


class SpeechPoolBusy(Exception):
    pass


@dataclass(eq=False)
class Entry:
    synthesizer: Any = field(repr=False)
    connection: Any = field(repr=False)
    identity: str = field(repr=False)
    last_used: float
    busy: bool = False
    ready: bool = False
    opening: bool = False
    warming: bool = False
    preconnected: bool = False
    uses: int = 0


@dataclass
class Lease:
    entry: Entry = field(repr=False)
    reused: bool
    connection_ready: bool
    preconnected: bool


def _create_native(settings):
    import azure.cognitiveservices.speech as sdk
    config = sdk.SpeechConfig(subscription=settings['SPEECH_KEY'], region=settings['SPEECH_REGION'])
    config.speech_synthesis_voice_name = settings['SPEECH_VOICE']
    config.set_speech_synthesis_output_format(sdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm)
    synthesizer = sdk.SpeechSynthesizer(speech_config=config, audio_config=None)
    return synthesizer, sdk.Connection.from_speech_synthesizer(synthesizer)


class SynthesizerPool:
    def __init__(self, capacity=2, idle_seconds=120, factory=_create_native, clock=time.monotonic):
        self.capacity = capacity
        self.idle_seconds = idle_seconds
        self._factory = factory
        self._clock = clock
        self._lock = threading.RLock()
        self._available = threading.Condition(self._lock)
        self._entries: list[Entry] = []

    @staticmethod
    def _identity(settings):
        # Fingerprint is internal only; raw credentials are never retained in diagnostics.
        values = [settings[name] for name in ('SPEECH_KEY', 'SPEECH_REGION', 'SPEECH_VOICE')]
        return hashlib.sha256('\0'.join(values).encode()).hexdigest()

    @staticmethod
    def _close(entries):
        for entry in entries:
            try:
                entry.connection.connected.disconnect_all()
                entry.connection.disconnected.disconnect_all()
                entry.connection.close()
            except Exception:
                pass

    def _prune(self, identity):
        now = self._clock()
        with self._lock:
            stale = [entry for entry in self._entries if not entry.busy and
                     (entry.identity != identity or now-entry.last_used >= self.idle_seconds)]
            self._entries = [entry for entry in self._entries if entry not in stale]
        self._close(stale)

    def _create(self, settings, identity):
        synthesizer, connection = self._factory(settings)
        entry = Entry(synthesizer, connection, identity, self._clock())
        def connected(_event):
            with self._lock:
                entry.ready = True
                entry.opening = False
        def disconnected(_event):
            with self._lock:
                entry.ready = False
                entry.opening = False
        connection.connected.connect(connected)
        connection.disconnected.connect(disconnected)
        self._entries.append(entry)
        return entry

    def acquire(self, settings):
        identity = self._identity(settings)
        self._prune(identity)
        with self._lock:
            available = [entry for entry in self._entries if not entry.busy and entry.identity == identity]
            deadline = time.monotonic()+2
            while not available and len(self._entries) >= self.capacity and any(entry.warming for entry in self._entries):
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    break
                self._available.wait(remaining)
                available = [entry for entry in self._entries if not entry.busy and entry.identity == identity]
            reused = bool(available)
            if available:
                entry = min(available, key=lambda item: item.last_used)
            elif len(self._entries) < self.capacity:
                entry = self._create(settings, identity)
            else:
                raise SpeechPoolBusy()
            entry.busy = True
            return Lease(entry, reused, entry.ready, entry.preconnected)

    def release(self, lease, healthy=True):
        entry = lease.entry
        with self._lock:
            entry.busy = False
            entry.warming = False
            entry.last_used = self._clock()
            entry.uses += 1
            discard = not healthy and entry in self._entries
            if discard:
                self._entries.remove(entry)
            self._available.notify_all()
        if discard:
            self._close([entry])

    def warm(self, settings):
        identity = self._identity(settings)
        self._prune(identity)
        with self._lock:
            while len(self._entries) < self.capacity:
                self._create(settings, identity)
            candidates = [entry for entry in self._entries if not entry.busy and entry.identity == identity]
            to_open = [entry for entry in candidates if not entry.ready and not entry.opening]
            for entry in candidates:
                entry.last_used = self._clock()
            for entry in to_open:
                entry.opening = True
                entry.preconnected = True
                entry.busy = True  # Reserve while issuing open; never retire an active synthesis.
                entry.warming = True
        # open(True) initiates a connection without waiting for any synthesized audio.
        for entry in to_open:
            try:
                entry.connection.open(True)
            except Exception:
                self.release(Lease(entry, True, False, True), healthy=False)
            else:
                self.release(Lease(entry, True, entry.ready, True))
        with self._lock:
            current = [entry for entry in self._entries if entry.identity == identity]
            return {'warmed': len(current), 'ready': sum(entry.ready for entry in current)}

    def close(self):
        with self._lock:
            entries, self._entries = self._entries, []
        self._close(entries)


speech_pool = SynthesizerPool()
