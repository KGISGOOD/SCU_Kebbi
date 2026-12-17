export const RECOGNITION_EVENTS = [
  'requested', 'unsupported', 'permission_request', 'permission_granted', 'permission_error', 'preflight_stopped',
  'start_called', 'start', 'audiostart', 'audioend', 'soundstart', 'soundend', 'speechstart', 'speechend',
  'result', 'error', 'silence_scheduled', 'silence_stop', 'manual_stop', 'end', 'restart_scheduled',
  'restart_called', 'finalized', 'unmounted',
] as const;
export type RecognitionEventName = typeof RECOGNITION_EVENTS[number];
type EventDetails = { remainingMs?: number; hasTranscript?: boolean; hasFinal?: boolean; trackMuted?: boolean; errorCode?: string };
type Outcome = 'recognized' | 'empty' | 'error' | 'cancelled';
export type RecognitionMeasurement = {
  id: number; status: 'running' | Outcome; elapsedMs?: number;
  events: ({ name: RecognitionEventName; timeMs: number } & EventDetails)[];
};
export type RecognitionTrace = { event: (name: RecognitionEventName, details?: EventDetails) => void; finish: (status: Outcome) => void };
const errors = new Set(['aborted', 'no-speech', 'audio-capture', 'network', 'not-allowed', 'service-not-allowed',
  'bad-grammar', 'language-not-supported', 'NotAllowedError', 'PermissionDeniedError', 'NotFoundError',
  'DevicesNotFoundError', 'NotReadableError', 'TrackStartError', 'SecurityError', 'InvalidStateError']);

/** Bounded in-memory events only. No audio, transcript, device label or persistent storage. */
export function createRecognitionDiagnostics(now = () => performance.now()) {
  let sequence = 0, records: readonly RecognitionMeasurement[] = [];
  const listeners = new Set<() => void>();
  const update = (id: number, change: (record: RecognitionMeasurement) => RecognitionMeasurement) => {
    if (!records.some(record => record.id === id && record.status === 'running')) return;
    records = records.map(record => record.id === id ? change(record) : record);
    listeners.forEach(listener => listener());
  };
  return {
    subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
    getSnapshot: () => records,
    start(): RecognitionTrace {
      const id = ++sequence, began = now();
      const elapsed = () => Math.max(0, now() - began);
      const record: RecognitionMeasurement = { id, status: 'running', events: [] };
      records = [record, ...records].slice(0, 10);
      listeners.forEach(listener => listener());
      return {
        event(name, details = {}) {
          if (!(RECOGNITION_EVENTS as readonly string[]).includes(name)) return;
          const safe: EventDetails = {};
          if (typeof details.remainingMs === 'number' && Number.isFinite(details.remainingMs) && details.remainingMs >= 0) safe.remainingMs = details.remainingMs;
          for (const key of ['hasTranscript', 'hasFinal', 'trackMuted'] as const) {
            if (typeof details[key] === 'boolean') safe[key] = details[key];
          }
          if (details.errorCode !== undefined) safe.errorCode = errors.has(details.errorCode) ? details.errorCode : 'other';
          update(id, record => ({ ...record, events: [...record.events, { name, timeMs: elapsed(), ...safe }].slice(-80) }));
        },
        finish(status) { update(id, record => ({ ...record, status, elapsedMs: elapsed() })); },
      };
    },
  };
}

export const recognitionDiagnostics = createRecognitionDiagnostics();
export const EMPTY_RECOGNITION_MEASUREMENTS: readonly RecognitionMeasurement[] = [];
