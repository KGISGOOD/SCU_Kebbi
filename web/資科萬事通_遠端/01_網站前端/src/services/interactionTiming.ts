/** SDK times overlap; they are diagnostic measurements, not additive phases. */
export type AzureSynthesisTiming = {
  backendMs?: number; acquireMs?: number; firstAudioMs?: number; synthesisMs?: number; encodingMs?: number;
  sdkFirstByteMs?: number; sdkFinishMs?: number; networkMs?: number; serviceFirstByteMs?: number; audioBytes?: number;
  connectionReused?: boolean; connectionReady?: boolean; preconnected?: boolean;
};
export type TimingPhase = 'ai' | 'speechSettings' | 'synthesis' | 'audioPreparation' | 'startupBuffer' | 'playbackStart' | 'browserVoice';
type BatchEvent = 'requested' | 'ready' | 'playing' | 'ended';
export type SpeechBatchMeasurement = { index: number; characters?: number; durationSeconds?: number; azure?: AzureSynthesisTiming } & Partial<Record<BatchEvent, number>>;
type TimingMark = 'aiReady' | 'captionUpdated' | 'audioReceived' | 'audioStarted';
type TimingOutcome = 'completed' | 'cancelled' | 'error' | 'silent';
type PhaseResult = 'ok' | 'error';
export type InteractionMeasurement = {
  id: number; source: 'voice' | 'text'; createdAt: string; status: 'running' | TimingOutcome;
  elapsedMs?: number;
  phases: Partial<Record<TimingPhase, { startMs: number; endMs?: number; result?: PhaseResult }>>;
  marks: Partial<Record<TimingMark, number>>;
  details: {
    answerCharacters?: number; spokenCharacters?: number; subtitleCount?: number;
    provider?: 'azure' | 'browser'; voice?: string; chatAttempts?: number; synthesisAttempts?: number;
    chatStatuses?: number[]; synthesisStatuses?: number[]; audioDurationSeconds?: number;
    speechBatchCount?: number; maximumTransitionGapMs?: number; speechBatches?: SpeechBatchMeasurement[];
  };
};
export type InteractionTimer = {
  start: (phase: TimingPhase) => (result?: PhaseResult) => void;
  mark: (mark: TimingMark) => void;
  info: (details: Partial<InteractionMeasurement['details']>) => void;
  response: (kind: 'chat' | 'synthesis', status: number) => void;
  batch: (index: number, event: BatchEvent, details?: { characters?: number; durationSeconds?: number }) => void;
  azure: (index: number, metrics: AzureSynthesisTiming) => void;
  finish: (outcome: TimingOutcome) => void;
};

/** In-memory timing and public voice labels: no question, answer, audio or credentials. */
export function createInteractionTimingStore(now = () => performance.now(), date = () => new Date().toISOString()) {
  let sequence = 0;
  let records: readonly InteractionMeasurement[] = [];
  const listeners = new Set<() => void>();
  const update = (id: number, transform: (record: InteractionMeasurement) => InteractionMeasurement) => {
    const index = records.findIndex(record => record.id === id && record.status === 'running');
    if (index < 0) return;
    records = records.map((record, i) => i === index ? transform(record) : record);
    listeners.forEach(listener => listener());
  };
  return {
    subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
    getSnapshot: () => records,
    start(source: 'voice' | 'text'): InteractionTimer {
      const id = ++sequence, began = now();
      const elapsed = () => Math.max(0, now() - began);
      const record: InteractionMeasurement = { id, source, createdAt: date(), status: 'running', phases: {}, marks: {}, details: {} };
      records = [record, ...records].slice(0, 10);
      listeners.forEach(listener => listener());
      return {
        start(phase) {
          update(id, record => record.phases[phase] ? record : { ...record, phases: { ...record.phases, [phase]: { startMs: elapsed() } } });
          return (result = 'ok') => update(id, record => {
            const span = record.phases[phase];
            return !span || span.endMs !== undefined ? record
              : { ...record, phases: { ...record.phases, [phase]: { ...span, endMs: elapsed(), result } } };
          });
        },
        mark(mark) { update(id, record => record.marks[mark] !== undefined ? record : { ...record, marks: { ...record.marks, [mark]: elapsed() } }); },
        info(details) { update(id, record => ({ ...record, details: { ...record.details, ...details } })); },
        response(kind, status) {
          const key = kind === 'chat' ? 'chatStatuses' : 'synthesisStatuses';
          update(id, record => ({ ...record, details: { ...record.details, [key]: [...(record.details[key] ?? []), status] } }));
        },
        batch(index, event, details = {}) {
          update(id, record => {
            const batches = record.details.speechBatches ?? [];
            const previous = batches.find(batch => batch.index === index) ?? { index };
            const next = { ...previous, ...details, [event]: previous[event] ?? elapsed() };
            return { ...record, details: { ...record.details, speechBatches: [...batches.filter(batch => batch.index !== index), next].sort((a, b) => a.index - b.index) } };
          });
        },
        azure(index, metrics) {
          update(id, record => {
            const batches = record.details.speechBatches ?? [];
            const previous = batches.find(batch => batch.index === index) ?? { index };
            const next = { ...previous, azure: { ...metrics } };
            return { ...record, details: { ...record.details, speechBatches: [...batches.filter(batch => batch.index !== index), next].sort((a, b) => a.index - b.index) } };
          });
        },
        finish(status) { update(id, record => ({ ...record, status, elapsedMs: elapsed() })); },
      };
    },
  };
}

export const interactionTiming = createInteractionTimingStore();
export const startInteractionTiming = interactionTiming.start;
export const EMPTY_MEASUREMENTS: readonly InteractionMeasurement[] = [];
export const phaseDuration = (record: InteractionMeasurement, phase: TimingPhase) => {
  const span = record.phases[phase];
  return span?.endMs === undefined ? undefined : Math.max(0, span.endMs - span.startMs);
};
