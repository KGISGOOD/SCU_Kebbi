import { createSpeechBatches } from '@/src/services/speechBatches';
import { playSpeechQueue, type SynthesizedSpeech } from '@/src/services/speechQueue';
import type { InteractionTimer, AzureSynthesisTiming } from '@/src/services/interactionTiming';

export type SpeechServiceStatus = { provider: 'azure'; configured: boolean; voice: string; message: string };


let warmPending: Promise<void> | undefined;
let lastWarmAt = -Infinity;

/** Best effort only: never block AI generation, audio playback or the microphone. */
export function warmAzureSpeech(): Promise<void> {
  if (typeof window === 'undefined') return Promise.resolve();
  if (warmPending) return warmPending;
  if (performance.now() - lastWarmAt < 5000) return Promise.resolve();
  lastWarmAt = performance.now();
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 4500);
  warmPending = fetch('/api/speech/warm', { method: 'POST', signal: controller.signal, cache: 'no-store' })
    .then(async response => { await response.body?.cancel(); })
    .catch(() => undefined)
    .finally(() => { clearTimeout(timeout); warmPending = undefined; });
  return warmPending;
}

function safeAzureTiming(raw: unknown): AzureSynthesisTiming {
  if (!raw || typeof raw !== 'object') return {};
  const data = raw as Record<string, unknown>, clean: AzureSynthesisTiming = {};
  for (const key of ['backendMs', 'acquireMs', 'firstAudioMs', 'synthesisMs', 'encodingMs',
    'sdkFirstByteMs', 'sdkFinishMs', 'networkMs', 'serviceFirstByteMs', 'audioBytes'] as const) {
    const value = data[key];
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) clean[key] = value;
  }
  for (const key of ['connectionReused', 'connectionReady', 'preconnected'] as const) {
    if (typeof data[key] === 'boolean') clean[key] = data[key];
  }
  return clean;
}


export async function getSpeechServiceStatus(signal?: AbortSignal): Promise<SpeechServiceStatus> {
  const response = await fetch('/api/speech', { cache: 'no-store', signal });
  if (!response.ok) throw new Error('無法確認 Azure 語音設定，請確認後端已啟動。');
  return response.json() as Promise<SpeechServiceStatus>;
}

function waitForSynthesisRetry(signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abortError = () => signal.reason ?? new DOMException('Speech cancelled', 'AbortError');
    if (signal.aborted) { reject(abortError()); return; }
    const abort = () => { clearTimeout(timer); signal.removeEventListener('abort', abort); reject(abortError()); };
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve(); }, 600);
    signal.addEventListener('abort', abort, { once: true });
  });
}

/** Retry once before any audio starts; cancelled or superseded speech stays cancelled. */
async function requestSynthesis(sentences: string[], signal: AbortSignal, timing?: InteractionTimer, onAttempt?: () => void): Promise<Response> {
  const body = JSON.stringify({ sentences });
  for (let attempt = 0; attempt < 2; attempt++) {
    if (onAttempt) onAttempt(); else timing?.info({ synthesisAttempts: attempt + 1 });
    let response: Response;
    try {
      response = await fetch('/api/speech', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal,
      });
      timing?.response('synthesis', response.status);
    } catch (error) {
      if (signal.aborted || attempt > 0 || !(error instanceof TypeError)) throw error;
      await waitForSynthesisRetry(signal); continue;
    }
    if (attempt === 0 && (response.status === 502 || response.status === 504)) {
      await response.body?.cancel();
      await waitForSynthesisRetry(signal); continue;
    }
    return response;
  }
  throw new Error('Azure 語音合成失敗，請稍後再試。');
}

/** Each batch retains its actual Azure bookmarks/visemes, offset by the real media durations. */
export async function playAzureSpeech(sentences: string[], signal: AbortSignal, events: {
  onReady: (voice: string) => void;
  onPlaying: () => void;
  onPaused: () => void;
  onSubtitle: (index: number) => void;
}, timing?: InteractionTimer): Promise<void> {
  if (!sentences.length || sentences.length > 100 || sentences.some(sentence => !sentence.trim()) ||
      sentences.reduce((sum, sentence) => sum + sentence.length, 0) > 4000) {
    throw new Error('朗讀文字不可空白，且總長度不可超過 4000 字元。');
  }
  let attempts = 0;
  await playSpeechQueue(createSpeechBatches(sentences), signal, events, async (batch, batchSignal) => {
    const response = await requestSynthesis(batch.sentences, batchSignal, timing, () => { attempts++; timing?.info({ synthesisAttempts: attempts }); });
    if (!response.ok) {
      const body = await response.json().catch(() => ({})) as { error?: string };
      throw new Error(body.error || 'Azure 語音合成失敗。');
    }
    const data = await response.json() as SynthesizedSpeech;
    if (data.mimeType !== 'audio/wav' || typeof data.audioBase64 !== 'string' || !data.audioBase64 ||
        !Array.isArray(data.subtitles) || data.subtitles.length !== batch.sentences.length ||
        data.subtitles.some((cue, index) => cue.index !== index || !Number.isFinite(cue.time) || cue.time < 0 ||
          (index > 0 && cue.time < data.subtitles[index - 1].time))) {
      throw new Error('Azure 語音或字幕時間格式不正確。');
    }
    if (!Array.isArray(data.visemes) || !data.visemes.length || !data.visemes.some(cue => cue.id > 0) || data.visemes.some((cue, i) => !Number.isInteger(cue.id) || cue.id < 0 || cue.id > 21 ||
        !Number.isFinite(cue.time) || cue.time < 0 || (i > 0 && cue.time < data.visemes[i - 1].time))) {
      throw new Error('Azure 嘴型時間格式不正確。');
    }
    const metrics = safeAzureTiming(data.diagnostics);
    if (Object.keys(metrics).length) timing?.azure(batch.index, metrics);
    return data;
  }, timing);
}
