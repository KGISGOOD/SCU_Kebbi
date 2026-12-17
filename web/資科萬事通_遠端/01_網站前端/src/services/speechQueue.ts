import { setSpeechTimeline, type VisemeCue, type SpeechPhrase } from '@/src/services/speechPlayback';
import type { InteractionTimer, AzureSynthesisTiming } from '@/src/services/interactionTiming';
import { SPEECH_QUEUE, startupBufferMs, type SpeechBatch } from '@/src/services/speechBatches';

export type SynthesizedSpeech = {
  provider: 'azure'; voice: string; mimeType: string; audioBase64: string;
  subtitles: { index: number; time: number }[]; visemes: VisemeCue[]; diagnostics?: AzureSynthesisTiming;
};
export type SpeechQueueEvents = {
  onReady: (voice: string) => void; onPlaying: () => void; onPaused: () => void;
  onSubtitle: (index: number) => void;
};
type Prepared = {
  audio: HTMLAudioElement; duration: number; voice: string;
  subtitles: SynthesizedSpeech['subtitles']; visemes: VisemeCue[];
  requestMs: number; dispose: () => void;
};
type Outcome = { ok: true; value: Prepared } | { ok: false; error: unknown };
const abortReason = (signal: AbortSignal) => signal.reason ?? new DOMException('Speech cancelled', 'AbortError');

async function prepareAudio(data: SynthesizedSpeech, signal: AbortSignal): Promise<Prepared> {
  const bytes = Uint8Array.from(atob(data.audioBase64), char => char.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type: data.mimeType }));
  const audio = new Audio();
  audio.preload = 'auto';
  const dispose = () => {
    audio.onplaying = audio.onpause = audio.onwaiting = audio.ontimeupdate = audio.onended = audio.onerror = null;
    audio.oncanplay = null; audio.pause(); audio.removeAttribute('src'); audio.load(); URL.revokeObjectURL(url);
  };
  try {
    await new Promise<void>((resolve, reject) => {
      let done = false;
      const finish = (error?: unknown) => {
        if (done) return; done = true; clearTimeout(timeout);
        signal.removeEventListener('abort', abort); audio.oncanplay = audio.onerror = null;
        if (error) reject(error); else resolve();
      };
      const abort = () => finish(abortReason(signal));
      const timeout = setTimeout(() => finish(new Error('音訊準備逾時，請重新試聽。')), SPEECH_QUEUE.audioReadyTimeoutMs);
      audio.oncanplay = () => Number.isFinite(audio.duration) && audio.duration > 0
        ? finish() : finish(new Error('Azure 語音長度不正確。'));
      audio.onerror = () => finish(new Error('Azure 語音載入失敗，請重新試聽。'));
      signal.addEventListener('abort', abort, { once: true });
      if (signal.aborted) { abort(); return; }
      audio.src = url; audio.load();
    });
    if (signal.aborted) throw abortReason(signal);
    return { audio, duration: audio.duration, voice: data.voice, subtitles: data.subtitles, visemes: data.visemes, requestMs: 0, dispose };
  } catch (error) { dispose(); throw error; }
}

function waitUpTo(work: Promise<Outcome>, milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    let done = false;
    const finish = (error?: unknown) => {
      if (done) return; done = true; clearTimeout(timeout); signal.removeEventListener('abort', abort);
      if (error) reject(error); else resolve();
    };
    const abort = () => finish(abortReason(signal));
    const timeout = setTimeout(() => finish(), milliseconds);
    signal.addEventListener('abort', abort, { once: true });
    if (signal.aborted) abort(); else void work.then(() => finish());
  });
}

/** One session clock. Its media clock freezes during loading gaps and offsets every local cue. */
export async function playSpeechQueue(batches: readonly SpeechBatch[], signal: AbortSignal,
  events: SpeechQueueEvents, synthesize: (batch: SpeechBatch, signal: AbortSignal) => Promise<SynthesizedSpeech>, timing?: InteractionTimer): Promise<void> {
  if (!batches.length) return;
  const controller = new AbortController(), local = controller.signal;
  const forwardAbort = () => controller.abort(abortReason(signal));
  signal.addEventListener('abort', forwardAbort, { once: true });
  if (signal.aborted) forwardAbort();
  const promises = new Map<number, Promise<Outcome>>(), ready = new Map<number, Prepared>();
  const settled = new Set<number>(), resources = new Set<Prepared>(), requestedAt = new Map<number, number>();
  const cues: VisemeCue[] = [], phrases: SpeechPhrase[] = [], offsets: number[] = [];
  let registered = 0, knownDuration = 0, mediaEnd = 0, active: Prepared | undefined;
  let activeOffset = 0, firstPlaying = false, lastEndedAt: number | undefined, maxGap = 0;
  const clearTimeline = setSpeechTimeline(cues, () => active ? activeOffset + active.audio.currentTime : mediaEnd,
    phrases, () => knownDuration);
  timing?.info({ speechBatchCount: batches.length });

  const registerReady = () => {
    while (ready.has(registered)) {
      const item = ready.get(registered)!, batch = batches[registered];
      offsets[registered] = knownDuration;
      cues.push(...item.visemes.map(cue => ({ id: cue.id, time: knownDuration + Math.min(item.duration, cue.time) })));
      cues.push({ id: 0, time: knownDuration + item.duration });
      phrases.push(...item.subtitles.map(cue => ({ index: batch.offset + cue.index, time: knownDuration + cue.time, text: batch.sentences[cue.index] })));
      knownDuration += item.duration; registered++;
    }
    timing?.info({ audioDurationSeconds: knownDuration });
  };
  const load = (index: number): Promise<Outcome> => {
    const existing = promises.get(index); if (existing) return existing;
    const batch = batches[index], began = performance.now(); requestedAt.set(index, began);
    timing?.batch(index, 'requested', { characters: batch.characters });
    const work = (async () => {
      const finishRequest = index === 0 ? timing?.start('synthesis') : undefined;
      let data: SynthesizedSpeech;
      try {
        data = await synthesize(batch, local); finishRequest?.();
        if (index === 0) timing?.mark('audioReceived');
      } catch (error) { finishRequest?.('error'); throw error; }
      const requestMs = performance.now() - began;
      if (local.aborted) throw abortReason(local);
      const finishPreparation = index === 0 ? timing?.start('audioPreparation') : undefined;
      let prepared: Prepared;
      try { prepared = await prepareAudio(data, local); finishPreparation?.(); }
      catch (error) { finishPreparation?.('error'); throw error; }
      prepared.requestMs = requestMs;
      resources.add(prepared); ready.set(index, prepared);
      timing?.batch(index, 'ready', { durationSeconds: prepared.duration }); registerReady();
      return prepared;
    })();
    // Background failures are retained for the consumer, never left as unhandled rejections.
    const outcome: Promise<Outcome> = work.then(value => { settled.add(index); return { ok: true, value }; },
      error => { settled.add(index); return { ok: false, error }; });
    promises.set(index, outcome); return outcome;
  };
  const play = async (item: Prepared, batch: SpeechBatch) => {
    active = item; activeOffset = offsets[batch.index];
    const audio = item.audio;
    let frame = 0, lastSubtitle = -1, playing = false;
    const syncCaptions = () => {
      if (!playing) return;
      let next = -1;
      for (const cue of item.subtitles) { if (cue.time > audio.currentTime) break; next = cue.index; }
      if (next >= 0 && next !== lastSubtitle) { lastSubtitle = next; events.onSubtitle(batch.offset + next); }
    };
    const tick = () => { syncCaptions(); frame = requestAnimationFrame(tick); };
    const finishFirstPlayback = !firstPlaying ? timing?.start('playbackStart') : undefined;
    try {
      await new Promise<void>((resolve, reject) => {
        let done = false;
        const finish = (error?: unknown) => {
          if (done) return; done = true; playing = false; cancelAnimationFrame(frame);
          local.removeEventListener('abort', abort);
          audio.onplaying = audio.onpause = audio.onwaiting = audio.ontimeupdate = audio.onended = audio.onerror = null;
          if (error) reject(error); else resolve();
        };
        const abort = () => { audio.pause(); finish(abortReason(local)); };
        audio.onplaying = () => {
          if (local.aborted) return;
          playing = true;
          if (!firstPlaying) { firstPlaying = true; finishFirstPlayback?.(); timing?.mark('audioStarted'); }
          if (lastEndedAt !== undefined) { maxGap = Math.max(maxGap, performance.now() - lastEndedAt); timing?.info({ maximumTransitionGapMs: maxGap }); lastEndedAt = undefined; }
          timing?.batch(batch.index, 'playing');
          events.onPlaying(); cancelAnimationFrame(frame); tick();
        };
        const paused = () => { playing = false; cancelAnimationFrame(frame); if (!local.aborted) events.onPaused(); };
        audio.onpause = paused; audio.onwaiting = paused; audio.ontimeupdate = syncCaptions;
        audio.onended = () => {
          mediaEnd = activeOffset + item.duration; active = undefined; lastEndedAt = performance.now();
          timing?.batch(batch.index, 'ended'); finish();
        };
        audio.onerror = () => finish(new Error('Azure 語音播放失敗，請重新試聽。'));
        local.addEventListener('abort', abort, { once: true });
        if (local.aborted) { abort(); return; }
        void audio.play().catch(() => finish(new Error('瀏覽器未允許播放語音，請點擊「試聽男聲」後再試。')));
      });
    } catch (error) { finishFirstPlayback?.('error'); throw error; }
  };

  try {
    if (local.aborted) throw abortReason(local);
    const first = load(0);
    const next = batches.length > 1 ? load(1) : undefined; // Both requests start before playback.
    for (let index = 0; index < batches.length; index++) {
      if (index > 0 && !settled.has(index)) events.onPaused();
      const outcome = await (index === 0 ? first : load(index));
      if (!outcome.ok) throw outcome.error;
      if (local.aborted) throw abortReason(local);
      const item = outcome.value;
      if (index === 0) {
        events.onReady(item.voice);
        const buffer = startupBufferMs(batches[0], batches[1], item.requestMs,
          performance.now() - (requestedAt.get(1) ?? performance.now()), item.duration, settled.has(1));
        if (buffer > 0 && next) {
          const finishBuffer = timing?.start('startupBuffer');
          try { await waitUpTo(next, buffer, local); finishBuffer?.(); }
          catch (error) { finishBuffer?.('error'); throw error; }
        }
      }
      // Keep only one following batch in flight; maximum two requests at startup.
      if (index + 1 < batches.length) void load(index + 1);
      await play(item, batches[index]);
      item.dispose(); resources.delete(item); ready.delete(index); promises.delete(index);
    }
  } finally {
    controller.abort(); signal.removeEventListener('abort', forwardAbort);
    clearTimeline(); resources.forEach(item => item.dispose());
  }
}
