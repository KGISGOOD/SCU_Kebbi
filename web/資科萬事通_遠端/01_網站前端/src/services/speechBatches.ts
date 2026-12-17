export type SpeechBatch = { index: number; offset: number; sentences: string[]; characters: number };
export const SPEECH_QUEUE = {
  // Let a short, complete answer start early without isolating openers like「可以。」.
  firstMinimumCharacters: 10,
  followingTargetCharacters: 90,
  startupBufferMaximumMs: 650,
  transitionSafetyMs: 300,
  audioReadyTimeoutMs: 10000,
} as const;

const startsItem = (text: string) => /^(?:\d{1,3}[.、)）](?!\d)|[（(]\d{1,3}[)）])/.test(text);
const endsSentence = (text: string) => /[。！？!?.][」』”’"'）》】]*$/.test(text);

/** Group existing captions without changing their contents or global indexes. */
export function createSpeechBatches(sentences: readonly string[]): SpeechBatch[] {
  const batches: SpeechBatch[] = [];
  let start = 0, characters = 0;
  for (let i = 0; i < sentences.length; i++) {
    characters += sentences[i].length;
    const boundary = endsSentence(sentences[i]) || startsItem(sentences[i + 1] ?? '') || i === sentences.length - 1;
    const target = batches.length ? SPEECH_QUEUE.followingTargetCharacters : SPEECH_QUEUE.firstMinimumCharacters;
    if (boundary && (characters >= target || i === sentences.length - 1)) {
      batches.push({ index: batches.length, offset: start, sentences: sentences.slice(start, i + 1), characters });
      start = i + 1; characters = 0;
    }
  }
  return batches;
}

/** No fixed delay: wait briefly only when estimated remaining work exceeds the first clip. */
export function startupBufferMs(first: SpeechBatch, next: SpeechBatch | undefined,
  firstRequestMs: number, nextElapsedMs: number, firstAudioSeconds: number, nextSettled: boolean): number {
  if (!next || nextSettled) return 0;
  const ratio = Math.max(0.6, Math.min(3, next.characters / Math.max(1, first.characters)));
  const risk = firstRequestMs * ratio - nextElapsedMs + SPEECH_QUEUE.transitionSafetyMs - firstAudioSeconds * 1000;
  return Math.max(0, Math.min(SPEECH_QUEUE.startupBufferMaximumMs, Math.ceil(risk)));
}
