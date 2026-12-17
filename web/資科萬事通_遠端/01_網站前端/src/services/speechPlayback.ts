/** 真實 TTS 事件提供給人物動畫；日後更換語音服務仍可沿用。 */
export type SpeechPlayback = { active: boolean; started: boolean; paused: boolean; sentence: number; voice: string };
let snapshot: SpeechPlayback = { active: false, started: false, paused: false, sentence: 0, voice: '' };
export function getSpeechPlayback() { return snapshot; }
export function setSpeechPlayback(update: Partial<SpeechPlayback>) { snapshot = { ...snapshot, ...update }; }

export type VisemeCue = { id: number; time: number };
export type SpeechPhrase = { index: number; time: number; text: string };
type SpeechTimeline = { cues: readonly VisemeCue[]; phrases: readonly SpeechPhrase[]; getTime: () => number; getDuration: () => number };
let timeline: SpeechTimeline | undefined;
export function getSpeechTimeline() { return timeline; }
export function clearSpeechTimeline() { timeline = undefined; }
/** Cleanup belongs to its own audio, so a canceled old track cannot clear a newer one. */
export function setSpeechTimeline(cues: readonly VisemeCue[], getTime: () => number,
  phrases: readonly SpeechPhrase[] = [], getDuration: () => number = () => cues.at(-1)?.time ?? 0) {
  const own = { cues, phrases, getTime, getDuration }; timeline = own;
  return () => { if (timeline === own) timeline = undefined; };
}
