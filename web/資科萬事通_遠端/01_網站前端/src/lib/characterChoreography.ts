import type { SpeechPhrase } from '@/src/services/speechPlayback';
import { GESTURE_SETTINGS, getGestureRates, type GestureStyle } from '@/src/config/gestures';
export type { GestureStyle } from '@/src/config/gestures';
export type GestureCue = { start: number; end: number; style: GestureStyle; amplitude: number; phrase: number };
const clamp = (x: number) => Math.max(0, Math.min(1, x));
const ease = (x: number) => { const t = clamp(x); return t * t * t * (t * (t * 6 - 15) + 10); };
function hash(text: string) { let n = 2166136261; for (const c of text) n = Math.imul(n ^ c.charCodeAt(0), 16777619); return n >>> 0; }

/** Transparent text rules, not semantic or prosodic inference from the audio. */
function preferences(text: string): GestureStyle[] {
  if (/比較|分別|一方面|另一方面|分成|包含|幾種|多種|整體|兩個|三個/.test(text)) return ['openBoth', 'explain', 'indicate'];
  if (/重點|注意|關鍵|建議|記得|重要|首先|最後/.test(text)) return ['emphasize', 'indicate', 'explain'];
  if (/例如|譬如|這裡|可以看到|查看|上方|下方|畫面/.test(text)) return ['indicate', 'explain', 'emphasize'];
  if (/整理|總結|整合|歸納|一起|我會|我們/.test(text)) return ['gather', 'explain', 'openBoth'];
  if (/如果|歡迎|隨時|告訴我|提問|你可以|需要|協助/.test(text)) return ['invite', 'explain', 'gather'];
  return [];
}
/** Same caption anchors/selection for all speed comparisons; faster profiles rest sooner. */
export function createGesturePlan(phrases: readonly SpeechPhrase[], duration: number): GestureCue[] {
  if (!Number.isFinite(duration) || duration <= 0) return [];
  const result: GestureCue[] = [], lastUsed = new Map<GestureStyle, number>();
  let previousEnd = -6;
  for (let i = 0; i < phrases.length; i++) {
    const phrase = phrases[i], seed = hash(phrase.text), choices = preferences(phrase.text);
    const length = phrase.text.replace(/[\s，。！？、,.!?]/g, '').length;
    const start = Math.max(0, phrase.time + 0.12 + (seed % 13) / 100);
    const next = Math.min(duration, phrases[i + 1]?.time ?? duration);
    const end = Math.min(next - 0.14, start + 3.4 + (seed % 10) / 10);
    if (length < 7 || end - start < 2.6 || start - previousEnd < GESTURE_SETTINGS.minimumRestSeconds) continue;
    if (!choices.length) {
      if (length < 16 || !/[。！？!?][」』”"]?$/.test(phrase.text) || start - previousEnd < 4.8) continue;
      choices.push('explain', 'indicate', 'gather');
    }
    const recent = result.slice(-2).map(item => item.style);
    const style = choices.find(candidate => !recent.includes(candidate) && start - (lastUsed.get(candidate) ?? -100) >= GESTURE_SETTINGS.sameStyleCooldownSeconds
      && (!['openBoth', 'gather'].includes(candidate) || end - start >= 3.35));
    if (!style) continue;
    const base = style === 'openBoth' ? 0.72 : style === 'emphasize' ? 0.80 : style === 'indicate' ? 0.78 : 0.84;
    const amplitude = Math.min(0.94, base + ((seed % 9) - 4) / 100);
    result.push({ start, end, style, amplitude, phrase: phrase.index });
    lastUsed.set(style, start); previousEnd = end;
  }
  return result;
}

export function gestureDurations(cue: Pick<GestureCue, 'start' | 'end'>, speed: number = GESTURE_SETTINGS.defaultSpeed) {
  const duration = cue.end - cue.start, rates = getGestureRates(speed);
  const baseRise = Math.min(GESTURE_SETTINGS.riseSeconds, duration * 0.36);
  const baseReturn = Math.min(GESTURE_SETTINGS.returnSeconds, duration * 0.38);
  const rise = baseRise / rates.arm, palm = Math.min(GESTURE_SETTINGS.palmSeconds, baseRise) / rates.palm;
  const hold = Math.max(0, duration - baseRise - baseReturn) * rates.hold;
  const returning = baseReturn / rates.returning;
  return { rise, palm, hold, returning, total: rise + hold + returning };
}
export function sampleGesture(plan: readonly GestureCue[], time: number, speed: number = GESTURE_SETTINGS.defaultSpeed) {
  const cue = plan.find(item => time >= item.start && time < item.end);
  const rest = { weight: 0, palmWeight: 0, nod: 0, accent: 0, attention: 0, side: 0,
    gather: 0, phase: 'clasped', style: 'explain' as GestureStyle, phrase: -1 };
  if (!cue) return rest;
  const timing = gestureDurations(cue, speed), elapsed = time - cue.start;
  if (elapsed >= timing.total) return rest;
  const remaining = timing.total - elapsed;
  const attack = ease(elapsed / timing.rise), release = ease(remaining / timing.returning);
  const palmDelay = 0.07 / getGestureRates(speed).palm;
  const palm = ease((elapsed - palmDelay) / timing.palm);
  const accentProgress = clamp((elapsed - timing.rise - 0.08) / Math.min(0.72, Math.max(0.30, timing.hold)));
  const accent = Math.sin(Math.PI * accentProgress) ** 2;
  const weight = attack * release * cue.amplitude * (cue.style === 'emphasize' ? 0.92 + accent * 0.08 : 1);
  const gather = cue.style === 'gather' ? ease((elapsed - timing.rise) / Math.max(0.45, timing.hold * 0.7)) : 0;
  return { weight, palmWeight: palm * release * cue.amplitude, gather, accent,
    nod: accent * (cue.style === 'emphasize' ? 0.028 : 0.018) * cue.amplitude,
    attention: accent * 0.65, side: cue.style === 'openBoth' ? 0 : cue.style === 'invite' ? -1 : 1,
    phase: elapsed < Math.max(timing.rise, timing.palm + palmDelay) ? 'opening' : remaining < timing.returning ? 'returning' : 'expressing',
    style: cue.style, phrase: cue.phrase };
}
/** Explicit offline preview fixtures, never used as timestamps for real speech. */
export function createGesturePreview(style: GestureStyle | 'auto' = 'auto'): GestureCue[] {
  const styles: GestureStyle[] = style === 'auto' ? ['explain', 'openBoth', 'indicate', 'emphasize', 'gather', 'invite'] : [style];
  return styles.map((value, index) => ({ start: 0.25 + index * 5.8, end: 4.35 + index * 5.8,
    style: value, amplitude: value === 'openBoth' ? 0.76 : 0.86, phrase: index }));
}
