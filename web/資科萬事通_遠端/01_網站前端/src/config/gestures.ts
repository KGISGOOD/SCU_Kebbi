/** Movement rates only: speech, subtitles and viseme clocks are never rescaled. */
export const GESTURE_SPEEDS = [1, 1.2, 1.4] as const;
export type GestureSpeed = typeof GESTURE_SPEEDS[number];
export type AnswerGestures = 'system' | 'on' | 'off';
export const GESTURE_STYLES = [
  { id: 'explain', label: '單手攤掌' },
  { id: 'openBoth', label: '雙手微展' },
  { id: 'indicate', label: '輕微指示' },
  { id: 'emphasize', label: '重點強調' },
  { id: 'gather', label: '向內收回' },
  { id: 'invite', label: '友善邀請' },
] as const;
export type GestureStyle = typeof GESTURE_STYLES[number]['id'];
export const GESTURE_SETTINGS = {
  defaultSpeed: 1.4 as GestureSpeed,
  riseSeconds: 1.05,
  palmSeconds: 1.05,
  returnSeconds: 1.10,
  cancelReturnSeconds: 0.85,
  baseAngularSpeed: 2.4,
  minimumRestSeconds: 1.8,
  sameStyleCooldownSeconds: 12,
} as const;
/** 1.2x = +25% arm rise, +15% palm opening, +12% return; 1.4x is a faster comparison. */
export function getGestureRates(speed: number = GESTURE_SETTINGS.defaultSpeed) {
  const step = (Math.max(1, Math.min(1.4, speed)) - 1) / 0.2;
  return { arm: 1 + 0.25 * step, palm: 1 + 0.15 * step,
    returning: 1 + 0.12 * step, hold: 1 / (1 + 0.15 * step) };
}
