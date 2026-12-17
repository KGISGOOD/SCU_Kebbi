import type { GestureStyle } from './gestures';

// Wrist offsets use upper-arm lengths; finger direction gives the vertical and depth components.
type WristOffset = readonly [number, number, number];
type RestingHand = {
  wrist: WristOffset;
  fingerDirection: readonly [number, number];
  thumbRoll: number;
};
export type HandPose = {
  shoulderForward?: number;
  rest: { Left: RestingHand; Right: RestingHand };
  speaking: Record<GestureStyle, WristOffset>;
};

const sharedCharacter = {
 author: '專題教授角色（Tripo／Mixamo，臉部局部製作）', license: '來源與使用說明',
 expectedMorphCount: 9, height: 1.8, maxPixelRatio: 2, loadTimeoutMs: 45000,
 camera: { fieldOfView: 30, targetHeight: .88, frameHeight: 2.28, frameWidth: 1.5 },
 lighting: {
   exposure: 1.08, sky: 0xfffbf6, ground: 0x8999aa, hemisphere: .95,
   key: { color: 0xfff7ef, power: 2.65 }, fill: { color: 0xf3f7ff, power: .72 },
   rim: { color: 0xe8f1ff, power: .95 },
 },
 headPitchOffset: 0,
 handPose: undefined,
 idle: { chestBone: 'mixamorigSpine2', maxBreathRise: .0012, maxChestTilt: .0022, smileBase: 0, smileExtra: 0 },
 speaking: { smile: 0, cheek: 0 },
 // Missing expressions stay unbound; never reuse a vowel as a smile.
 expressions: { blink: '', blinkL: 'eyeBlinkLeft', blinkR: 'eyeBlinkRight', browL: '', browR: '', smile: '',
   cheekL: '', cheekR: '', squintL: '', squintR: '', dimpleL: '', dimpleR: '', mouthOpen: '' },
} as const;

export const PROFESSORS = {
  chi: {
    ...sharedCharacter,
    id: 'chi', name: '邱嘉豪教授',
    modelUrl: '/models/professor.glb?v=nose-20261113', fallbackUrl: '/professor-fallback.png',
    sourceUrl: '/models/PROFESSOR_NOTICE.md',
  },
  su: {
    ...sharedCharacter,
    id: 'su', name: '蘇明祥教授',
    headPitchOffset: 0,
    handPose: {
      shoulderForward: .35,
      rest: {
        Left: { wrist: [.52, .65, 1.45], fingerDirection: [-.3, .6], thumbRoll: 0 },
        Right: { wrist: [.49, .58, 1.55], fingerDirection: [-.3, .6], thumbRoll: 0 },
      },
      speaking: {
        explain: [1.5, .95, 2],
        openBoth: [1.3, .8, 2],
        indicate: [1.5, 1.16, 2],
        emphasize: [1.3, 1.1, 2],
        gather: [1.2, .95, 2.1],
        invite: [2.1, .6, 1.2],
      },
    } satisfies HandPose,
    lighting: {
      exposure: 1.08, sky: 0xffeee4, ground: 0xcebaa8, hemisphere: 1.38,
      key: { color: 0xffefe7, power: 1.46 }, fill: { color: 0xfff0e5, power: 1.57 },
      rim: { color: 0xf6f1f0, power: .70 },
    },
    modelUrl: '/models/professor-su-hands-20261203.glb?v=reference-1',
    fallbackUrl: '/professor-su-hands-20261203-fallback.png',
    sourceUrl: '/models/PROFESSOR_SU_NOTICE.md',
  },
} as const;
export type ProfessorId = keyof typeof PROFESSORS;
export type CharacterConfig = typeof PROFESSORS[ProfessorId];
export type CharacterExpression = 'neutral' | 'blink' | 'mouthOpen';
export type CharacterLoadPhase = 'loading' | 'preparing' | 'ready' | 'error';

