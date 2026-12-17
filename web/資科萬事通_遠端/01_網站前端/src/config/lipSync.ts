/** Vowel articulation and mandibular aperture are independent controls. */
export const LIP_SYNC = {
 transitionBeforeSeconds: .030, transitionAfterSeconds: .040, closureEdgeSeconds: .012,
 maxTotalWeight: .92, jawMorph: 'jawOpen', maxJawWeight: .68, relaxMorph: 'mouthRelax', maxRelaxWeight: .72,
 morphs: { A: 'viseme_A', I: 'viseme_I', U: 'viseme_U', E: 'viseme_E', O: 'viseme_O' },
} as const;
export type MouthPose = Partial<Record<keyof typeof LIP_SYNC.morphs, number>> & { jaw?: number; relax?: number };
export const MOUTH_POSES: Readonly<Record<number, MouthPose>> = {
 0: {}, 1: { A: .54, relax: .72, jaw: 0.38 }, 2: { A: .78, relax: .72, jaw: 0.58 }, 3: { O: .70, relax: .72, jaw: 0.43 }, 4: { E: .78, relax: .72, jaw: 0.40 },
 5: { U: .44, relax: .72, jaw: 0.22 }, 6: { I: .84, relax: .72, jaw: 0.18 }, 7: { U: .86, relax: .72, jaw: 0.22 }, 8: { O: .86, relax: .72, jaw: 0.45 },
 9: { A: .68, relax: .72, jaw: 0.48 }, 10: { O: .68, relax: .72, jaw: 0.40 }, 11: { A: .70, relax: .72, jaw: 0.48 }, 12: { A: .35, relax: .72, jaw: 0.25 },
 13: { U: .38, relax: .72, jaw: 0.20 }, 14: { E: .32, relax: .72, jaw: 0.18 }, 15: { I: .26, relax: .72, jaw: 0.09 }, 16: { U: .40, relax: .72, jaw: 0.15 },
 17: { E: .25, relax: .72, jaw: 0.12 }, 18: { I: .20, relax: .72, jaw: 0.07 }, 19: { E: .25, relax: .72, jaw: 0.14 }, 20: { A: .35, relax: .72, jaw: 0.25 }, 21: {},
};
export const MOUTH_PREVIEWS = [
 { id: 0, label: '閉口／休息' }, { id: 2, label: 'A／啊' }, { id: 6, label: 'I／衣' },
 { id: 7, label: 'U／烏' }, { id: 4, label: 'E／欸' }, { id: 8, label: 'O／喔' },
 { id: 21, label: '爸、媽／閉唇' },
] as const;
