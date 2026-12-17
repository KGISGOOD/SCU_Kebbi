import * as THREE from 'three';
import { LIP_SYNC, MOUTH_POSES, type MouthPose } from '@/src/config/lipSync';
import type { VisemeCue } from '@/src/services/speechPlayback';
const vowels = Object.keys(LIP_SYNC.morphs) as (keyof typeof LIP_SYNC.morphs)[];
const controls: (keyof MouthPose)[] = [...vowels, 'jaw', 'relax'];
const closed = (id: number) => id === 0 || id === 21;
function mix(a: MouthPose, b: MouthPose, t: number): MouthPose {
 return Object.fromEntries(controls.map(key => [key, (a[key] ?? 0) * (1 - t) + (b[key] ?? 0) * t]));
}
function poseAt(cues: readonly VisemeCue[], index: number, time: number): MouthPose {
 const cue = cues[index]; if (!cue) return {};
 const base = MOUTH_POSES[cue.id] ?? {}, next = cues[index + 1];
 const ending = cue.id === 9 ? MOUTH_POSES[7] : cue.id === 10 || cue.id === 11 ? MOUTH_POSES[6] : undefined;
 if (!ending || !next || next.time <= cue.time) return base;
 return mix(base, ending, THREE.MathUtils.smoothstep((time - cue.time) / (next.time - cue.time), .18, .80));
}
/** A boundary has one continuous transition shared by both adjacent cue intervals.
 * Its short absolute-time window cannot drift with frame rate, seeking or pausing. */
function boundaryWindow(cues: readonly VisemeCue[], index: number) {
 const at = cues[index].time, previous = cues[index - 1], next = cues[index + 1];
 const before = previous ? Math.min(closed(previous.id) ? LIP_SYNC.closureEdgeSeconds : LIP_SYNC.transitionBeforeSeconds,
   Math.max(0, at - previous.time) * .35) : 0;
 const after = Math.min(closed(cues[index].id) ? LIP_SYNC.closureEdgeSeconds : LIP_SYNC.transitionAfterSeconds,
   next ? Math.max(0, next.time - at) * .35 : LIP_SYNC.transitionAfterSeconds);
 return { at, before, after };
}
function atBoundary(cues: readonly VisemeCue[], index: number, time: number) {
 const w = boundaryWindow(cues, index), span = w.before + w.after;
 const blend = span > 0 ? THREE.MathUtils.smoothstep(time, w.at - w.before, w.at + w.after) : 1;
 return mix(poseAt(cues, index - 1, w.at - w.before), poseAt(cues, index, w.at + w.after), blend);
}
function sampleArticulation(cues: readonly VisemeCue[], time: number): { id: number; pose: MouthPose } {
 if (!Number.isFinite(time) || !cues.length || time < cues[0].time) return { id: 0, pose: {} };
 let low = 0, high = cues.length;
 while (low < high) { const mid = (low + high) >>> 1; if (cues[mid].time <= time) low = mid + 1; else high = mid; }
 const index = low - 1, current = cues[index], next = cues[index + 1];
 const entry = boundaryWindow(cues, index);
 let pose: MouthPose;
 if (time < entry.at + entry.after) pose = atBoundary(cues, index, time);
 else if (next && time >= next.time - boundaryWindow(cues, index + 1).before) pose = atBoundary(cues, index + 1, time);
 else pose = poseAt(cues, index, time);
 return { id: current.id, pose };
}
/** Symmetric audio-time filtering anticipates articulation without a new clock.
 * Lips retain quicker detail; the mandible follows a broader, smoother trajectory.
 * A separate continuous envelope guarantees true bilabial closure at its centre. */
const lipKernel = [1, 3, 6, 8, 6, 3, 1];
const jawKernel = [1, 4, 7, 10, 12, 14, 12, 10, 7, 4, 1];
function filteredPose(cues: readonly VisemeCue[], time: number, weights: readonly number[], step: number) {
 const result: MouthPose = {}; const denominator = weights.reduce((a, b) => a + b, 0);
 weights.forEach((weight, i) => {
  const pose = sampleArticulation(cues, time + (i - (weights.length - 1) / 2) * step).pose;
  for (const key of controls) result[key] = (result[key] ?? 0) + (pose[key] ?? 0) * weight / denominator;
 });
 return result;
}
export function sampleMouthPose(cues: readonly VisemeCue[], time: number): { id: number; pose: MouthPose } {
 const current = sampleArticulation(cues, time);
 if (!Number.isFinite(time) || !cues.length || time < cues[0].time) return current;
 const pose = filteredPose(cues, time, lipKernel, .020);
 pose.jaw = filteredPose(cues, time, jawKernel, .020).jaw;
 let low = 0, high = cues.length;
 while (low < high) { const mid = (low + high) >>> 1; if (cues[mid].time <= time) low = mid + 1; else high = mid; }
 const index = low - 1;
 let closure = 1, relaxed = 0;
 let first = index, last = index + 1;
 while (first > 0 && cues[first].time > time - .24) first--;
 while (last < cues.length && cues[last].time < time + .04) last++;
 for (let i = first; i < last; i++) {
  const cue = cues[i], end = cues[i + 1]?.time ?? cue.time + .25;
  const duration = Math.max(0, end - cue.time);
  if (!closed(cue.id)) {
   const entering = THREE.MathUtils.smoothstep(time, cue.time - .035, cue.time + .10);
   const leaving = 1 - THREE.MathUtils.smoothstep(time, end + .08, end + .22);
   relaxed = Math.max(relaxed, entering * leaving);
  }
  if (cue.id === 21 && duration > 0) {
   const edge = Math.min(.025, duration * .22);
   const entering = THREE.MathUtils.smoothstep(time, cue.time - .024, cue.time + edge);
   const leaving = 1 - THREE.MathUtils.smoothstep(time, end - edge, end + .032);
   closure = Math.min(closure, 1 - entering * leaving);
  }
 }
 for (const key of [...vowels, 'jaw'] as const) pose[key] = (pose[key] ?? 0) * closure;
 pose.relax = relaxed * LIP_SYNC.maxRelaxWeight;
 return { id: current.id, pose };
}
export function bindLipSync(root: THREE.Object3D) {
 const bindings: { values: number[]; index: number; key: keyof MouthPose }[] = []; const found = new Set<string>();
 const relaxBindings: { values: number[]; index: number }[] = [];
 const jawBindings: { values: number[]; index: number }[] = [];
 root.traverse(object => {
  if (!(object instanceof THREE.Mesh) || !object.morphTargetDictionary || !object.morphTargetInfluences) return;
  const relaxIndex = object.morphTargetDictionary[LIP_SYNC.relaxMorph];
  if (relaxIndex !== undefined) relaxBindings.push({ values: object.morphTargetInfluences, index: relaxIndex });
  const jawIndex = object.morphTargetDictionary[LIP_SYNC.jawMorph];
  if (jawIndex !== undefined) jawBindings.push({ values: object.morphTargetInfluences, index: jawIndex });
  for (const [key, name] of Object.entries(LIP_SYNC.morphs)) {
   const index = object.morphTargetDictionary[name]; if (index === undefined) continue;
   bindings.push({ values: object.morphTargetInfluences, index, key: key as keyof MouthPose }); found.add(key);
  }
 });
 return { morphCount: found.size, hasJawOpen: jawBindings.length > 0, hasRelax: relaxBindings.length > 0,
  update(_delta: number, input: { playing: boolean; cues?: readonly VisemeCue[]; time?: number; previewId?: number | null; manualOpen?: boolean }) {
   const preview = input.previewId ?? (input.manualOpen ? 2 : 0);
   const source = input.playing && input.cues?.length ? sampleMouthPose(input.cues, input.time ?? 0)
    : { id: preview, pose: MOUTH_POSES[preview] ?? {} };
   const total = Math.max(1, vowels.reduce((sum, key) => sum + Math.max(0, source.pose[key] ?? 0), 0) / LIP_SYNC.maxTotalWeight);
   let changing = false, maxWeight = 0;
   for (const binding of bindings) {
    const value = THREE.MathUtils.clamp(source.pose[binding.key] ?? 0, 0, 1) / total;
    changing ||= Math.abs(binding.values[binding.index] - value) > 1e-7;
    binding.values[binding.index] = value; maxWeight = Math.max(maxWeight, value);
   }
   const opening = THREE.MathUtils.clamp(source.pose.jaw ?? 0, 0, LIP_SYNC.maxJawWeight);
   for (const binding of jawBindings) {
    changing ||= Math.abs(binding.values[binding.index] - opening) > 1e-7;
    binding.values[binding.index] = opening;
   }
   const relax = THREE.MathUtils.clamp(source.pose.relax ?? 0, 0, LIP_SYNC.maxRelaxWeight);
   for (const binding of relaxBindings) {
    changing ||= Math.abs(binding.values[binding.index] - relax) > 1e-7;
    binding.values[binding.index] = relax;
   }
   const pose = Object.fromEntries(vowels.map(key => [key, (source.pose[key] ?? 0) / total]));
   return { changing, id: source.id, jaw: 0, opening, relax, maxWeight, pose }; 
  },
 };
}
