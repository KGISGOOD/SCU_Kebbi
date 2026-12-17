import * as THREE from 'three';
import type { HandPose } from '@/src/config/character';
import { setStandingPose } from './characterPose';
import { createGesturePlan, createGesturePreview, sampleGesture, type GestureCue } from './characterChoreography';
import { GESTURE_SETTINGS, GESTURE_STYLES, getGestureRates, type GestureSpeed, type GestureStyle } from '@/src/config/gestures';
import type { getSpeechTimeline } from '@/src/services/speechPlayback';

type ArmBinding = { bone: THREE.Object3D; clasped: THREE.Quaternion; poses: Record<GestureStyle, THREE.Quaternion>; palm: boolean };

/** One owner for common arm/wrist/finger joints; all poses use the same real rig. */
export function bindSpeakingGestures(root: THREE.Object3D, handPose?: HandPose) {
  const bones: THREE.Object3D[] = [], seen = new Set<string>();
  root.traverse(object => {
    const name = object.name.replace(/_\d+$/, '');
    const mixamo = /^mixamorig:?(Left|Right)(Shoulder|Arm|ForeArm|Hand(?:Index[1-4]|Thumb[1-4])?)$/.test(name);
    if (name.endsWith('Shoulder') && !handPose?.shoulderForward) return;
    if ((!mixamo && !/^CC_Base_[LR]_(Upperarm|Forearm|Hand|(?:Index|Mid|Ring|Pinky|Thumb)[123])$/.test(name)) || seen.has(name)) return;
    seen.add(name); object.quaternion.normalize(); bones.push(object);
  });
  const original = bones.map(bone => bone.quaternion.clone());
  const poseMap = new Map<string, THREE.Quaternion[]>();
  for (const style of ['clasped', ...GESTURE_STYLES.map(item => item.id)] as const) {
    bones.forEach((bone, i) => bone.quaternion.copy(original[i]));
    root.updateMatrixWorld(true); setStandingPose(root, style, handPose);
    poseMap.set(style, bones.map(bone => bone.quaternion.clone()));
  }
  const bindings: ArmBinding[] = bones.map((bone, i) => ({ bone, clasped: poseMap.get('clasped')![i],
    poses: Object.fromEntries(GESTURE_STYLES.map(style => [style.id, poseMap.get(style.id)![i]])) as Record<GestureStyle, THREE.Quaternion>,
    palm: /Hand|Index|Thumb|_(?:Mid|Ring|Pinky)[123](?:_\d+)?$/.test(bone.name) }));
  bindings.forEach(binding => binding.bone.quaternion.copy(binding.clasped));
  root.updateMatrixWorld(true);
  root.traverse(object => { if (object instanceof THREE.SkinnedMesh) { object.skeleton.update(); object.computeBoundingBox(); } });

  let elapsed = 0, wasSpeaking = false, wasPreview = false, releaseTime = 1;
  let owner: ReturnType<typeof getSpeechTimeline>, plannedDuration = -1, plan: GestureCue[] = [];
  let previewStyle: GestureStyle | 'auto' = 'auto', previewPlan = createGesturePreview();
  const releasedFrom = bindings.map(binding => binding.clasped.clone());
  const target = new THREE.Quaternion(), openTarget = new THREE.Quaternion();
  const fallback: GestureCue[] = [{ start: 0.2, end: 4, style: 'explain', amplitude: 0.6, phrase: 0 }];
  return {
    jointCount: bindings.length,
    update(delta: number, input: { speaking: boolean; paused: boolean; reducedMotion: boolean; preview: boolean;
      speed?: GestureSpeed; previewStyle?: GestureStyle | 'auto'; timeline?: ReturnType<typeof getSpeechTimeline> }) {
      const { speaking, reducedMotion } = input;
      const speed = input.speed ?? GESTURE_SETTINGS.defaultSpeed, rates = getGestureRates(speed);
      if (input.paused && !reducedMotion) return { changing: false, previewEnded: false, phase: 'paused', nod: 0, accent: 0, attention: 0, side: 0,
        weight: 0, palmWeight: 0, phrase: -1, planCount: plan.length, settled: false, style: 'none', speed };
      const nextPreviewStyle = input.previewStyle ?? 'auto';
      if (previewStyle !== nextPreviewStyle) { previewStyle = nextPreviewStyle; previewPlan = createGesturePreview(previewStyle); elapsed = 0; }
      if (speaking && (!wasSpeaking || input.preview !== wasPreview)) elapsed = 0;
      if (!speaking && wasSpeaking) {
        releaseTime = 0; bindings.forEach((binding, i) => releasedFrom[i].copy(binding.bone.quaternion));
      }
      if (!speaking) releaseTime += delta;
      if (speaking && !reducedMotion) elapsed += delta;
      wasSpeaking = speaking; wasPreview = input.preview;
      const rawDuration = input.timeline?.getDuration() ?? 0;
      const duration = Number.isFinite(rawDuration) ? rawDuration : 0;
      if (owner !== input.timeline || duration !== plannedDuration) {
        owner = input.timeline; plannedDuration = duration;
        plan = owner ? createGesturePlan(owner.phrases, duration) : [];
        // Short replies can have audio but no phrase long enough for a planned gesture.
        if (owner && !plan.length && duration >= 1.5) {
          plan = [{ ...fallback[0], end: Math.min(duration, fallback[0].end) }];
        }
      }
      const sample = speaking && !reducedMotion
        ? sampleGesture(input.preview ? previewPlan : owner ? plan : fallback, input.preview || !owner ? elapsed : owner.getTime(), speed)
        : sampleGesture([], 0, speed);
      let phase = sample.phase, changing = false, maxError = 0;
      for (const [i, binding] of bindings.entries()) {
        openTarget.copy(binding.poses[sample.style]);
        if (sample.style === 'gather') openTarget.copy(binding.poses.explain).slerp(binding.poses.gather, sample.gather);
        const weight = binding.palm ? sample.palmWeight : sample.weight;
        target.copy(binding.clasped).slerp(openTarget, weight);
        if (!speaking && !reducedMotion) {
          const returnSeconds = GESTURE_SETTINGS.cancelReturnSeconds / rates.returning;
          if (releaseTime < returnSeconds) target.copy(releasedFrom[i]).slerp(binding.clasped, THREE.MathUtils.smootherstep(releaseTime, 0, returnSeconds));
        }
        const angle = binding.bone.quaternion.angleTo(target);
        const rate = phase === 'returning' || !speaking ? rates.returning : binding.palm ? rates.palm : rates.arm;
        const blend = 1 - Math.exp(-Math.max(0, delta) * 10 * rate);
        if (reducedMotion) {
          binding.bone.quaternion.copy(target); changing ||= angle > 1e-6;
        } else if (angle > 0.0001) {
          binding.bone.quaternion.rotateTowards(target, Math.min(angle * blend, Math.max(0, delta) * GESTURE_SETTINGS.baseAngularSpeed * rate, 0.12)).normalize();
          changing = true;
        }
        maxError = Math.max(maxError, binding.bone.quaternion.angleTo(target));
      }
      if (!speaking && changing && !reducedMotion) phase = 'returning';
      const previewEnded = input.preview && elapsed >= previewPlan[previewPlan.length - 1].end;
      return { changing, phase, previewEnded, nod: sample.nod, accent: sample.accent, attention: sample.attention, side: sample.side,
        weight: sample.weight, palmWeight: sample.palmWeight, phrase: sample.phrase,
        planCount: input.preview ? previewPlan.length : plan.length,
        settled: sample.weight > 0.5 && maxError < 0.18, style: sample.style, speed };
    },
  };
}
