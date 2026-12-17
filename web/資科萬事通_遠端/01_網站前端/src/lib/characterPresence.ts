import * as THREE from 'three';
import { bindHeadControls } from './characterHead';
import type { AvatarState } from '@/src/types/assistant';

type Input = { state: AvatarState; speaking: boolean; reducedMotion: boolean; pointerX: number; pointerY: number; nod: number; accent: number; gestureSide?: number; gestureAttention?: number };
export function createPresenceSignals(random: () => number = Math.random) {
  const between = (a: number, b: number) => a + random() * (b - a);
  let time = 0, nextGlance = between(6, 12), glanceStart = -10, glanceDuration = 1.6;
  let glanceYaw = 0, glancePitch = 0, nextBalance = 0, balanceYaw = 0, balancePitch = 0, balanceRoll = 0;
  let nextBrow = between(7, 13), browStart = -10;
  return {
    update(delta: number, input: Input) {
      const dt = THREE.MathUtils.clamp(delta, 0, 0.1); time += dt;
      if (time >= nextGlance) {
        glanceStart = time; glanceDuration = between(1.3, 2.0);
        glanceYaw = between(-0.032, 0.032); glancePitch = between(-0.012, 0.012);
        nextGlance = time + glanceDuration + between(7, 14);
      }
      if (time >= nextBalance) {
        balancePitch = between(-0.007, 0.007); balanceYaw = between(-0.008, 0.008); balanceRoll = between(-0.006, 0.006);
        nextBalance = time + between(4.5, 8.5);
      }
      if (time >= nextBrow) { browStart = time; nextBrow = time + between(9, 17); }
      const progress = (time - glanceStart) / glanceDuration;
      const glance = progress >= 0 && progress <= 1 ? Math.sin(progress * Math.PI) ** 2 : 0;
      const focus = input.state === 'listening' ? 0.08 : input.speaking ? 0.6 : 1;
      const browProgress = (time - browStart) / 1.9;
      const brow = browProgress >= 0 && browProgress <= 1 ? Math.sin(browProgress * Math.PI) ** 2 * 0.045 : 0;
      const motion = input.reducedMotion ? 0 : 1;
      const handAttention = (input.gestureSide ?? 0) * (input.gestureAttention ?? 0) * focus;
      return {
        headPitch: motion * (balancePitch * focus + input.pointerY * 0.018 + input.nod),
        headYaw: motion * (balanceYaw * focus + input.pointerX * 0.035 + handAttention * 0.004),
        headRoll: motion * (balanceRoll * focus + (input.state === 'listening' ? 0.012 : input.state === 'thinking' ? -0.014 : 0)),
        gazeYaw: motion * (glanceYaw * glance * focus + input.pointerX * (input.state === 'listening' ? 0.009 : 0.022) + handAttention * 0.018),
        gazePitch: motion * glancePitch * glance * focus,
        brow: motion * (brow * (input.state === 'listening' ? 0.25 : 1) + input.accent * 0.045),
      };
    },
  };
}

/** World axes are converted into each joint's rest frame. Both eyes get the same
 * rotation, so they stay parallel; only the common head parent is animated. */
export function bindPresence(root: THREE.Object3D, random?: () => number, neutralPitch = 0) {
  root.updateMatrixWorld(true);
  const heads = bindHeadControls(root);
  const eyes = ['CC_Base_L_Eye', 'CC_Base_R_Eye'].map(name => root.getObjectByName(name)).filter((bone): bone is THREE.Object3D => Boolean(bone));
  const bind = (bone: THREE.Object3D) => {
    const inverse = bone.getWorldQuaternion(new THREE.Quaternion()).invert();
    return { bone, rest: bone.quaternion.clone(), x: new THREE.Vector3(1, 0, 0).applyQuaternion(inverse),
      y: new THREE.Vector3(0, 1, 0).applyQuaternion(inverse), z: new THREE.Vector3(0, 0, 1).applyQuaternion(inverse) };
  };
  const headBindings = heads.map(({bone}) => bind(bone)), eyeBindings = eyes.map(bind);
  const signals = createPresenceSignals(random);
  const target = new THREE.Quaternion(), offset = new THREE.Quaternion();
  for (const { bone, rest, x } of headBindings) {
    bone.quaternion.copy(rest).multiply(offset.setFromAxisAngle(x, neutralPitch));
  }
  let browWeight = 0;
  return {
    heads, eyeCount: eyes.length,
    update(delta: number, input: Input) {
      const pose = signals.update(delta, input);
      const headPitch = pose.headPitch + neutralPitch;
      let changing = false;
      const apply = (binding: ReturnType<typeof bind>, pitch: number, yaw: number, roll: number, speed: number) => {
        target.copy(binding.rest).multiply(offset.setFromAxisAngle(binding.x, pitch))
          .multiply(offset.setFromAxisAngle(binding.y, yaw)).multiply(offset.setFromAxisAngle(binding.z, roll));
        const angle = binding.bone.quaternion.angleTo(target);
        if (angle > 1e-6) { binding.bone.quaternion.slerp(target, input.reducedMotion ? 1 : 1 - Math.exp(-delta * speed)); changing = true; }
      };
      for (const binding of headBindings) apply(binding, headPitch, pose.headYaw, pose.headRoll, 2.8);
      for (const binding of eyeBindings) apply(binding, pose.gazePitch, pose.gazeYaw, 0, 8);
      const nextBrow = THREE.MathUtils.lerp(browWeight, pose.brow, 1 - Math.exp(-delta * 5));
      changing ||= Math.abs(nextBrow - browWeight) > 1e-5; browWeight = nextBrow;
      return { changing, brow: browWeight, gazeYaw: pose.gazeYaw, headPitch };
    },
  };
}
