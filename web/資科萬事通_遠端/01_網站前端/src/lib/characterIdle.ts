import * as THREE from 'three';
import { PROFESSORS, type CharacterConfig } from '@/src/config/character';

type IdleInput = { idle: boolean; breathing?: boolean; listening?: boolean; reducedMotion: boolean; manualBlink: boolean };

/** Timed only by visible render frames: no background timers or wall-clock jumps. */
export function createIdleSignals(random: () => number = Math.random, idle: CharacterConfig['idle'] = PROFESSORS.chi.idle) {
  const between = (min: number, max: number) => min + random() * (max - min);
  let time = 0, idleWeight = 0, breathWeight = 0;
  let nextBlink = between(2.4, 4.1), blinkStart = -Infinity, blinkCount = 0;
  let smileStart = between(1.2, 2.2), smileDuration = between(4.5, 6);
  let breathPhase = 0, breathDuration = between(4.8, 6.2);
  let doublePending = false, leftDelay = 0, rightDelay = 0;
  const eyelid = (t: number) => t < 0 ? 0 : t < 0.045 ? THREE.MathUtils.smoothstep(t, 0, 0.045)
    : t < 0.09 ? 1 : t < 0.23 ? 1 - THREE.MathUtils.smoothstep(t, 0.09, 0.23) : 0;
  return {
    update(delta: number, input: IdleInput) {
      const dt = Math.max(0, Math.min(delta, 0.1)); time += dt;
      idleWeight = THREE.MathUtils.lerp(idleWeight, input.idle ? 1 : 0, 1 - Math.exp(-dt * 4));
      breathWeight = THREE.MathUtils.lerp(breathWeight, (input.breathing ?? input.idle) ? 1 : 0, 1 - Math.exp(-dt * 2));
      if (input.manualBlink) {
        blinkStart = -Infinity; doublePending = false; nextBlink = time + between(3.2, 6.8);
      } else if (time >= nextBlink) {
        blinkCount += 1; blinkStart = time;
        const second = doublePending; doublePending = !second && !input.listening && random() < 0.10;
        nextBlink = doublePending ? time + between(0.38, 0.46) : time + 0.24 + between(input.listening ? 4 : 3.2, input.listening ? 7.5 : 6.8);
        leftDelay = random() < 0.5 ? between(0.004, 0.012) : 0;
        rightDelay = leftDelay ? 0 : between(0.004, 0.012);
      }
      const blinkTime = time - blinkStart;
      const blinkL = eyelid(blinkTime - leftDelay), blinkR = eyelid(blinkTime - rightDelay);
      const blink = Math.max(blinkL, blinkR);

      if (time > smileStart + smileDuration) {
        smileStart = time + between(5, 11); smileDuration = between(4.5, 6);
      }
      const smileProgress = (time - smileStart) / smileDuration;
      const softening = smileProgress >= 0 && smileProgress <= 1 ? 0.5 - 0.5 * Math.cos(smileProgress * Math.PI * 2) : 0;
      const smile = idle.smileBase + (input.reducedMotion ? 0 : idleWeight * idle.smileExtra * softening);

      breathPhase += dt / breathDuration * Math.PI * 2;
      if (breathPhase >= Math.PI * 2) { breathPhase -= Math.PI * 2; breathDuration = between(4.8, 6.2); }
      const breath = input.reducedMotion ? 0 : breathWeight * (0.5 - 0.5 * Math.cos(breathPhase));
      return { blink, blinkL, blinkR, blinkCount, smile, breath };
    },
  };
}

/** Drive only the common chest parent, so skin, shirt, shoulders and hands move together. */
export function bindIdleMotion(root: THREE.Object3D, random?: () => number, idle: CharacterConfig['idle'] = PROFESSORS.chi.idle) {
  const signals = createIdleSignals(random, idle);
  const chest = root.getObjectByName(idle.chestBone);
  const restPosition = chest?.position.clone(), restRotation = chest?.quaternion.clone();
  root.updateMatrixWorld(true);
  const rise = new THREE.Vector3();
  const axis = new THREE.Vector3(1, 0, 0);
  if (chest?.parent) {
    // This asset's armature scale is about 0.01: convert a world-space millimetre
    // displacement through the full inverse matrix rather than guessing local units.
    const inverseParent = chest.parent.matrixWorld.clone().invert();
    const world = chest.getWorldPosition(new THREE.Vector3());
    rise.copy(world).add(new THREE.Vector3(0, idle.maxBreathRise, 0)).applyMatrix4(inverseParent)
      .sub(world.applyMatrix4(inverseParent));
    axis.applyQuaternion(chest.getWorldQuaternion(new THREE.Quaternion()).invert()).normalize();
  }
  const position = new THREE.Vector3(), rotation = new THREE.Quaternion(), offset = new THREE.Quaternion();
  return {
    chestDriverCount: chest ? 1 : 0,
    update(delta: number, input: IdleInput) {
      const pose = signals.update(delta, input);
      let changing = false;
      if (chest && restPosition && restRotation) {
        position.copy(restPosition).addScaledVector(rise, pose.breath);
        offset.setFromAxisAngle(axis, idle.maxChestTilt * pose.breath);
        rotation.copy(restRotation).multiply(offset);
        changing = chest.position.distanceToSquared(position) > 1e-14 || chest.quaternion.angleTo(rotation) > 1e-7;
        chest.position.copy(position); chest.quaternion.copy(rotation);
      }
      return { ...pose, changing };
    },
  };
}
