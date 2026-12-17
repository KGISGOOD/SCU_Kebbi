import * as THREE from 'three';
import { setProfessorStandingPose } from './professorRig';
import type { HandPose } from '@/src/config/character';
import type { GestureStyle } from '@/src/config/gestures';

type ArmPose = { wrist: readonly [number, number, number]; palmUp: number;
  fingers: readonly [number, number, number]; curl: readonly [number, number, number]; indexCurl?: readonly [number, number, number] };
const explain: ArmPose = { wrist: [0.76, 0.52, 1.04], palmUp: 1, fingers: [0.28, -0.06, 0.96], curl: [0.12, 0.28, 0.18] };
const both: ArmPose = { wrist: [0.64, 0.32, 1.01], palmUp: 1, fingers: [0.24, -0.05, 0.97], curl: [0.13, 0.28, 0.18] };
const poses: Record<GestureStyle, Partial<Record<'L' | 'R', ArmPose>>> = {
  explain: { L: explain },
  openBoth: { L: both, R: both },
  indicate: { L: { wrist: [0.88, 0.58, 0.98], palmUp: 0.82, fingers: [0.34, 0.10, 0.94],
    curl: [0.16, 0.34, 0.22], indexCurl: [0.06, 0.14, 0.10] } },
  emphasize: { L: { wrist: [0.60, 0.46, 0.98], palmUp: 0.90, fingers: [0.20, -0.04, 0.98], curl: [0.14, 0.30, 0.18] } },
  gather: { L: { wrist: [0.48, 0.51, 0.91], palmUp: 0.28, fingers: [0.10, 0.90, 0.43], curl: [0.18, 0.36, 0.22] } },
  invite: { R: { wrist: [0.72, 0.41, 1.02], palmUp: 1, fingers: [0.22, -0.06, 0.98], curl: [0.12, 0.26, 0.17] } },
};

function baseName(name: string) { return name.replace(/_\d+$/, ''); }

/** 控制真正的關節父節點；同名的蒙皮副本會跟隨，不能再轉一次。 */
function joint(root: THREE.Object3D, name: string) {
  let result: THREE.Object3D | undefined;
  root.traverse((object) => { if (!result && baseName(object.name) === name) result = object; });
  return result;
}

function setWorldRotation(root: THREE.Object3D, bone: THREE.Object3D, rotation: THREE.Quaternion) {
  if (!bone.parent) return;
  bone.quaternion.copy(bone.parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(rotation));
  root.updateMatrixWorld(true);
}

function aimAt(root: THREE.Object3D, bone: THREE.Object3D, child: THREE.Object3D, target: THREE.Vector3) {
  const origin = bone.getWorldPosition(new THREE.Vector3());
  const current = child.getWorldPosition(new THREE.Vector3()).sub(origin).normalize();
  const desired = target.clone().sub(origin).normalize();
  const rotation = new THREE.Quaternion().setFromUnitVectors(current, desired)
    .multiply(bone.getWorldQuaternion(new THREE.Quaternion()));
  setWorldRotation(root, bone, rotation);
}

/** 腹前輕交握：依實際肢段長度解雙節手臂，保留原模型與蒙皮。 */
export function setStandingPose(root: THREE.Object3D, style: GestureStyle | 'clasped' | 'softBeat' = 'clasped', handPose?: HandPose) {
  if (setProfessorStandingPose(root, style, handPose)) return;
  root.updateMatrixWorld(true);
  const waist = joint(root, 'CC_Base_Waist');
  if (!waist) return;
  const center = waist.getWorldPosition(new THREE.Vector3());

  for (const side of ['L', 'R'] as const) {
    const sign = side === 'L' ? 1 : -1;
    const prefix = `CC_Base_${side}_`;
    const shoulder = joint(root, prefix + 'Upperarm');
    const elbow = joint(root, prefix + 'Forearm');
    const hand = joint(root, prefix + 'Hand');
    if (!shoulder || !elbow || !hand) continue;
    const shoulderPoint = shoulder.getWorldPosition(new THREE.Vector3());
    const elbowPoint = elbow.getWorldPosition(new THREE.Vector3());
    const wristPoint = hand.getWorldPosition(new THREE.Vector3());
    const upperLength = shoulderPoint.distanceTo(elbowPoint);
    const lowerLength = elbowPoint.distanceTo(wristPoint);

    // 雙腕在腹部前，稍微錯開深度與高度，避免兩個手掌佔據同一平面。
    const pose = style === 'clasped' ? undefined : poses[style === 'softBeat' ? 'emphasize' : style][side];
    const wrist = new THREE.Vector3(center.x + sign * upperLength * (pose?.wrist[0] ?? 0.34),
      center.y + upperLength * (pose?.wrist[1] ?? (side === 'L' ? 0.085 : 0.05)),
      center.z + upperLength * (pose?.wrist[2] ?? (side === 'L' ? 0.75 : 0.64)));
    const direction = wrist.clone().sub(shoulderPoint);
    const distance = THREE.MathUtils.clamp(direction.length(), Math.abs(upperLength - lowerLength) + 0.001,
      (upperLength + lowerLength) * 0.98);
    direction.normalize();
    wrist.copy(shoulderPoint).addScaledVector(direction, distance);
    const along = (upperLength ** 2 - lowerLength ** 2 + distance ** 2) / (2 * distance);
    const radius = Math.sqrt(Math.max(0, upperLength ** 2 - along ** 2));
    const pole = new THREE.Vector3(sign * 0.7, -0.9, 0.2);
    pole.addScaledVector(direction, -pole.dot(direction)).normalize();
    const elbowTarget = shoulderPoint.clone().addScaledVector(direction, along).addScaledVector(pole, radius);
    aimAt(root, shoulder, elbow, elbowTarget);
    aimAt(root, elbow, hand, wrist);

    // 手背朝外、手指朝中間下方，拇指自然位於上方。
    // Open palm points gently forward instead of sending the fingertips back
    // across the other hand. Align forearm and hand axes to keep the wrist soft.
    const x = pose ? new THREE.Vector3(0, sign * pose.palmUp, -sign * Math.sqrt(1 - pose.palmUp ** 2)) : new THREE.Vector3(0, 0, -sign);
    const y = pose ? new THREE.Vector3(sign * pose.fingers[0], pose.fingers[1], pose.fingers[2]) : new THREE.Vector3(-sign * 0.94, -0.34, 0);
    y.addScaledVector(x, -y.dot(x)).normalize();
    const z = new THREE.Vector3().crossVectors(x, y).normalize();
    // 先把整段前臂轉向手掌方向，衣袖與皮膚一起跟隨；避免只轉蒙皮扭轉骨。
    const forearmY = wrist.clone().sub(elbow.getWorldPosition(new THREE.Vector3())).normalize();
    const forearmX = x.clone().addScaledVector(forearmY, -x.dot(forearmY)).normalize();
    const forearmZ = new THREE.Vector3().crossVectors(forearmX, forearmY).normalize();
    setWorldRotation(root, elbow, new THREE.Quaternion().setFromRotationMatrix(
      new THREE.Matrix4().makeBasis(forearmX, forearmY, forearmZ)));
    setWorldRotation(root, hand, new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z)));
    for (const finger of ['Index', 'Mid', 'Ring', 'Pinky'] as const) {
      const curls = pose ? (finger === 'Index' && pose.indexCurl ? pose.indexCurl : pose.curl) : [0.22, 0.55, 0.3];
      for (const [index, angle] of curls.entries()) {
        const segment = index + 1;
        joint(root, prefix + finger + segment)?.quaternion.multiply(
          new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -sign * angle));
      }
    }
    for (const [segment, angle] of [[1, 0.08], [2, 0.16], [3, 0.12]] as const) {
      joint(root, prefix + 'Thumb' + segment)?.quaternion.multiply(
        new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -sign * angle));
    }
    root.updateMatrixWorld(true);
  }
  root.traverse((object) => {
    if (object instanceof THREE.SkinnedMesh) { object.skeleton.update(); object.computeBoundingBox(); }
  });
}
