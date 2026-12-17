import * as THREE from 'three';
import type { HandPose } from '@/src/config/character';
import type { GestureStyle } from '@/src/config/gestures';

const speakingWristOffsets = {
 explain: [.94, .95, 1.4],
 openBoth: [.93, .66, 1.25],
 indicate: [1.12, 1.12, 1.36],
 emphasize: [.7, 1.07, 1.36],
 gather: [.46, .7, 1.2],
 invite: [.94, .95, 1.4],
} satisfies HandPose['speaking'];

export function mixamoJoint(root: THREE.Object3D, part: string) {
 let found: THREE.Object3D | undefined;
 root.traverse(o => { if (o.name.replace(/[:._\s]/g, '') === 'mixamorig' + part) found ??= o; });
 return found;
}
function aim(root: THREE.Object3D, bone: THREE.Object3D, child: THREE.Object3D, target: THREE.Vector3) {
 if (!bone.parent) return;
 const origin = bone.getWorldPosition(new THREE.Vector3());
 const from = child.getWorldPosition(new THREE.Vector3()).sub(origin).normalize();
 const to = target.clone().sub(origin).normalize();
 const world = new THREE.Quaternion().setFromUnitVectors(from, to).multiply(bone.getWorldQuaternion(new THREE.Quaternion()));
 bone.quaternion.copy(bone.parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(world)).normalize();
 root.updateMatrixWorld(true);
}
/** Dimensionless two-bone IK, retaining this rig's own local bone axes and skinning. */
export function setProfessorStandingPose(root: THREE.Object3D, style: GestureStyle | 'clasped' | 'softBeat', handPose?: HandPose) {
 const hips = mixamoJoint(root, 'Hips'); if (!hips) return false;
 root.updateMatrixWorld(true);
 if (handPose?.shoulderForward) {
  for (const side of ['Left', 'Right'] as const) {
   const shoulder = mixamoJoint(root, side + 'Shoulder');
   const arm = mixamoJoint(root, side + 'Arm');
   if (!shoulder || !arm) continue;
   const origin = shoulder.getWorldPosition(new THREE.Vector3());
   const direction = arm.getWorldPosition(new THREE.Vector3()).sub(origin);
   direction.applyAxisAngle(new THREE.Vector3(0, 1, 0), side === 'Left' ? -handPose.shoulderForward : handPose.shoulderForward);
   aim(root, shoulder, arm, origin.add(direction));
  }
 }
 const waist = hips.getWorldPosition(new THREE.Vector3());
 const selected = style === 'softBeat' ? 'emphasize' : style;
 for (const side of ['Left', 'Right'] as const) {
  const arm = mixamoJoint(root, side + 'Arm'), fore = mixamoJoint(root, side + 'ForeArm'), hand = mixamoJoint(root, side + 'Hand');
  if (!arm || !fore || !hand) continue;
  const sign = side === 'Left' ? 1 : -1;
  const a = arm.getWorldPosition(new THREE.Vector3()), b = fore.getWorldPosition(new THREE.Vector3()), c = hand.getWorldPosition(new THREE.Vector3());
  const u = a.distanceTo(b), l = b.distanceTo(c);
  const active = selected !== 'clasped' && (selected === 'openBoth' || side === (selected === 'invite' ? 'Right' : 'Left'));
  const rest = active ? undefined : handPose?.rest[side];
  const factors = active ? handPose?.speaking[selected] ?? speakingWristOffsets[selected] : rest?.wrist ?? [.3, .22, .93];
  const wrist = new THREE.Vector3(waist.x + sign * u * factors[0], waist.y + u * factors[1], waist.z + u * factors[2]);
  const direction = wrist.clone().sub(a), distance = THREE.MathUtils.clamp(direction.length(), Math.abs(u-l)+.0001, (u+l)*.97);
  direction.normalize(); wrist.copy(a).addScaledVector(direction, distance);
  const along = (u*u-l*l+distance*distance)/(2*distance), radius = Math.sqrt(Math.max(0,u*u-along*along));
  const pole = new THREE.Vector3(sign*.7,-.9,.24);pole.addScaledVector(direction,-pole.dot(direction)).normalize();
  const elbow = a.clone().addScaledVector(direction,along).addScaledVector(pole,radius);
  aim(root,arm,fore,elbow);aim(root,fore,hand,wrist);
  const finger = mixamoJoint(root,side+'HandIndex1');
  if (finger) {
   const fingerDirection = new THREE.Vector3(
    active ? sign*.15 : -sign*.7,
    active ? .12 : rest?.fingerDirection[0] ?? -.3,
    active ? .95 : rest?.fingerDirection[1] ?? .6,
   );
   const fingertip = wrist.clone().addScaledVector(fingerDirection, l);
   aim(root,hand,finger,fingertip);
   const thumb = rest && mixamoJoint(root, side + 'HandThumb1');
   if (rest && thumb && hand.parent) {
    const forward = finger.getWorldPosition(new THREE.Vector3()).sub(wrist).normalize();
    const across = thumb.getWorldPosition(new THREE.Vector3()).sub(wrist);
    across.addScaledVector(forward, -across.dot(forward)).normalize();
    const roll = rest.thumbRoll;
    const thumbDirection = new THREE.Vector3(0, Math.cos(roll), Math.sin(roll));
    thumbDirection.addScaledVector(forward, -thumbDirection.dot(forward)).normalize();
    const rotation = new THREE.Quaternion().setFromUnitVectors(across, thumbDirection)
     .multiply(hand.getWorldQuaternion(new THREE.Quaternion()));
    hand.quaternion.copy(hand.parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(rotation)).normalize();
   }
  }
 }
 root.updateMatrixWorld(true);
 return true;
}
