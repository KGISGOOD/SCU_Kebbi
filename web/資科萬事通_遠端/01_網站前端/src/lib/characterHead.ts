import type * as THREE from 'three';

export type HeadControl = { bone: THREE.Object3D; rest: THREE.Quaternion };

function isHead(object: THREE.Object3D) {
  return /^(CC_Base_Head|mixamorig:?Head)$/.test(object.name.replace(/_\d+$/, ''));
}

/** 只控制同名頭部關節鏈的最上層；子層蒙皮節點必須保持原始相對旋轉。 */
export function bindHeadControls(root: THREE.Object3D): HeadControl[] {
  const controls: HeadControl[] = [];
  root.traverse((object) => {
    if (!isHead(object)) return;
    for (let ancestor = object.parent; ancestor; ancestor = ancestor.parent) {
      if (isHead(ancestor)) return;
    }
    controls.push({ bone: object, rest: object.quaternion.clone() });
  });
  return controls;
}
