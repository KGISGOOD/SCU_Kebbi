import { createProfessorDiagnostics } from './professorDiagnostics';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { PROFESSORS, type CharacterConfig, type CharacterExpression } from '@/src/config/character';
import { bindSpeakingGestures } from '@/src/lib/characterGestures';
import { bindIdleMotion } from '@/src/lib/characterIdle';
import { bindLipSync } from '@/src/lib/characterLipSync';
import { getSpeechPlayback, getSpeechTimeline } from '@/src/services/speechPlayback';
import { type HeadControl } from '@/src/lib/characterHead';
import { bindPresence } from '@/src/lib/characterPresence';
import type { AnswerGestures, GestureSpeed, GestureStyle } from '@/src/config/gestures';
import type { AvatarState } from '@/src/types/assistant';

type Options = {
  character: CharacterConfig;
  getState: () => AvatarState;
  getExpression: () => CharacterExpression;
  getGesturePreview?: () => boolean;
  getAnswerGestures?: () => AnswerGestures;
  onGesturePreviewEnd?: () => void;
  getGestureSpeed?: () => GestureSpeed;
  getGestureStyle?: () => GestureStyle | 'auto';
  getVisemePreview?: () => number | null;
  getCloseup?: () => boolean;
  onProgress: (percent: number | null) => void;
  onPreparing: () => void;
  onReady: () => void;
  onError: (message: string) => void;
};

type MorphControl = keyof CharacterConfig['expressions'];
type MorphBinding = { values: number[] } & Partial<Record<MorphControl, number>>;
const morphControls = Object.keys(PROFESSORS.chi.expressions) as MorphControl[];
const modelCache = new Map<string, ArrayBuffer>();

/** 釋放模型專屬資源；每個共享的 geometry、材質與貼圖只釋放一次。 */
function disposeModel(root: THREE.Object3D) {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    geometries.add(object.geometry);
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      materials.add(material);
      for (const value of Object.values(material)) if (value instanceof THREE.Texture) textures.add(value);
    }
  });
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) material.dispose();
  for (const texture of textures) {
    texture.dispose();
    const bitmap = texture.image as { close?: () => void } | undefined;
    bitmap?.close?.();
  }
}

async function fetchModel(url: string, signal: AbortSignal, onProgress: Options['onProgress']) {
  const cached = modelCache.get(url);
  if (cached) return cached;
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`模型下載失敗（${response.status}）。`);
  if (response.headers.get('content-type')?.includes('text/html')) throw new Error('暫時找不到人物模型，請重新載入。');
  const total = Number(response.headers.get('content-length')) || 0;
  if (!response.body) return response.arrayBuffer();
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let lastUpdate = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); loaded += value.byteLength;
    if (performance.now() - lastUpdate > 100) {
      onProgress(total ? Math.min(99, Math.round(loaded / total * 100)) : null);
      lastUpdate = performance.now();
    }
  }
  const result = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) { result.set(chunk, offset); offset += chunk.byteLength; }
  return result.buffer;
}

/** 只在瀏覽器動態載入此模組；回傳完整清理函式，不接管問答或語音。 */
export function mountCharacterScene(host: HTMLDivElement, options: Options): () => void {
  const { character } = options;
  const { lighting } = character;
  let disposed = false;
  let failed = false;
  let model: THREE.Object3D | undefined;
  let gestures: ReturnType<typeof bindSpeakingGestures> | undefined;
  let lips: ReturnType<typeof bindLipSync> | undefined;
  let idleMotion: ReturnType<typeof bindIdleMotion> | undefined;
  let presence: ReturnType<typeof bindPresence> | undefined;
  let frameId = 0;
  let onScreen = true;
  let dirty = true;
  let previousTime = 0;
  const abort = new AbortController();
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const pointer = new THREE.Vector2();
  const morphs: MorphBinding[] = [];
  const recordSync = createProfessorDiagnostics(host);
  const heads: HeadControl[] = [];
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, character.maxPixelRatio));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = lighting.exposure;
  renderer.setClearColor(0x000000, 0);
  renderer.domElement.setAttribute('aria-hidden', 'true');
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(character.camera.fieldOfView, 1, 0.01, 100);
  // P2: a warm-neutral side key shapes the face and shirt; restrained fill keeps
  // shadows readable. A cool-white rear edge separates the silhouette without bloom.
  scene.add(new THREE.HemisphereLight(lighting.sky, lighting.ground, lighting.hemisphere));
  const key = new THREE.DirectionalLight(lighting.key.color, lighting.key.power); key.position.set(-3.8, 3.6, 3.8); scene.add(key);
  const fill = new THREE.DirectionalLight(lighting.fill.color, lighting.fill.power); fill.position.set(3.4, 2.2, 4); scene.add(fill);
  const rim = new THREE.DirectionalLight(lighting.rim.color, lighting.rim.power); rim.position.set(2.6, 2.9, -2.8); scene.add(rim);
  for (const light of [key, fill, rim]) {
    light.target.position.set(0, 1.35, 0); scene.add(light.target);
  }

  const resize = () => {
    const width = Math.max(1, host.clientWidth), height = Math.max(1, host.clientHeight);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    const tangent = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const closeup = Boolean(options.getCloseup?.());
    const focusHeight = closeup && heads.length ? heads[0].bone.getWorldPosition(new THREE.Vector3()).y + 0.055 : character.camera.targetHeight;
    const frameHeight = closeup ? 0.35 : character.camera.frameHeight;
    const frameWidth = closeup ? 0.3 : character.camera.frameWidth;
    const distance = Math.max(frameHeight / (2 * tangent), frameWidth / (2 * tangent * camera.aspect));
    camera.position.set(0, focusHeight + (closeup ? 0.005 : 0.035), distance);
    camera.lookAt(0, focusHeight, 0);
    camera.updateProjectionMatrix(); dirty = true;
  };
  const observer = new ResizeObserver(resize); observer.observe(host); resize();
  const intersection = new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; dirty = true; });
  intersection.observe(host);
  const pointerMove = (event: PointerEvent) => {
    if (event.pointerType === 'touch' || motion.matches) return;
    const box = host.getBoundingClientRect();
    pointer.set(THREE.MathUtils.clamp((event.clientX - box.left) / box.width - 0.5, -0.5, 0.5), THREE.MathUtils.clamp((event.clientY - box.top) / box.height - 0.5, -0.5, 0.5));
    dirty = true;
  };
  const pointerLeave = () => { pointer.set(0, 0); dirty = true; };
  host.addEventListener('pointermove', pointerMove); host.addEventListener('pointerleave', pointerLeave);
  const contextLost = (event: Event) => {
    event.preventDefault(); failed = true; abort.abort(); cancelAnimationFrame(frameId);
    if (!disposed) options.onError('3D 畫面暫時中斷，請重試。');
  };
  renderer.domElement.addEventListener('webglcontextlost', contextLost);
  const timeout = window.setTimeout(() => {
    if (disposed || failed) return;
    failed = true; abort.abort(); cancelAnimationFrame(frameId);
    options.onError('人物載入逾時，請檢查連線後重試。');
  }, character.loadTimeoutMs);

  const load = async () => {
    const started = performance.now();
    const data = await fetchModel(character.modelUrl, abort.signal, (percent) => { if (!disposed && !failed) options.onProgress(percent); });
    if (disposed || failed) return;
    if (data.byteLength < 12 || new DataView(data).getUint32(0, true) !== 0x46546c67) throw new Error('人物模型檔案不完整，請重新載入。');
    options.onPreparing();
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
    const gltf = await loader.parseAsync(data, new URL('.', new URL(character.modelUrl, window.location.href)).href);
    if (disposed || failed) { disposeModel(gltf.scene); return; }
    model = gltf.scene;
    presence = bindPresence(model, undefined, character.headPitchOffset);
    heads.push(...presence.heads);
    host.dataset.eyeDriverCount = String(presence.eyeCount);
    const names = new Set<string>();
    model.traverse((object) => {
      if (!(object instanceof THREE.Mesh)) return;
      object.frustumCulled = false;
      const dictionary = object.morphTargetDictionary;
      if (dictionary && object.morphTargetInfluences) {
        Object.keys(dictionary).forEach((name) => names.add(name));
        const binding: MorphBinding = { values: object.morphTargetInfluences };
        for (const control of morphControls) binding[control] = dictionary[character.expressions[control]];
        morphs.push(binding);
      }
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
        if (!(material instanceof THREE.MeshStandardMaterial)) continue;
        // 頭部沿用來源 GLB 的 PBR 參數，避免統一粗糙度抹掉材質差異。
        for (const texture of [material.map, material.normalMap]) {
          if (texture) texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        }
        if (/Classic_Taper|Eyelash/.test(material.name)) {
          // 使用原始 alpha 的漸層；高 alphaTest 會把細髮切成稀疏的硬邊。
          material.alphaTest = 0.01;
          material.transparent = true; material.depthWrite = false;
          material.alphaToCoverage = false; material.side = THREE.DoubleSide;
        }
      }
    });
    if (names.size < character.expectedMorphCount) throw new Error('模型缺少預期的臉部控制資料。');
    gestures = bindSpeakingGestures(model, character.handPose);
    lips = bindLipSync(model);
    if (lips.morphCount !== 5 || !lips.hasJawOpen || !lips.hasRelax) throw new Error('模型缺少教授的母音或下巴開合控制。');
    host.dataset.lipMorphCount = String(lips.morphCount);
    const box = new THREE.Box3().setFromObject(model), size = box.getSize(new THREE.Vector3());
    model.scale.multiplyScalar(character.height / size.y);
    model.updateMatrixWorld(true);
    const normalized = new THREE.Box3().setFromObject(model), center = normalized.getCenter(new THREE.Vector3());
    model.position.x -= center.x; model.position.z -= center.z; model.position.y -= normalized.min.y;
    model.updateMatrixWorld(true);
    scene.add(model);
    idleMotion = bindIdleMotion(model, undefined, character.idle);
    host.dataset.breathingDriverCount = String(idleMotion.chestDriverCount);
    host.dataset.gestureJointCount = String(gestures.jointCount);
    await renderer.compileAsync(scene, camera);
    if (disposed || failed) return;
    window.clearTimeout(timeout);
    host.dataset.morphCount = String(names.size);
    host.dataset.headDriverCount = String(heads.length);
    host.dataset.loadTimeMs = String(Math.round(performance.now() - started));
    dirty = true; renderer.render(scene, camera);
    modelCache.set(character.modelUrl, data);
    options.onReady();
  };

  let lastCloseup = false;
  let lastState: AvatarState | undefined, lastExpression: CharacterExpression | undefined;
  const renderFrame = (now: number) => {
    if (disposed || failed) return;
    frameId = requestAnimationFrame(renderFrame);
    const playback = getSpeechPlayback();
    const speakingFrame = playback.active && playback.started && !playback.paused;
    // Allow timestamp rounding at a refresh boundary; otherwise nominal 30 fps
    // often skips to 50 ms. Speech samples every refresh (up to 60 fps).
    const frameDuration = speakingFrame ? 1000 / 60 : 1000 / 30;
    if (document.hidden || !onScreen || !model || now - previousTime + .5 < frameDuration) return;
    const frameIntervalMs = previousTime ? now - previousTime : 0;
    host.dataset.renderIntervalMs = frameIntervalMs.toFixed(1);
    host.dataset.documentVisibility = document.visibilityState;
    const delta = previousTime ? Math.min((now - previousTime) / 1000, 0.1) : 0.04; previousTime = now;
    if (lastCloseup !== Boolean(options.getCloseup?.())) { lastCloseup = Boolean(options.getCloseup?.()); resize(); }
    const state = options.getState(), expression = options.getExpression();
    // The media event owns playback; React's first subtitle/state commit can lag it.
    const speechPlaying = playback.active && playback.started && !playback.paused;
    // A caption-only answer may move the hands without starting a speech or lip clock.
    const captionOnly = state === 'speaking' && !playback.active;
    const preview = state === 'idle' && !playback.active && Boolean(options.getGesturePreview?.());
    const mode = options.getAnswerGestures?.() ?? 'system';
    const allowGestures = preview || mode === 'on' || (mode === 'system' && !motion.matches);
    const timeline = getSpeechTimeline();
    const syncedSpeech = speechPlaying && Boolean(timeline?.cues.length);
    const previewViseme = options.getVisemePreview?.() ?? null;
    const idlePose = idleMotion?.update(delta, {
      idle: state === 'idle' && !playback.active && expression === 'neutral' && previewViseme === null && !preview,
      breathing: previewViseme === null && expression === 'neutral',
      listening: state === 'listening',
      reducedMotion: motion.matches,
      manualBlink: expression === 'blink',
    });
    host.dataset.blinkCount = String(idlePose?.blinkCount ?? 0);
    host.dataset.idleSmile = (idlePose?.smile ?? 0).toFixed(4);
    host.dataset.breathWeight = (idlePose?.breath ?? 0).toFixed(4);
    const audioTime = timeline?.getTime() ?? 0;
    const lip = lips?.update(delta, { playing: syncedSpeech, cues: timeline?.cues, time: audioTime,
      previewId: state === 'idle' && !playback.active ? options.getVisemePreview?.() : null,
      manualOpen: !playback.active && expression === 'mouthOpen' });
    host.dataset.lipSync = syncedSpeech ? 'azure' : playback.active ? 'unavailable' : 'idle';
    host.dataset.visemeId = String(lip?.id ?? 0);
    host.dataset.visemeCount = String(timeline?.cues.length ?? 0);
    host.dataset.audioTime = audioTime.toFixed(3);
    host.dataset.mouthRelaxWeight = (lip?.relax ?? 0).toFixed(4);
    host.dataset.jawOpenWeight = (lip?.opening ?? 0).toFixed(4);
    host.dataset.jawRadians = (lip?.jaw ?? 0).toFixed(4);
    host.dataset.mouthWeight = (lip?.maxWeight ?? 0).toFixed(4);
    host.dataset.mouthShape = Object.entries(lip?.pose ?? {}).filter(([, weight]) => weight > 1e-6).sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'closed';
    host.dataset.speechPlayback = playback.active && playback.started ? (playback.paused ? 'paused' : 'speaking') : 'idle';
    host.dataset.speechVoice = playback.voice;
    if (state !== lastState || expression !== lastExpression) { dirty = true; lastState = state; lastExpression = expression; }
    const blend = motion.matches ? 1 : 1 - Math.exp(-delta * 12);
    let changing = Boolean(lip?.changing || idlePose?.changing);
    const gesture = gestures?.update(delta, {
      speaking: preview || speechPlaying || captionOnly, paused: playback.active && playback.paused,
      reducedMotion: !allowGestures, preview, timeline: speechPlaying ? timeline : undefined,
      speed: options.getGestureSpeed?.(), previewStyle: options.getGestureStyle?.() });
    if (gesture) {
      if (preview && gesture.previewEnded) options.onGesturePreviewEnd?.();
      changing = changing || gesture.changing; host.dataset.gesturePhase = gesture.phase;
      host.dataset.gestureWeight = gesture.weight.toFixed(3);
      host.dataset.gesturePhrase = String(gesture.phrase); host.dataset.gesturePlanCount = String(gesture.planCount);
      host.dataset.gestureSettled = String(gesture.settled); host.dataset.gestureStyle = gesture.style;
      host.dataset.gestureSpeed = String(gesture.speed); host.dataset.palmWeight = gesture.palmWeight.toFixed(3);
    }
    const attentive = presence?.update(delta, { state, speaking: speechPlaying,
      reducedMotion: motion.matches || previewViseme !== null || expression !== 'neutral',
      pointerX: pointer.x, pointerY: pointer.y, nod: gesture?.nod ?? 0, accent: gesture?.accent ?? 0,
      gestureSide: gesture?.side ?? 0, gestureAttention: gesture?.attention ?? 0 });
    changing ||= Boolean(attentive?.changing);
    host.dataset.gazeYaw = (attentive?.gazeYaw ?? 0).toFixed(4);
    host.dataset.headPitch = (attentive?.headPitch ?? 0).toFixed(4);
    const blink = expression === 'blink' ? 1 : idlePose?.blink ?? 0;
    // Relax mouth corners for bilabial closure, rounded vowels and lip/teeth sounds.
    // Cheeks retain warmth while the audio-driven viseme keeps ownership of articulation.
    const viseme = lip?.id ?? 0;
    const articulationScale = viseme === 21 ? 0.18 : [3, 7, 8, 10, 13].includes(viseme) ? 0.32 : viseme === 18 ? 0.45 : 1;
    const mouthPreview = expression === 'mouthOpen' || previewViseme !== null;
    const smile = speechPlaying ? character.speaking.smile * articulationScale
      : mouthPreview ? 0.01 : idlePose?.smile ?? character.idle.smileBase;
    // A smile also lifts the cheeks and softens the lower eyelids. These targets
    // have separate geometry from Mouth_Smile; do not stack its L/R duplicates.
    const support = mouthPreview ? 0 : smile;
    const cheek = speechPlaying ? character.speaking.cheek : support * 0.65;
    const squint = (speechPlaying ? 0.045 : support * 0.18) * (1 - blink);
    const dimple = speechPlaying ? support * 0.10 : support * 0.22;
    const desired: Record<MorphControl, number> = {
      blink, blinkL: expression === 'blink' ? 1 : idlePose?.blinkL ?? 0,
      blinkR: expression === 'blink' ? 1 : idlePose?.blinkR ?? 0,
      browL: attentive?.brow ?? 0, browR: attentive?.brow ?? 0,
      smile, mouthOpen: 0,
      cheekL: cheek, cheekR: cheek,
      squintL: squint, squintR: squint,
      dimpleL: dimple, dimpleR: dimple,
    };
    for (const binding of morphs) {
      for (const key of morphControls) {
        const index = binding[key]; if (index === undefined) continue;
        const current = binding.values[index];
        // Use independent lids when available, never combined + L/R together.
        const target = key === 'blink' && binding.blinkL !== undefined && binding.blinkR !== undefined ? 0 : desired[key];
        if (Math.abs(current - target) > 0.0001) { binding.values[index] = THREE.MathUtils.lerp(current, target,
          key.startsWith('blink') ? 1 - Math.exp(-delta * (target > current ? 60 : 35)) : blend); changing = true; }
      }
    }
    const face = morphs.find((binding) => binding.blinkL !== undefined && binding.blinkR !== undefined);
    host.dataset.smileWeight = (face?.values[face.smile!] ?? 0).toFixed(4);
    host.dataset.cheekWeight = (face?.values[face.cheekL!] ?? 0).toFixed(4);
    host.dataset.blinkWeight = Math.max(face?.values[face.blink!] ?? 0, face?.values[face.blinkL!] ?? 0, face?.values[face.blinkR!] ?? 0).toFixed(3);
    const expectedCue = timeline?.cues.findLast(cue => cue.time <= audioTime);
    const phrase = timeline?.phrases.findLast(cue => cue.time <= audioTime);
    recordSync({ time: Number(audioTime.toFixed(4)), active: playback.active, started: playback.started,
      paused: playback.paused, voice: playback.voice, viseme: lip?.id ?? 0, expected: expectedCue?.id ?? 0,
      opening: lip?.opening ?? 0, relax: lip?.relax ?? 0, frameIntervalMs, visibility: document.visibilityState,
      mouth: lip?.maxWeight ?? 0, shape: host.dataset.mouthShape, blink: Number(host.dataset.blinkWeight),
      gesture: gesture?.weight ?? 0, gesturePhase: gesture?.phase, cues: timeline?.cues.length ?? 0,
      caption: document.querySelector('.ai-response__line')?.textContent ?? '',
      expectedCaption: phrase?.text ?? '', captionTime: phrase?.time ?? null });
    if (dirty || changing) { renderer.render(scene, camera); dirty = false; }
  };
  frameId = requestAnimationFrame(renderFrame);
  void load().catch((error: unknown) => {
    window.clearTimeout(timeout);
    if (disposed || failed) return;
    failed = true; cancelAnimationFrame(frameId);
    const message = error instanceof Error && /^(模型下載失敗|暫時找不到人物模型|人物模型檔案不完整|模型缺少預期)/.test(error.message)
      ? error.message : '3D 人物暫時無法載入，請重試。';
    options.onError(abort.signal.aborted ? '人物載入逾時，請檢查連線後重試。' : message);
  });

  return () => {
    disposed = true; abort.abort(); window.clearTimeout(timeout); cancelAnimationFrame(frameId);
    observer.disconnect(); intersection.disconnect();
    host.removeEventListener('pointermove', pointerMove); host.removeEventListener('pointerleave', pointerLeave);
    renderer.domElement.removeEventListener('webglcontextlost', contextLost);
    if (model) disposeModel(model);
    renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove();
  };
}
