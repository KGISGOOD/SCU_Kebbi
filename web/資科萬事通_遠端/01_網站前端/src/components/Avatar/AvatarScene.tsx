'use client';

import { createPortal } from 'react-dom';
import { useEffect, useRef, useState } from 'react';
import type { CharacterConfig, CharacterExpression, CharacterLoadPhase, ProfessorId } from '@/src/config/character';
import type { AvatarState } from '@/src/types/assistant';
import { speakText, stopSpeaking } from '@/src/services/textToSpeech';
import { MOUTH_PREVIEWS } from '@/src/config/lipSync';
import LatencyPanel from './LatencyPanel';
import { getSpeechServiceStatus } from '@/src/services/speechCloud';
import { selectMaleChineseVoice } from '@/src/services/speechVoices';
import { GESTURE_SETTINGS, GESTURE_SPEEDS, GESTURE_STYLES, getGestureRates, type AnswerGestures, type GestureSpeed, type GestureStyle } from '@/src/config/gestures';

const gestureKey = 'scu.answerGestures';
function readGestureSetting(): AnswerGestures {
  try {
    const saved = localStorage.getItem(gestureKey);
    if (saved === 'on' || saved === 'off') return saved;
  } catch { /* Storage is optional in restricted browsers. */ }
  return 'system';
}

type AvatarSceneProps = {
  character: CharacterConfig;
  state: AvatarState;
  toolsOpen?: boolean;
  onPhaseChange: (id: ProfessorId, phase: CharacterLoadPhase) => void;
};

/** 負責人物畫面與載入生命週期。 */
export default function AvatarScene({ character, state, toolsOpen = false, onPhaseChange }: AvatarSceneProps) {
  const host = useRef<HTMLDivElement>(null);
  const stateRef = useRef(state);
  const expressionRef = useRef<CharacterExpression>('neutral');
  const previewTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const gesturePreviewRef = useRef(false), voicePreviewRef = useRef(false);
  const [phase, setPhase] = useState<CharacterLoadPhase>('loading');
  const [progress, setProgress] = useState<number | null>(0);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [expression, setExpression] = useState<CharacterExpression>('neutral');
  const [gesturePreview, setGesturePreview] = useState(false);
  const [answerGestures, setAnswerGestures] = useState(readGestureSetting);
  const answerGesturesRef = useRef(answerGestures);
  const [reducedMotion, setReducedMotion] = useState(false);
  const gestureSpeedRef = useRef<GestureSpeed>(GESTURE_SETTINGS.defaultSpeed);
  const gestureStyleRef = useRef<GestureStyle | 'auto'>('auto');
  const [gestureSpeed, setGestureSpeed] = useState<GestureSpeed>(GESTURE_SETTINGS.defaultSpeed);
  const [gestureStyle, setGestureStyle] = useState<GestureStyle | 'auto'>('auto');
  const gestureRates = getGestureRates(gestureSpeed);
  const [previewExpanded, setPreviewExpanded] = useState(false);
  const [voicePreview, setVoicePreview] = useState(false);
  const [voiceName, setVoiceName] = useState('正在取得中文男聲…');
  const visemePreviewRef = useRef<number | null>(null);
  const [visemePreview, setVisemePreview] = useState<number | null>(null);
  const closeupRef = useRef(false);
  const [closeup, setCloseup] = useState(false);
  const [voiceError, setVoiceError] = useState('');
  const [azureStatus, setAzureStatus] = useState('正在檢查 Azure 設定…');
  const [azureReady, setAzureReady] = useState(false);
  useEffect(() => onPhaseChange(character.id, phase), [character.id, onPhaseChange, phase]);

  useEffect(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => setReducedMotion(motion.matches);
    update();
    motion.addEventListener('change', update);
    return () => motion.removeEventListener('change', update);
  }, []);

  useEffect(() => {
    stateRef.current = state;
    if (state !== 'idle') {
      gesturePreviewRef.current = false; visemePreviewRef.current = null;
      if (voicePreviewRef.current) { voicePreviewRef.current = false; stopSpeaking(); }
      let cancelled = false;
      queueMicrotask(() => { if (!cancelled) { setGesturePreview(false); setVisemePreview(null); setVoicePreview(false); } });
      return () => { cancelled = true; };
    }
  }, [state]);

  // A single keyboard button owns both panels. Hidden previews must not leave
  // the character smiling, posing or zoomed in after their controls disappear.
  useEffect(() => {
    if (toolsOpen && previewExpanded) return;
    if (previewTimer.current) { clearTimeout(previewTimer.current); previewTimer.current = null; }
    expressionRef.current = 'neutral'; gesturePreviewRef.current = false;
    visemePreviewRef.current = null; closeupRef.current = false;
    if (voicePreviewRef.current) { voicePreviewRef.current = false; stopSpeaking(); }
    let cancelled = false;
    queueMicrotask(() => {
      if (cancelled) return;
      if (!toolsOpen) setPreviewExpanded(false);
      setExpression('neutral'); setGesturePreview(false); setVisemePreview(null); setCloseup(false); setVoicePreview(false);
    });
    return () => { cancelled = true; };
  }, [toolsOpen, previewExpanded]);

  const checkAzure = async () => {
    try {
      const status = await getSpeechServiceStatus();
      setAzureReady(status.configured);
      setAzureStatus(status.configured ? `Azure：${status.voice}（待試聽確認）` : '未啟用 Azure。使用可用的瀏覽器男聲或字幕。');
    } catch (error) { setAzureReady(false); setAzureStatus(error instanceof Error ? error.message : 'Azure 設定檢查失敗。'); }
  };
  useEffect(() => {
    
    const timer = setTimeout(() => { void checkAzure(); }, 0);
    return () => clearTimeout(timer);
  }, []);

  useEffect(() => {
    if (!('speechSynthesis' in window)) return;
    const updateVoice = () => setVoiceName(selectMaleChineseVoice(window.speechSynthesis.getVoices())?.name ?? '此瀏覽器尚未提供中文男聲');
    updateVoice(); window.speechSynthesis.addEventListener('voiceschanged', updateVoice);
    return () => { window.speechSynthesis.removeEventListener('voiceschanged', updateVoice); };
  }, []);

  useEffect(() => {
    if (!host.current) return;
    const element = host.current;
    let cancelled = false;
    let dispose: (() => void) | undefined;
    void import('@/src/lib/characterScene').then(({ mountCharacterScene }) => {
      if (cancelled) return;
      dispose = mountCharacterScene(element, {
        character,
        getState: () => stateRef.current,
        getExpression: () => expressionRef.current,
        getGesturePreview: () => gesturePreviewRef.current,
        getAnswerGestures: () => answerGesturesRef.current,
        onGesturePreviewEnd: () => {
          gesturePreviewRef.current = false;
          setGesturePreview(false);
        },
        getGestureSpeed: () => gestureSpeedRef.current,
        getGestureStyle: () => gestureStyleRef.current,
        getVisemePreview: () => visemePreviewRef.current,
        getCloseup: () => closeupRef.current,
        onProgress: (value) => { if (!cancelled) setProgress(value); },
        onPreparing: () => { if (!cancelled) setPhase('preparing'); },
        onReady: () => { if (!cancelled) setPhase('ready'); },
        onError: (message) => { if (!cancelled) { setError(message); setPhase('error'); } },
      });
    }).catch(() => {
      if (!cancelled) { setError('此裝置暫時無法顯示 3D 人物。'); setPhase('error'); }
    });
    return () => { cancelled = true; dispose?.(); };
  }, [attempt, character]);

  const retryModel = () => {
    setPhase('loading');
    setProgress(0);
    setError('');
    setAttempt((value) => value + 1);
  };

  useEffect(() => () => {
    if (previewTimer.current) clearTimeout(previewTimer.current);
    if (voicePreviewRef.current) stopSpeaking();
  }, []);
  const testVoice = async (provider: 'auto' | 'azure' = 'auto') => {
    if (voicePreviewRef.current) { voicePreviewRef.current = false; setVoicePreview(false); stopSpeaking(); return; }
    if (stateRef.current !== 'idle') return;
    gesturePreviewRef.current = false; setGesturePreview(false);
    visemePreviewRef.current = null; setVisemePreview(null);
    expressionRef.current = 'neutral'; setExpression('neutral');
    setVoiceError(''); voicePreviewRef.current = true; setVoicePreview(true);
    try {
      await speakText('你好，我是資科萬事通。首先，我可以協助你查詢課程和系上的資訊。你也可以直接說出問題，我會一步一步為你說明。', undefined, provider);
      if (provider === 'azure' && voicePreviewRef.current) setAzureStatus('Azure 試聽已完成；嘴型跟隨音訊時間。');
    }
    catch (error) { setVoiceError(error instanceof Error ? error.message : '男聲試聽失敗，請重試。'); }
    finally { voicePreviewRef.current = false; setVoicePreview(false); }
  };
  const preview = (value: CharacterExpression) => {
    if (previewTimer.current) clearTimeout(previewTimer.current);
    visemePreviewRef.current = null; setVisemePreview(null);
    expressionRef.current = value; setExpression(value);
    if (value === 'blink') previewTimer.current = setTimeout(() => { expressionRef.current = 'neutral'; setExpression('neutral'); }, 450);
  };

  return (
    <>
      <div className="avatar__scene" ref={host} role="img" aria-label={character.name} data-professor={character.id} data-model-status={phase} data-assistant-state={state} />
      {phase !== 'ready' && (
        <div className="avatar__fallback" aria-hidden="true">
          <img src={character.fallbackUrl} alt="" style={{ width: "100%", height: "100%" }} />
        </div>
      )}
      {phase !== 'ready' && (
        <div className={`avatar__load-message${phase === 'error' ? ' avatar__load-message--error' : ''}`} role="status" aria-live="polite">
          <span>{phase === 'error' ? error : phase === 'preparing' ? `正在準備${character.name}…` : `正在載入${character.name}${progress === null ? '…' : ` ${progress}%`}`}</span>
          {phase === 'error' && <button type="button" onClick={retryModel}>重新載入</button>}
        </div>
      )}
      {phase === 'ready' && typeof document !== 'undefined' && createPortal(
        <details id="character-preview-panel" className="avatar__preview-controls avatar__preview-controls--shared" hidden={!toolsOpen} open={previewExpanded} onToggle={(event) => setPreviewExpanded(event.currentTarget.open)}>
          <summary>人物動作預覽</summary>
          <div className="avatar__preview-buttons">
            {([['neutral', '自然'], ['blink', '眨眼'], ['mouthOpen', '張嘴']] as const).map(([value, label]) => (
              <button key={value} type="button" aria-pressed={expression === value} onClick={() => preview(value)}>{label}</button>
            ))}
          </div>
          <div className="avatar__preview-buttons">
            <button type="button" disabled={state !== 'idle' || voicePreview} aria-pressed={gesturePreview} onClick={() => {
              if (!gesturePreviewRef.current) { closeupRef.current = false; setCloseup(false); }
              gesturePreviewRef.current = !gesturePreviewRef.current; setGesturePreview(gesturePreviewRef.current);
            }}>{gesturePreview ? '停止手勢預覽' : '說話手勢'}</button>
            <button type="button" disabled={state !== 'idle'} aria-pressed={voicePreview} onClick={() => { void testVoice(); }}>{voicePreview ? '停止試聽' : '試聽男聲'}</button>
          </div>
          <label style={{ display: 'block', marginTop: 8, fontSize: 11 }}>
            回答手勢：
            <select aria-label="回答手勢" value={answerGestures} onChange={(event) => {
              const value = event.target.value as AnswerGestures;
              answerGesturesRef.current = value;
              setAnswerGestures(value);
              try { localStorage.setItem(gestureKey, value); } catch { /* Keep the in-memory choice. */ }
            }}>
              <option value="system">跟隨系統（{reducedMotion ? '關閉' : '開啟'}）</option>
              <option value="on">開啟</option>
              <option value="off">關閉</option>
            </select>
          </label>
          <small role="status">{answerGestures === 'system' && reducedMotion
            ? '系統已減少動態效果。可手動預覽，或選「開啟」讓教授回答時比手勢。'
            : answerGestures === 'off' ? '已關閉回答手勢，仍可手動預覽。' : '有聲回答和純字幕回答都會搭配手勢。'}</small>
          <label style={{ display: 'block', marginTop: 6, fontSize: 11 }}>
            手勢速度：
            <select aria-label="手勢速度" value={gestureSpeed} disabled={state !== 'idle' || voicePreview || gesturePreview} onChange={(event) => {
              const value = Number(event.target.value) as GestureSpeed;
              gestureSpeedRef.current = value; setGestureSpeed(value);
            }}>
              {GESTURE_SPEEDS.map(speed => <option key={speed} value={speed}>{speed.toFixed(1)}x{speed === GESTURE_SETTINGS.defaultSpeed ? '（預設）' : ''}</option>)}
            </select>
          </label>
          <label style={{ display: 'block', marginTop: 6, fontSize: 11 }}>
            手勢種類（預覽）：
            <select aria-label="手勢種類" value={gestureStyle} disabled={state !== 'idle' || voicePreview || gesturePreview} onChange={(event) => {
              const value = event.target.value as GestureStyle | 'auto';
              gestureStyleRef.current = value; setGestureStyle(value);
            }}>
              <option value="auto">六種依序比較</option>
              {GESTURE_STYLES.map(style => <option key={style.id} value={style.id}>{style.label}</option>)}
            </select>
          </label>
          <small>參考節奏：抬手 {(GESTURE_SETTINGS.riseSeconds / gestureRates.arm).toFixed(2)} 秒、展掌 {(GESTURE_SETTINGS.palmSeconds / gestureRates.palm).toFixed(2)} 秒、收回 {(GESTURE_SETTINGS.returnSeconds / gestureRates.returning).toFixed(2)} 秒。</small>
          <small>手勢速度不影響語速。預覽結束後可切換速度或種類。</small>
          <div className="avatar__preview-buttons">
            <button type="button" disabled={state !== 'idle' || voicePreview} onClick={() => { void checkAzure(); }}>檢查 Azure 設定</button>
            <button type="button" disabled={state !== 'idle' || voicePreview} onClick={() => { void testVoice('azure'); }}>試聽 Azure 男聲</button>
          </div>
          <small data-azure-configured={azureReady}>{azureStatus}</small>
          <small data-selected-male-voice={voiceName}>Windows：{voiceName}</small>
          <div className="avatar__preview-buttons">
            <button type="button" disabled={gesturePreview} aria-pressed={closeup} onClick={() => { closeupRef.current = !closeupRef.current; setCloseup(closeupRef.current); }}>近看嘴型</button>
          </div>
          <label style={{ display: 'block', marginTop: 6, fontSize: 11 }}>
            嘴型校正：
            <select aria-label="嘴型校正" disabled={state !== 'idle' || voicePreview} value={visemePreview ?? ''} onChange={(event) => {
              const id = event.target.value === '' ? null : Number(event.target.value);
              visemePreviewRef.current = id; setVisemePreview(id);
              expressionRef.current = 'neutral'; setExpression('neutral');
            }}>
              <option value="">自動（跟隨 Azure）</option>
              {MOUTH_PREVIEWS.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </label>
          <small>Azure 嘴型跟隨音訊時間；五母音簡化發音對應；Windows 備援沒有嘴型時間資料。</small>
          {voiceError && <small role="alert">{voiceError}</small>}
          <LatencyPanel />
        </details>, document.getElementById('character-preview-slot') ?? document.body
      )}
    </>
  );
}
