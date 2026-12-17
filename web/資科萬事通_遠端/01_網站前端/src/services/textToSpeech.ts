import { buildSpokenSegments } from '@/src/services/speechText';
import { TTS_LANGUAGE, TTS_PITCH, TTS_RATE } from '@/src/config/settings';
import { waitForMaleChineseVoice } from '@/src/services/speechVoices';
import { getSpeechServiceStatus, playAzureSpeech } from '@/src/services/speechCloud';
import { setSpeechPlayback, clearSpeechTimeline } from '@/src/services/speechPlayback';
import type { InteractionTimer } from '@/src/services/interactionTiming';

import { splitIntoSubtitleSentences } from '@/src/services/subtitleText';
export { splitIntoSubtitleSentences } from '@/src/services/subtitleText';

/** 立即取消目前排隊中或正在播放的語音。 */
let speechSessionId = 0;
let activeRequest: AbortController | undefined;
let cancelSentence: (() => void) | undefined;

export function stopSpeaking() {
  speechSessionId += 1;
  clearSpeechTimeline();
  activeRequest?.abort(); activeRequest = undefined;
  cancelSentence?.(); cancelSentence = undefined;
  setSpeechPlayback({ active: false, started: false, paused: false, sentence: 0, voice: '' });
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) window.speechSynthesis.cancel();
}

/** 朗讀單句，回傳 false 表示被新的朗讀工作取消。 */
function speakSentence(sentence: string, sessionId: number, voice?: SpeechSynthesisVoice, timing?: InteractionTimer, onStarted?: () => void): Promise<boolean> {
  return new Promise((resolve, reject) => {
    if (sessionId !== speechSessionId) {
      resolve(false);
      return;
    }

    const utterance = new SpeechSynthesisUtterance(sentence);
    const cancel = () => finish(false);
    const finish = (completed: boolean) => {
      if (cancelSentence === cancel) cancelSentence = undefined;
      resolve(completed);
    };
    cancelSentence = cancel;
    utterance.lang = TTS_LANGUAGE;
    utterance.rate = TTS_RATE;
    utterance.pitch = TTS_PITCH;
    if (voice) utterance.voice = voice;
    utterance.onstart = () => {
      timing?.mark('audioStarted'); timing?.start('playbackStart')();
      if (sessionId === speechSessionId) setSpeechPlayback({ active: true, started: true, paused: false });
      if (sessionId === speechSessionId) onStarted?.();
    };
    utterance.onpause = () => { if (sessionId === speechSessionId) setSpeechPlayback({ paused: true }); };
    utterance.onresume = () => { if (sessionId === speechSessionId) setSpeechPlayback({ paused: false }); };
    utterance.onend = () => finish(sessionId === speechSessionId);
    utterance.onerror = (event) => {
      if (cancelSentence === cancel) cancelSentence = undefined;
      if (event.error === 'canceled' || event.error === 'interrupted') finish(false);
      else reject(new Error('語音播放失敗。'));
    };
    window.speechSynthesis.speak(utterance);
  });
}

/** Azure 依完整句界分段預取；每段字幕與嘴型跟隨該段真實音訊。 */
export async function speakText(text: string, onSentenceStart?: (sentence: string, index: number, total: number) => void,
  provider: 'auto' | 'azure' | 'browser' = 'auto', timing?: InteractionTimer): Promise<void> {
  const captions = splitIntoSubtitleSentences(text);
  if (!captions.length) return;
  const segments = buildSpokenSegments(captions);
  timing?.info({ subtitleCount: captions.length, spokenCharacters: segments.reduce((sum, segment) => sum + segment.spoken.length, 0) });
  stopSpeaking();
  if (!segments.length) {
    onSentenceStart?.(captions.join(' '), 0, captions.length);
    return;
  }
  const sessionId = speechSessionId;
  const controller = new AbortController();
  activeRequest = controller;
  try {
    const finishSettings = provider === 'browser' ? undefined : timing?.start('speechSettings');
    let status;
    try { status = provider === 'browser' ? null : await getSpeechServiceStatus(controller.signal); finishSettings?.(); }
    catch (error) { finishSettings?.('error'); throw error; }
    if (sessionId !== speechSessionId) return;
    if (provider === 'azure' && !status?.configured) throw new Error(status?.message || 'Azure Speech 尚未設定。');
    if (status?.configured) {
      timing?.info({ provider: 'azure', voice: status.voice });
      setSpeechPlayback({ active: true, started: false, paused: false, voice: status.voice, sentence: 0 });
      await playAzureSpeech(segments.map(({ spoken }) => spoken), controller.signal, {
        onReady: (voice) => { if (sessionId === speechSessionId) { timing?.info({ voice }); setSpeechPlayback({ voice }); } },
        onPlaying: () => { if (sessionId === speechSessionId) setSpeechPlayback({ active: true, started: true, paused: false }); },
        onPaused: () => { if (sessionId === speechSessionId) setSpeechPlayback({ paused: true }); },
        onSubtitle: (index) => {
          if (sessionId !== speechSessionId) return;
          const segment = segments[index];
          setSpeechPlayback({ sentence: segment.captionIndex }); onSentenceStart?.(segment.subtitle, segment.captionIndex, captions.length);
        },
      }, timing);
      return;
    }
    if (!('speechSynthesis' in window) || typeof SpeechSynthesisUtterance === 'undefined') throw new Error('此瀏覽器不支援 Windows 語音，Azure Speech 也尚未設定。');
    timing?.info({ provider: 'browser' });
    const finishVoice = timing?.start('browserVoice');
    const voice = await waitForMaleChineseVoice(); finishVoice?.();
    if (sessionId !== speechSessionId) return;
    if (!voice) throw new Error('此瀏覽器尚未提供中文男聲，請設定 Azure Speech 或在 Chrome 使用 Windows Zhiwei 語音。');
    timing?.info({ voice: voice.name });
    setSpeechPlayback({ active: true, started: false, paused: false, voice: voice.name, sentence: 0 });
    for (const { subtitle, spoken, captionIndex } of segments) {
      if (sessionId !== speechSessionId) return;
      timing?.start('playbackStart');
      if (!await speakSentence(spoken, sessionId, voice, timing, () => {
        setSpeechPlayback({ sentence: captionIndex }); onSentenceStart?.(subtitle, captionIndex, captions.length);
      })) return;
    }
  } catch (error) {
    if (!controller.signal.aborted) throw error;
  } finally {
    if (sessionId === speechSessionId) {
      activeRequest = undefined;
      setSpeechPlayback({ active: false, started: false, paused: false, sentence: 0, voice: '' });
    }
  }
}
