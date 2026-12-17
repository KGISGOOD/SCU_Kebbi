'use client';

import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { ANSWER_SUBTITLE_HIDE_DELAY, ENABLE_TTS, TEXT_INPUT_LISTENING_PREVIEW_TIME, USER_QUESTION_DISPLAY_TIME } from '@/src/config/settings';
import { sendChatMessage } from '@/src/services/chatApi';
import { warmAzureSpeech } from '@/src/services/speechCloud';
import { speakText, splitIntoSubtitleSentences, stopSpeaking } from '@/src/services/textToSpeech';
import type { AssistantState, AssistantStatus, AvatarState } from '@/src/types/assistant';
import { useSpeechRecognition } from './useSpeechRecognition';
import { startInteractionTiming, type InteractionTimer } from '@/src/services/interactionTiming';

/** reducer 接受的所有狀態變更；讓狀態修改集中且可追蹤。 */
type Action =
  | { type: 'STATUS'; status: AssistantStatus }
  | { type: 'QUESTION'; question: string }
  | { type: 'HIDE_QUESTION' }
  | { type: 'CLEAR_QUESTION' }
  | { type: 'ANSWER'; answer: string }
  | { type: 'ERROR'; message: string | null };

/** 首次開啟頁面時的狀態與歡迎訊息。 */
const initialState: AssistantState = {
  status: 'idle', userQuestion: '', isQuestionVisible: false,
  answer: '嗨，我是資科萬事通，按下麥克風和我說點什麼吧。', error: null,
};

/** 沒有開啟語音朗讀時，依字數決定字幕停留時間。 */
const getSubtitleDuration = (sentence: string) => Math.min(5200, Math.max(1800, sentence.length * 135));

/** 依 action 產生下一份不可變狀態，不在 reducer 內執行 API 或計時器等副作用。 */
function reducer(state: AssistantState, action: Action): AssistantState {
  switch (action.type) {
    case 'STATUS': return { ...state, status: action.status };
    case 'QUESTION': return { ...state, userQuestion: action.question, isQuestionVisible: true, answer: '' };
    case 'HIDE_QUESTION': return { ...state, isQuestionVisible: false };
    case 'CLEAR_QUESTION': return { ...state, userQuestion: '', isQuestionVisible: false };
    case 'ANSWER': return { ...state, answer: action.answer };
    case 'ERROR': return { ...state, error: action.message };
  }
}

/**
 * 語音助理的中央控制器。
 *
 * 它串起語音辨識、文字測試輸入、聊天 API、文字轉語音與 Avatar 狀態，
 * Home 元件只需要依 Hook 回傳的狀態渲染畫面。
 */
export function useAssistantController() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const [isSoundEnabled, setSoundEnabled] = useState(ENABLE_TTS);
  const soundEnabledRef = useRef(ENABLE_TTS);
  const soundStopRevision = useRef(0);
  const activeTimingRef = useRef<InteractionTimer | null>(null);
  const toggleSound = useCallback(() => {
    soundEnabledRef.current = !soundEnabledRef.current;
    setSoundEnabled(soundEnabledRef.current);
    if (!soundEnabledRef.current) { soundStopRevision.current += 1; activeTimingRef.current?.finish('cancelled'); stopSpeaking(); }
  }, []);

  // 保存計時器 id，方便新問題覆蓋舊計時器，以及元件卸載時清除。
  const questionTimerRef = useRef<number | null>(null);
  const answerTimerRef = useRef<number | null>(null);
  const textPreviewTimerRef = useRef<number | null>(null);

  // 每個問題取得遞增 id；只讓最新請求有權更新回答，避免競態條件。
  const requestIdRef = useRef(0);

  /** 顯示錯誤並讓互動狀態回到可再次輸入的 idle。 */
  const showError = useCallback((message: string) => {
    dispatch({ type: 'ERROR', message });
    dispatch({ type: 'STATUS', status: 'idle' });
  }, []);

  /** 接收完整問題，呼叫 API，視設定朗讀答案，並推進整個狀態流程。 */
  const handleQuestion = useCallback(async (question: string, source: 'voice' | 'text' = 'voice') => {
    const requestId = ++requestIdRef.current;
    if (answerTimerRef.current !== null) {
      window.clearTimeout(answerTimerRef.current);
      answerTimerRef.current = null;
    }
    activeTimingRef.current?.finish('cancelled');
    const timing = startInteractionTiming(source);
    activeTimingRef.current = timing;

    // 新問題開始時停止舊語音、清除錯誤並立刻顯示使用者問題。
    stopSpeaking();
    dispatch({ type: 'ERROR', message: null });
    dispatch({ type: 'QUESTION', question });
    dispatch({ type: 'STATUS', status: 'processing' });

    // 問題泡泡的隱藏時間獨立於 API，後端快慢不會改變顯示秒數。
    if (questionTimerRef.current) window.clearTimeout(questionTimerRef.current);
    questionTimerRef.current = window.setTimeout(() => dispatch({ type: 'HIDE_QUESTION' }), USER_QUESTION_DISPLAY_TIME);

    if (soundEnabledRef.current) void warmAzureSpeech();
    const finishAI = timing.start('ai');
    try {
      const answer = await sendChatMessage(question, timing);
      finishAI(); timing.mark('aiReady'); timing.info({ answerCharacters: answer.length });

      // 若等待期間已有更新的問題，忽略這個過期回應。
      if (requestId !== requestIdRef.current) return;
      const subtitleSentences = splitIntoSubtitleSentences(answer);
      let subtitleIndex = -1, speechFailed = false;
      const showSubtitle = (sentence: string, index: number) => {
        if (requestId !== requestIdRef.current) return;
        subtitleIndex = index; timing.mark('captionUpdated');
        dispatch({ type: 'ANSWER', answer: sentence });
        dispatch({ type: 'STATUS', status: 'speaking' });
      };
      const soundRevision = soundStopRevision.current;
      const startedWithSound = soundEnabledRef.current;
      if (startedWithSound) {
        try {
          await speakText(answer, showSubtitle, 'auto', timing);
        } catch (error) {
          speechFailed = true;
          if (requestId === requestIdRef.current) dispatch({ type: 'ERROR', message: error instanceof Error ? error.message : '回答已顯示，但語音播放失敗。' });
        }
      }
      // Turning sound off stops audio immediately; remaining captions still complete.
      // Re-enabling applies to the next answer instead of restarting this one midway.
      if (!startedWithSound || soundRevision !== soundStopRevision.current || speechFailed) {
        for (let index = subtitleIndex + 1; index < subtitleSentences.length; index++) {
          if (requestId !== requestIdRef.current) return;
          const sentence = subtitleSentences[index];
          showSubtitle(sentence, index);
          await new Promise((resolve) => window.setTimeout(resolve, getSubtitleDuration(sentence)));
        }
      }

      // 只有仍為最新工作的請求才可以把狀態切回 idle。
      if (requestId === requestIdRef.current) {
        dispatch({ type: 'STATUS', status: 'idle' });
        answerTimerRef.current = window.setTimeout(() => {
          answerTimerRef.current = null;
          if (requestId === requestIdRef.current) dispatch({ type: 'ANSWER', answer: '' });
        }, ANSWER_SUBTITLE_HIDE_DELAY);
      }
      if (requestId === requestIdRef.current) {
        timing.finish(speechFailed ? 'error' : startedWithSound ? 'completed' : 'silent');
        if (activeTimingRef.current === timing) activeTimingRef.current = null;
      }
    } catch (error) {
      finishAI('error');
      if (requestId === requestIdRef.current) {
        timing.finish('error');
        if (activeTimingRef.current === timing) activeTimingRef.current = null;
        showError(error instanceof Error ? error.message : 'AI 回應失敗，請再試一次。');
      }
    }
  }, [showError]);

  /** 辨識器真正開始收音後，才把人物切換為 listening。 */
  const onListeningChange = useCallback((isListening: boolean) => {
    if (isListening) {
      dispatch({ type: 'STATUS', status: 'listening' });
      if (soundEnabledRef.current) void warmAzureSpeech();
    }
  }, []);

  const speech = useSpeechRecognition({ onResult: handleQuestion, onError: showError, onListeningChange });
  const { cancelListening } = speech;

  /** 麥克風按鈕：idle 時開始、listening 時停止；忙碌狀態由 UI 禁用。 */
  const toggleListening = useCallback(() => {
    dispatch({ type: 'ERROR', message: null });
    if (state.status === 'listening') { speech.stopListening(); return; }
    if (state.status === 'idle') void speech.startListening();
  }, [speech, state.status]);

  /**
   * 開發用文字入口。先短暫顯示 listening 動畫，再走與語音完全相同的問答流程。
   */
  const submitTextQuestion = useCallback((question: string) => {
    const normalizedQuestion = question.trim();
    if (!normalizedQuestion || state.status !== 'idle') return;
    if (soundEnabledRef.current) void warmAzureSpeech();
    stopSpeaking();
    dispatch({ type: 'ERROR', message: null });
    dispatch({ type: 'STATUS', status: 'listening' });
    if (textPreviewTimerRef.current) window.clearTimeout(textPreviewTimerRef.current);
    textPreviewTimerRef.current = window.setTimeout(() => {
      textPreviewTimerRef.current = null;
      void handleQuestion(normalizedQuestion, 'text');
    }, TEXT_INPUT_LISTENING_PREVIEW_TIME);
  }, [handleQuestion, state.status]);

  /** Invalidate the entire answer before aborting callbacks; the next answer starts clean. */
  const stopAnswer = useCallback(() => {
    requestIdRef.current += 1;
    activeTimingRef.current?.finish('cancelled'); activeTimingRef.current = null;
    if (answerTimerRef.current !== null) window.clearTimeout(answerTimerRef.current);
    if (textPreviewTimerRef.current !== null) window.clearTimeout(textPreviewTimerRef.current);
    answerTimerRef.current = textPreviewTimerRef.current = null;
    stopSpeaking();
    dispatch({ type: 'ANSWER', answer: '' });
    dispatch({ type: 'ERROR', message: null });
    dispatch({ type: 'STATUS', status: 'idle' });
  }, []);

  const resetForCharacterSwitch = useCallback(() => {
    stopAnswer();
    cancelListening();
    if (questionTimerRef.current !== null) window.clearTimeout(questionTimerRef.current);
    questionTimerRef.current = null;
    dispatch({ type: 'CLEAR_QUESTION' });
  }, [cancelListening, stopAnswer]);

  // 元件卸載時釋放所有計時器與正在播放的語音。
  useEffect(() => () => {
    requestIdRef.current += 1; // Invalidate pending work before it can schedule another timer.
    if (answerTimerRef.current !== null) window.clearTimeout(answerTimerRef.current);
    if (questionTimerRef.current) window.clearTimeout(questionTimerRef.current);
    if (textPreviewTimerRef.current) window.clearTimeout(textPreviewTimerRef.current);
    activeTimingRef.current?.finish('cancelled');
    stopSpeaking();
  }, []);

  // UI 稱後端等待為 processing，但 Avatar 對應的視覺狀態名稱是 thinking。
  const avatarState: AvatarState = useMemo(() => state.status === 'processing' ? 'thinking' : state.status, [state.status]);
  return {
    ...state,
    avatarState,
    isSpeechSupported: speech.isSupported,
    isSoundEnabled,
    toggleSound,
    stopAnswer,
    resetForCharacterSwitch,
    toggleListening,
    submitTextQuestion,
    dismissError: () => dispatch({ type: 'ERROR', message: null }),
  };
}
