'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { SPEECH_INITIAL_WAIT_TIMEOUT, SPEECH_RECOGNITION_LANGUAGE, SPEECH_SILENCE_TIMEOUT } from '@/src/config/settings';
import { recognitionDiagnostics, type RecognitionTrace } from '@/src/services/recognitionDiagnostics';

/** 呼叫端提供辨識結果、錯誤及收音狀態的回呼函式。 */
type SpeechRecognitionOptions = {
  onResult: (transcript: string) => void;
  onError: (message: string) => void;
  onListeningChange?: (isListening: boolean) => void;
};

/** 將 Web Speech API 的錯誤代碼轉成一般使用者看得懂的提示。 */
const getFriendlyError = (error: string) => {
  if (error === 'not-allowed' || error === 'service-not-allowed') return '麥克風權限被拒絕，請在瀏覽器設定中允許麥克風存取。';
  if (error === 'no-speech') return '沒有偵測到語音，請靠近麥克風再試一次。';
  if (error === 'audio-capture') return '找不到可用的麥克風，請確認裝置是否已連接。';
  if (error === 'network') return '語音辨識服務連線失敗，請檢查網路後再試。';
  return '語音辨識發生問題，請再試一次。';
};

/**
 * 封裝瀏覽器語音辨識的生命週期。
 *
 * Hook 負責檢查支援度、請求麥克風權限、啟停辨識器，並把結果交回
 * useAssistantController；它不直接管理 AI 回答或畫面內容。
 */
export function useSpeechRecognition({ onResult, onError, onListeningChange }: SpeechRecognitionOptions) {
  // ref 保存瀏覽器辨識器與跨事件旗標，更新時不需要觸發 React 重新渲染。
  const recognitionRef = useRef<SpeechRecognition | null>(null);
  const traceRef = useRef<RecognitionTrace | null>(null);
  const silenceTimerRef = useRef<number | null>(null);
  const restartTimerRef = useRef<number | null>(null);
  const sessionActiveRef = useRef(false);
  const stopRequestedRef = useRef(false);
  const errorReportedRef = useRef(false);
  const lastSpeechAtRef = useRef(0);
  const committedTranscriptRef = useRef('');
  const currentFinalRef = useRef('');
  const currentInterimRef = useRef('');
  const finalizeSessionRef = useRef<() => void>(() => undefined);

  // 用 ref 保存最新 callback，避免 callback 改變時反覆建立 SpeechRecognition 實例。
  const callbacksRef = useRef({ onResult, onError, onListeningChange });

  // null 代表尚未完成瀏覽器端能力檢查。
  const [isSupported, setIsSupported] = useState<boolean | null>(null);

  // 每次 render 都同步最新回呼，事件處理器便不會抓到舊狀態（stale closure）。
  useEffect(() => {
    callbacksRef.current = { onResult, onError, onListeningChange };
  }, [onResult, onError, onListeningChange]);

  // 元件掛載時建立一次辨識器，卸載時中止並清理。
  useEffect(() => {
    // 優先採用標準名稱，並相容 Chrome 的 webkit 前綴版本。
    const Recognition = window.SpeechRecognition ?? window.webkitSpeechRecognition;

    // 延後 setState，避免在 effect 建立過程中同步更新狀態。
    const supportTimer = window.setTimeout(() => setIsSupported(Boolean(Recognition)), 0);
    if (!Recognition) return;

    const recognition = new Recognition();

    /** 清除單一計時器，讓所有結束路徑都能共用相同清理流程。 */
    const clearTimer = (timerRef: typeof silenceTimerRef) => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = null;
    };

    /** 合併前一輪與本輪辨識文字，同時去除連續空白。 */
    const getTranscript = () => [committedTranscriptRef.current, currentFinalRef.current, currentInterimRef.current]
      .filter(Boolean).join(' ').replace(/\s+/g, ' ').trim();

    /** 瀏覽器若自行結束辨識，先保存本輪文字，重啟後才不會遺失前半句。 */
    const commitCurrentRound = () => {
      const currentText = [currentFinalRef.current, currentInterimRef.current].filter(Boolean).join(' ').trim();
      if (currentText) committedTranscriptRef.current = [committedTranscriptRef.current, currentText].filter(Boolean).join(' ').trim();
      currentFinalRef.current = '';
      currentInterimRef.current = '';
    };

    /** 真正結束整段收音時，只送出一次累積完成的問題。 */
    const finalizeSession = () => {
      if (!sessionActiveRef.current) return;
      sessionActiveRef.current = false;
      clearTimer(silenceTimerRef);
      clearTimer(restartTimerRef);
      callbacksRef.current.onListeningChange?.(false);

      const transcript = getTranscript();
      traceRef.current?.event('finalized', { hasTranscript: Boolean(transcript) });
      traceRef.current?.finish(transcript ? 'recognized' : 'empty');
      if (transcript) callbacksRef.current.onResult(transcript);
      else if (!errorReportedRef.current) callbacksRef.current.onError('沒有辨識到語音，請再說一次。');
    };
    finalizeSessionRef.current = finalizeSession;

    // First text may arrive later than device startup. Keep its 4-second
    // deadline separate from the existing 2-second pause after text arrives.
    const waitTimeout = () => getTranscript() ? SPEECH_SILENCE_TIMEOUT : SPEECH_INITIAL_WAIT_TIMEOUT;

    /** 首段文字最多等 4 秒；收到文字後，沿用原本 2 秒停頓計時。 */
    const scheduleSilenceStop = () => {
      clearTimer(silenceTimerRef);
      const elapsed = Date.now() - lastSpeechAtRef.current;
      const remaining = Math.max(0, waitTimeout() - elapsed);
      traceRef.current?.event('silence_scheduled', { remainingMs: remaining, hasTranscript: Boolean(getTranscript()) });
      silenceTimerRef.current = window.setTimeout(() => {
        if (!sessionActiveRef.current) return;
        traceRef.current?.event('silence_stop', { hasTranscript: Boolean(getTranscript()) });
        stopRequestedRef.current = true;
        try { recognition.stop(); }
        catch { finalizeSession(); }
      }, remaining);
    };

    recognition.lang = SPEECH_RECOGNITION_LANGUAGE;
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onaudiostart = () => traceRef.current?.event('audiostart');
    recognition.onaudioend = () => traceRef.current?.event('audioend');
    recognition.onsoundstart = () => traceRef.current?.event('soundstart');
    recognition.onsoundend = () => traceRef.current?.event('soundend');
    recognition.onspeechstart = () => traceRef.current?.event('speechstart');
    recognition.onspeechend = () => traceRef.current?.event('speechend');
    recognition.onstart = () => {
      if (!sessionActiveRef.current) return;
      traceRef.current?.event('start');
      callbacksRef.current.onListeningChange?.(true);
      scheduleSilenceStop();
    };
    recognition.onresult = (event) => {
      if (!sessionActiveRef.current) return;
      let finalText = '';
      let interimText = '';
      for (const result of Array.from(event.results)) {
        const text = result[0]?.transcript?.trim() ?? '';
        if (!text) continue;
        if (result.isFinal) finalText = [finalText, text].filter(Boolean).join(' ');
        else interimText = [interimText, text].filter(Boolean).join(' ');
      }

      traceRef.current?.event('result', { hasTranscript: Boolean(finalText || interimText), hasFinal: Boolean(finalText) });
      currentFinalRef.current = finalText;
      currentInterimRef.current = interimText;
      if (finalText || interimText) {
        lastSpeechAtRef.current = Date.now();
        scheduleSilenceStop();
      }
    };
    recognition.onerror = (event) => {
      if (!sessionActiveRef.current) return;
      traceRef.current?.event('error', { errorCode: event.error });
      // Chrome 偶爾會用 no-speech 結束其中一輪；整段安靜期限尚未到時交由 onend 重啟。
      if (event.error === 'aborted' || event.error === 'no-speech') return;
      traceRef.current?.finish('error');
      errorReportedRef.current = true;
      sessionActiveRef.current = false;
      clearTimer(silenceTimerRef);
      clearTimer(restartTimerRef);
      callbacksRef.current.onListeningChange?.(false);
      callbacksRef.current.onError(getFriendlyError(event.error));
    };
    recognition.onend = () => {
      traceRef.current?.event('end');
      if (!sessionActiveRef.current) return;

      const silenceElapsed = Date.now() - lastSpeechAtRef.current;
      if (stopRequestedRef.current || silenceElapsed >= waitTimeout()) {
        finalizeSession();
        return;
      }

      // 瀏覽器可能比設定期限更早關閉辨識；保留文字並短暫重啟，使用者狀態仍維持聆聽中。
      commitCurrentRound();
      clearTimer(restartTimerRef);
      traceRef.current?.event('restart_scheduled');
      restartTimerRef.current = window.setTimeout(() => {
        if (!sessionActiveRef.current) return;
        traceRef.current?.event('restart_called');
        try { recognition.start(); }
        catch {
          errorReportedRef.current = true;
          sessionActiveRef.current = false;
          clearTimer(silenceTimerRef);
          clearTimer(restartTimerRef);
          callbacksRef.current.onListeningChange?.(false);
          traceRef.current?.finish('error');
          callbacksRef.current.onError('語音辨識中斷，請再試一次。');
        }
      }, 120);
    };
    recognitionRef.current = recognition;

    return () => {
      traceRef.current?.event('unmounted');
      traceRef.current?.finish('cancelled');
      window.clearTimeout(supportTimer);
      sessionActiveRef.current = false;
      clearTimer(silenceTimerRef);
      clearTimer(restartTimerRef);
      recognition.abort();
      recognitionRef.current = null;
      finalizeSessionRef.current = () => undefined;
    };
  }, []);

  /** 直接啟動辨識，由瀏覽器處理權限，避免先開再關麥克風造成裝置交接。 */
  const startListening = useCallback(async () => {
    traceRef.current?.finish('cancelled');
    const trace = recognitionDiagnostics.start();
    traceRef.current = trace;
    trace.event('requested');
    if (!recognitionRef.current) {
      trace.event('unsupported'); trace.finish('error');
      onError('此瀏覽器不支援語音辨識，建議使用最新版 Chrome 或 Edge。');
      return false;
    }

    if (!window.isSecureContext) {
      trace.event('unsupported'); trace.finish('error');
      onError('目前頁面無法要求麥克風權限，請用 Chrome 或 Edge 開啟 localhost／HTTPS 網址。');
      return false;
    }

    try {
      // 每次新的辨識工作都要重設旗標，避免沿用上一次的結果。
      committedTranscriptRef.current = '';
      currentFinalRef.current = '';
      currentInterimRef.current = '';
      errorReportedRef.current = false;
      stopRequestedRef.current = false;
      sessionActiveRef.current = true;
      lastSpeechAtRef.current = Date.now();
      trace.event('start_called');
      recognitionRef.current.start();
      return true;
    } catch {
      sessionActiveRef.current = false;
      trace.finish('error');
      onError('語音辨識尚未準備好，請稍後再試。');
      return false;
    }
  }, [onError]);

  /** 手動結束時沿用已累積文字；如果辨識器正在重啟空窗則直接完成。 */
  const stopListening = useCallback(() => {
    if (!sessionActiveRef.current) return;
    traceRef.current?.event('manual_stop');
    stopRequestedRef.current = true;
    try { recognitionRef.current?.stop(); }
    catch { finalizeSessionRef.current(); }
  }, []);

  const cancelListening = useCallback(() => {
    if (!sessionActiveRef.current) return;
    sessionActiveRef.current = false;
    for (const timer of [silenceTimerRef, restartTimerRef]) {
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = null;
    }
    traceRef.current?.finish('cancelled');
    traceRef.current = null;
    recognitionRef.current?.abort();
  }, []);

  return { isSupported, startListening, stopListening, cancelListening };
}
