'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import AIResponse from '@/src/components/AIResponse/AIResponse';
import Avatar from '@/src/components/Avatar/Avatar';
import ApiUsagePanel from '@/src/components/ApiUsagePanel';
import ErrorNotice from '@/src/components/ErrorNotice/ErrorNotice';
import MicrophoneButton from '@/src/components/MicrophoneButton/MicrophoneButton';
import UserQuestion from '@/src/components/UserQuestion/UserQuestion';
import TextTestInput from '@/src/components/TextTestInput/TextTestInput';
import { ENABLE_TEXT_TEST_INPUT } from '@/src/config/settings';
import { PROFESSORS, type CharacterLoadPhase, type ProfessorId } from '@/src/config/character';
import { useAssistantController } from '@/src/hooks/useAssistantController';

type Selection = {
  id: ProfessorId;
  phase: CharacterLoadPhase;
  switching: boolean;
  returnTo?: ProfessorId;
  failed?: ProfessorId;
};

export default function Home() {
  const assistant = useAssistantController();
  const [toolsOpen, setToolsOpen] = useState(false);
  const [selection, setSelection] = useState<Selection>({ id: 'chi', phase: 'loading', switching: false });
  const textPanel = useRef<HTMLDivElement>(null);
  const keyboardButton = useRef<HTMLButtonElement>(null);
  const isBusy = assistant.status === 'processing' || assistant.status === 'speaking';
  const character = PROFESSORS[selection.id];
  const alternate = Object.values(PROFESSORS).find((professor) => professor.id !== selection.id);
  const characterLoading = selection.phase === 'loading' || selection.phase === 'preparing';

  const onCharacterPhase = useCallback((id: ProfessorId, phase: CharacterLoadPhase) => {
    setSelection((current) => {
      if (id !== current.id || phase === current.phase) return current;
      if (phase === 'error' && current.returnTo) {
        return { id: current.returnTo, phase: 'loading', switching: true, failed: id };
      }
      if (phase === 'ready' || phase === 'error') {
        return { id, phase, switching: false, failed: current.failed };
      }
      return { ...current, phase };
    });
  }, []);

  const switchProfessor = () => {
    if (characterLoading || !alternate) return;
    assistant.resetForCharacterSwitch();
    setSelection({
      id: alternate.id, phase: 'loading', switching: true,
      returnTo: selection.phase === 'ready' ? character.id : undefined,
    });
  };

  useEffect(() => {
    if (toolsOpen) textPanel.current?.querySelector('input')?.focus();
  }, [toolsOpen]);

  return (
    <main className="assistant-shell">
      <div className="ambient ambient--one" aria-hidden="true" /><div className="ambient ambient--two" aria-hidden="true" />
      <header className="app-header">
        <details className="about-character">
          <summary>關於與授權</summary>
          <div className="about-character__panel">
            <strong>角色資源</strong>
            <p><a href={character.sourceUrl} target="_blank" rel="noreferrer">{character.name}</a></p>
            <p>作者：<a href={character.sourceUrl} target="_blank" rel="noreferrer">{character.author}</a> · <a href={character.sourceUrl} target="_blank" rel="noreferrer">{character.license}</a></p>
            <p>沿用教授貼圖與 Mixamo 骨架，新增嘴型與眨眼。<a href={character.sourceUrl} target="_blank" rel="noreferrer">完整來源與修改說明</a></p>
          </div>
        </details>
        <div className="system-badge"><i /> V6 · 8001</div>
      </header>

      <div className="experience" id="top">
        <div className="stage-heading">
          <h1>資科萬事通</h1>
          <p className="stage-heading__tagline">帶你快速認識資料科學系</p>
          {alternate && (<button type="button" className="professor-switch" data-professor={character.id}
            aria-label={`${character.id} ${character.name}，切換至 ${alternate.id} ${alternate.name}`}
            title={`切換至 ${alternate.name}`} disabled={characterLoading} onClick={switchProfessor}>
            {character.id}
            <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M2.5 5.5h11m-3-3 3 3-3 3M13.5 10.5h-11m3-3-3 3 3 3" />
            </svg>
          </button>)}
          {selection.failed && (
            <p className="professor-switch__notice" role="status">
              {PROFESSORS[selection.failed].name}載入失敗
              {selection.phase === 'ready' ? `，已切回${character.name}。` : '。'}
            </p>
          )}
        </div>
        <Avatar character={character} state={assistant.avatarState} toolsOpen={toolsOpen} onPhaseChange={onCharacterPhase} />

        <div className="subtitle-controls">
          <section className="conversation-stage" aria-label="對話內容">
            <div className="question-slot">{assistant.isQuestionVisible && <UserQuestion key={assistant.userQuestion} question={assistant.userQuestion} />}</div>
            <AIResponse answer={assistant.answer} />
          </section>

          {ENABLE_TEXT_TEST_INPUT && (
            <div id="text-input-panel" className="text-input-panel" ref={textPanel} hidden={!toolsOpen} onKeyDown={(event) => {
              if (event.key === 'Escape') { setToolsOpen(false); keyboardButton.current?.focus(); }
            }}>
              <TextTestInput disabled={selection.switching || assistant.status !== 'idle'} onSubmit={assistant.submitTextQuestion} speechUnavailable={assistant.isSpeechSupported === false} />
            </div>
          )}

          <div className="conversation-toolbar" role="group" aria-label="對話操作">
            {ENABLE_TEXT_TEST_INPUT ? (
              <button ref={keyboardButton} className="toolbar-button" type="button"
                aria-label={toolsOpen ? '隱藏文字輸入與動作預覽' : '顯示文字輸入與動作預覽'}
                title={'文字輸入、動作預覽與 V6 問答紀錄'}
                aria-expanded={toolsOpen}
                aria-controls={'text-input-panel character-preview-panel api-usage-panel'}
                onClick={() => setToolsOpen((open) => !open)}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <rect x="3" y="5" width="18" height="14" rx="2.5" /><path d="M7 9h.01M11 9h.01M15 9h.01M18 9h.01M7 12h.01M11 12h.01M15 12h.01M18 12h.01M8 15h8" />
                </svg>
              </button>
            ) : <span className="toolbar-spacer" aria-hidden="true" />}
            <MicrophoneButton status={assistant.status} disabled={selection.switching || assistant.isSpeechSupported === false || isBusy} onClick={assistant.toggleListening} onStop={assistant.stopAnswer} />
            <button className="toolbar-button" type="button" aria-label={assistant.isSoundEnabled ? '關閉聲音' : '開啟聲音'} title={assistant.isSoundEnabled ? '關閉聲音' : '開啟聲音（下次回答生效）'} aria-pressed={!assistant.isSoundEnabled} onClick={assistant.toggleSound}>
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M11 4 6 8H3v8h3l5 4V4Z" />
                {assistant.isSoundEnabled ? <><path d="M15 8a6 6 0 0 1 0 8" /><path d="M18 5a10 10 0 0 1 0 14" /></> : <path d="m16 9 6 6m0-6-6 6" />}
              </svg>
            </button>
          </div>
          <span className="sr-only" role="status">{assistant.isSoundEnabled ? '語音回答已開啟' : '語音回答已關閉，字幕仍會顯示'}</span>
          {assistant.error && <ErrorNotice message={assistant.error} onDismiss={assistant.dismissError} />}
        </div>
      </div>
      {(
        <div className="diagnostic-tools">
          <div id="character-preview-slot" />
          <ApiUsagePanel visible={toolsOpen} />
        </div>
      )}
      <footer className="app-footer"><span>VOICE-POWERED AI</span><span className="privacy-note"><i /> 語音僅用於本次辨識</span></footer>
    </main>
  );
}
