import { SPEECH_SILENCE_TIMEOUT } from '@/src/config/settings';
import type { AssistantStatus } from '@/src/types/assistant';

/** 父元件決定目前狀態、是否禁用，以及按下後要執行的控制器動作。 */
type Props = { status: AssistantStatus; disabled: boolean; onClick: () => void; onStop?: () => void };

/** 每個狀態對應同時用於按鈕 aria-label 與畫面提示的文字。 */
const labels: Record<AssistantStatus, string> = { idle: '點擊開始對話', listening: `正在聆聽，說完停頓 ${SPEECH_SILENCE_TIMEOUT / 1000} 秒後送出`, processing: '資科萬事通正在思考', speaking: '資科萬事通正在回答' };

/** 根據助理狀態改變樣式與可操作性的麥克風主按鈕。 */
export default function MicrophoneButton({ status, disabled, onClick, onStop }: Props) {
  const canStop = Boolean(onStop) && (status === 'processing' || status === 'speaking');
  const label = canStop ? '停止回答' : labels[status];
  return (
    <div className="microphone-control">
      {/* aria-pressed 表達麥克風是否處於持續收音狀態。 */}
      <button className={`microphone-button microphone-button--${status}`} type="button" onClick={canStop ? onStop : onClick} disabled={canStop ? false : disabled} aria-label={label} aria-pressed={status === 'listening'}>
        {canStop ? <span aria-hidden="true" style={{ width: 17, height: 17, borderRadius: 3, background: 'currentColor' }} />
          : <><span className="microphone-button__pulse" aria-hidden="true" /><span className="microphone-icon" aria-hidden="true"><i /></span></>}
      </button>
      <p>{label}</p>
    </div>
  );
}
