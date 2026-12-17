'use client';

import { useSyncExternalStore } from 'react';
import { SPEECH_INITIAL_WAIT_TIMEOUT, SPEECH_SILENCE_TIMEOUT } from '@/src/config/settings';
import { recognitionDiagnostics, EMPTY_RECOGNITION_MEASUREMENTS, type RecognitionEventName } from '@/src/services/recognitionDiagnostics';

const labels: Record<RecognitionEventName, string> = {
  requested: '按下開始', unsupported: '瀏覽器能力不足', permission_request: '要求麥克風', permission_granted: '取得麥克風',
  permission_error: '麥克風檢查失敗', preflight_stopped: '結束權限檢查收音', start_called: '呼叫辨識開始', start: '辨識服務開始',
  audiostart: '開始擷取音訊', audioend: '音訊擷取結束', soundstart: '偵測到聲音', soundend: '聲音事件結束',
  speechstart: '偵測到語音', speechend: '語音事件結束', result: '收到辨識結果', error: '辨識錯誤事件',
  silence_scheduled: '設定停止計時', silence_stop: '計時到期，呼叫停止', manual_stop: '手動停止', end: '辨識服務結束',
  restart_scheduled: '準備重啟辨識', restart_called: '呼叫辨識重啟', finalized: '完成本次收音', unmounted: '頁面清理',
};
const statuses = { running: '收音中', recognized: '取得文字', empty: '未取得文字', error: '錯誤', cancelled: '已取消' };

export default function RecognitionDiagnostics() {
  const records = useSyncExternalStore(recognitionDiagnostics.subscribe, recognitionDiagnostics.getSnapshot, () => EMPTY_RECOGNITION_MEASUREMENTS);
  const record = records[0];
  return <details style={{ borderTop: '1px solid #dce7f0', paddingTop: 8, marginTop: 10 }}>
    <summary>收音診斷</summary>
    <small>記錄最近 10 次收音的事件與時間，不保存錄音、辨識文字或裝置名稱。</small>
    <small>辨識啟動後，第一段文字最多等待 {SPEECH_INITIAL_WAIT_TIMEOUT / 1000} 秒；收到文字後，維持 {SPEECH_SILENCE_TIMEOUT / 1000} 秒沒有新文字就送出。</small>
    {!record ? <small>按主麥克風並說話後，會顯示實際事件順序。</small> : <>
      <small>第 {record.id} 次：{statuses[record.status]}{record.elapsedMs !== undefined ? `（${(record.elapsedMs / 1000).toFixed(2)} 秒）` : ''}</small>
      <table aria-label="收音事件時間" style={{ width: '100%', fontSize: 10, lineHeight: 1.6, marginTop: 6 }}>
        <tbody>{record.events.map((event, index) => <tr key={index}>
          <td>{labels[event.name]}
            {event.remainingMs !== undefined ? `（剩 ${(event.remainingMs / 1000).toFixed(2)} 秒）` : ''}
            {event.hasTranscript !== undefined ? event.hasTranscript ? '：有文字' : '：尚無文字' : ''}
            {event.trackMuted !== undefined ? event.trackMuted ? '：音軌暫無資料' : '：音軌未靜音' : ''}
            {event.errorCode ? `（${event.errorCode}）` : ''}
          </td>
          <td style={{ whiteSpace: 'nowrap', textAlign: 'right' }}>{(event.timeMs / 1000).toFixed(2)} 秒</td>
        </tr>)}</tbody>
      </table>
      <small>音軌未靜音不代表一定有說話；瀏覽器未回報聲音事件也不能單獨判定硬體故障。</small>
    </>}
    <pre data-recognition-report hidden>{JSON.stringify(records)}</pre>
  </details>;
}
