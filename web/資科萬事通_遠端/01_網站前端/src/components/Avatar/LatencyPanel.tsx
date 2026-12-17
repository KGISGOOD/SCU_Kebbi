'use client';

import { useState, useSyncExternalStore } from 'react';
import RecognitionDiagnostics from './RecognitionDiagnostics';
import { EMPTY_MEASUREMENTS, interactionTiming, phaseDuration, type TimingPhase } from '@/src/services/interactionTiming';
import { SPEECH_SILENCE_TIMEOUT, TEXT_INPUT_LISTENING_PREVIEW_TIME } from '@/src/config/settings';

const seconds = (ms?: number) => ms === undefined ? '—' : `${(ms / 1000).toFixed(2)} 秒`;
const labels: [TimingPhase, string][] = [
  ['ai', 'AI 回答（含檢索與傳輸）'], ['speechSettings', '語音設定確認'],
  ['synthesis', 'Azure 請求（含合成、傳輸及重試）'], ['audioPreparation', '音訊資料處理'],
  ['browserVoice', 'Windows 聲音準備'], ['playbackStart', '等待播放器開始'],
  ['startupBuffer', '首段條件式緩衝'],
];

export default function LatencyPanel() {
  const records = useSyncExternalStore(interactionTiming.subscribe, interactionTiming.getSnapshot, () => EMPTY_MEASUREMENTS);
  const [selected, setSelected] = useState(0);
  const record = records.find(item => item.id === selected) ?? records[0];
  const statuses = { running: '量測中', completed: '完成', cancelled: '已取消', error: '失敗', silent: '靜音' };
  const captionLead = record?.marks.audioStarted !== undefined && record.marks.captionUpdated !== undefined
    ? record.marks.audioStarted - record.marks.captionUpdated : undefined;
  const firstAzure = record?.details.speechBatches?.find(batch => batch.index === 0)?.azure;
  return (
    <>
    <details style={{ borderTop: '1px solid #dce7f0', paddingTop: 8, marginTop: 10 }}>
      <summary>耗時量測</summary>
      <small>從問題送出起算；語音停頓約 {SPEECH_SILENCE_TIMEOUT / 1000} 秒另計。文字測試的 {TEXT_INPUT_LISTENING_PREVIEW_TIME / 1000} 秒聆聽動畫也不包含在內。</small>
      {!record ? <small>完成一次問答後會顯示結果。</small> : <>
        <label style={{ display: 'block', marginTop: 6, fontSize: 11 }}>最近量測：
          <select aria-label="最近耗時量測" value={record.id} onChange={event => setSelected(Number(event.target.value))}>
            {records.map(item => <option key={item.id} value={item.id}>#{item.id} {item.source === 'voice' ? '語音' : '文字'}・{statuses[item.status]}</option>)}
          </select>
        </label>
        <small data-speech-provider={record.details.provider ?? 'none'}>
          本題語音：{record.details.provider === 'azure' ? 'Azure Speech' : record.details.provider === 'browser' ? '瀏覽器內建語音（備援）' : '尚未選擇／靜音'}
          {record.details.voice ? ` · ${record.details.voice}` : ''}
          {record.details.provider ? record.marks.audioStarted !== undefined ? ' · 已開始播放' : ' · 尚未開始播放' : ''}
        </small>
        <table aria-label="問答耗時明細" style={{ width: '100%', fontSize: 10, lineHeight: 1.6, marginTop: 6 }}>
          <tbody>
            {labels.filter(([phase]) => record.phases[phase]).map(([phase, label]) => <tr key={phase}>
              <td>{phase === 'synthesis' && (record.details.speechBatchCount ?? 1) > 1 ? '首段 Azure 請求（含傳輸及重試）' : label}</td><td style={{ whiteSpace: 'nowrap', textAlign: 'right' }}>{seconds(phaseDuration(record, phase))}</td>
            </tr>)}
            <tr><th style={{ textAlign: 'left' }}>送出至開口</th><td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>{seconds(record.marks.audioStarted)}</td></tr>
            <tr><td>字幕與開口時間差</td><td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>{seconds(captionLead === undefined ? undefined : Math.abs(captionLead))}</td></tr>
            {(record.details.speechBatchCount ?? 1) > 1 && <tr><td>最大切段等待</td><td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>{seconds(record.details.maximumTransitionGapMs)}</td></tr>}
          </tbody>
        </table>
        {firstAzure && <>
          <table aria-label="首段 Azure 細分耗時" style={{ width: '100%', fontSize: 10, lineHeight: 1.6, marginTop: 6 }}>
            <tbody>
              {([
                ['backendMs', '後端處理總時間'], ['acquireMs', '取得合成器'],
                ['firstAudioMs', 'SDK 首份音訊'], ['synthesisMs', 'SDK 完整合成'],
                ['serviceFirstByteMs', 'Azure 服務端首音訊等待'], ['networkMs', 'SDK 網路延遲'],
                ['encodingMs', '音訊編碼'],
              ] as const).filter(([key]) => firstAzure[key] !== undefined).map(([key, label]) => <tr key={key}>
                <td>{label}</td><td style={{ whiteSpace: 'nowrap', textAlign: 'right' }}>{seconds(firstAzure[key])}</td>
              </tr>)}
            </tbody>
          </table>
          <small>首段合成器重用：{firstAzure.connectionReused ? '是' : '否'}；合成開始時連線已就緒：{firstAzure.connectionReady ? '是' : '否'}；曾發出預先連線：{firstAzure.preconnected ? '是' : '否'}。</small>
          <small>Azure 細項有重疊，請勿相加；完整合成包含首份音訊等待。</small>
        </>}
        <small>AI 請求 {record.details.chatAttempts ?? 0} 次；Azure 合成請求 {record.details.synthesisAttempts ?? 0} 次；回答 {record.details.answerCharacters ?? 0} 字；音訊長度 {record.details.audioDurationSeconds?.toFixed(1) ?? '—'} 秒。</small>
        <small>請求狀態：AI {record.details.chatStatuses?.join(' → ') || '—'}；Azure {record.details.synthesisStatuses?.join(' → ') || '—'}。</small>
        {record.details.speechBatchCount && <small>語音分 {record.details.speechBatchCount} 段；重試 {Math.max(0, (record.details.synthesisAttempts ?? 0) - record.details.speechBatchCount)} 次。切段等待以播放器事件量測，不包含語音本身的句尾停頓。</small>}
        <small>僅保留本頁最近 10 次的時間、字數及狀態，不記錄對話內容。尚未播放或失敗時，開口時間顯示「—」。</small>
      </>}
      <pre data-latency-report hidden>{JSON.stringify(records)}</pre>
    </details>
    <RecognitionDiagnostics />
    </>
  );
}
