import { useEffect, useState } from 'react';
import type { QuestionStats } from '@/src/services/chatApi';

const duration = (s?: number) => typeof s === 'number' ? s.toFixed(3) + ' 秒' : '未提供';
const result = (v?: boolean) => v == null ? '未提供' : v ? '是' : '否';

export default function ApiUsagePanel({ visible }: { visible: boolean }) {
  const [snapshot, setSnapshot] = useState<{ total: number; successes: number; last?: QuestionStats }>({ total: 0, successes: 0 });
  useEffect(() => {
    const update = (event: Event) => {
      const last = (event as CustomEvent<QuestionStats>).detail;
      setSnapshot(state => ({ total: state.total + 1, successes: state.successes + Number(last.ok), last }));
    };
    window.addEventListener('v6-stats', update);
    return () => window.removeEventListener('v6-stats', update);
  }, []);
  if (!visible) return null;
  const { total, successes, last } = snapshot;
  return <details open className="usage-panel" id="api-usage-panel">
    <summary>V6 問答紀錄</summary>
    <section className="usage-provider">
      <header><strong>此分頁</strong><span>成功 {successes} / {total} 題</span></header>
      {last ? <table aria-label="最近一題的問答結果">
        <tbody>
          <tr><th scope="row">回答來源</th><td>{last.ok ? last.source || '未提供' : '請求失敗'}</td></tr>
          <tr><th scope="row">模式</th><td>{last.mode || '未提供'}</td></tr>
          <tr><th scope="row">FAQ 命中</th><td>{result(last.faq)}</td></tr>
          <tr><th scope="row">語意快取命中</th><td>{result(last.cache)}</td></tr>
          <tr><th scope="row">V6 處理</th><td>{duration(last.latency)}</td></tr>
          <tr><th scope="row">網站等候</th><td>{duration(last.duration)}</td></tr>
        </tbody>
      </table> : <p>送出問題後即可查看來源和耗時。</p>}
      {last?.stages && <details><summary>V6 分段計時（原始單位）</summary>
        {Object.entries(last.stages).map(([key, value]) => <p key={key}>{key}　{value}</p>)}
      </details>}
      <p className="usage-note">僅統計本分頁送出的問題，重新整理後歸零。</p>
    </section>
  </details>;
}
