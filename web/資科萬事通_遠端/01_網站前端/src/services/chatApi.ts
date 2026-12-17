import { CHAT_API_TIMEOUT } from '@/src/config/settings';
import type { InteractionTimer } from '@/src/services/interactionTiming';

export type QuestionStats = {
  source?: string;
  latency?: number;
  cache?: boolean;
  faq?: boolean;
  mode?: string;
  duration: number;
  ok: boolean;
  stages?: Record<string, number>;
};

// 每題只發送一次，避免網路中斷時重複計費。
export async function sendChatMessage(message: string, timing?: InteractionTimer): Promise<string> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), CHAT_API_TIMEOUT);
  const start = performance.now();
  let stats: Partial<QuestionStats> = {};
  let ok = false;
  try {
    timing?.info({ chatAttempts: 1 });
    const response = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }), signal: controller.signal, cache: 'no-store',
    });
    timing?.response('chat', response.status);
    const data = await response.json().catch(() => null);
    if (!response.ok || !data || typeof data.answer !== 'string' || !data.answer.trim()) {
      throw new Error(data?.error || '未收到有效的回答，請先確認 V6 狀態。');
    }
    stats = data.stats || {};
    ok = true;
    return data.answer.trim();
  } catch (error) {
    if (controller.signal.aborted) throw new Error('V6 回應逾時，請稍後再試。');
    if (error instanceof TypeError) throw new Error('網站連線中斷，請確認網站服務仍在執行。');
    throw error;
  } finally {
    window.clearTimeout(timeout);
    const detail: QuestionStats = { ...stats, ok, duration: (performance.now() - start) / 1000 };
    window.dispatchEvent(new CustomEvent('v6-stats', { detail }));
  }
}
