import type { CSSProperties } from 'react';
import { USER_QUESTION_DISPLAY_TIME } from '@/src/config/settings';

/** 顯示最近一次使用者問題，並把 JS 設定的顯示時間同步給 CSS 動畫。 */
export default function UserQuestion({ question }: { question: string }) {
  // 自訂 CSS 變數不在 React 內建型別中，因此明確斷言為 CSSProperties。
  const style = { '--question-duration': `${USER_QUESTION_DISPLAY_TIME}ms` } as CSSProperties;
  return <p className="user-question" style={style} aria-live="polite"><span>你說</span>{question}</p>;
}
