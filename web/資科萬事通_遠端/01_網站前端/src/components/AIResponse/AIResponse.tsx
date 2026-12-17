/** 顯示目前 AI 回答；key 改變時會重新建立節點，以重新播放進場動畫。 */
export default function AIResponse({ answer }: { answer: string }) {
  if (!answer.trim()) return null;
  // aria-live="polite" 讓螢幕閱讀器在不打斷目前內容的情況下讀出新回答。
  return <div className="ai-response" aria-live="polite"><span className="ai-response__mark" aria-hidden="true">資科萬事通</span><p className="ai-response__line" key={answer}>{answer}</p></div>;
}
