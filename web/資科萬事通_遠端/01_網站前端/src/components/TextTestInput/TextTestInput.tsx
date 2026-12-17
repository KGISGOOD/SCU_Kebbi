'use client';

import { useState, type FormEvent } from 'react';

/** 文字測試欄由父層控制可用狀態，送出時只回傳清理後的問題字串。 */
type Props = {
  disabled: boolean;
  speechUnavailable: boolean;
  onSubmit: (question: string) => void;
};

/**
 * 開發與備援用文字輸入元件。它讓沒有麥克風的環境也能測試完整的
 * listening → processing → speaking 動畫與 API 流程。
 */
export default function TextTestInput({ disabled, speechUnavailable, onSubmit }: Props) {
  // 受控輸入：React state 是 input 顯示值的唯一來源。
  const [value, setValue] = useState('');

  /** 阻止表單刷新頁面、排除空白與禁用狀態，送出後清空輸入欄。 */
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const question = value.trim();
    if (!question || disabled) return;
    onSubmit(question);
    setValue('');
  };

  return (
    <form className="text-test" onSubmit={handleSubmit}>
      <div className="text-test__heading">
        <span>文字輸入</span>
        <small>{speechUnavailable ? '麥克風目前不可用，請先用文字測試' : '與人物對話'}</small>
      </div>
      <div className="text-test__controls">
        {/* 視覺上隱藏但保留給螢幕閱讀器的欄位名稱。 */}
        <label className="sr-only" htmlFor="motion-test-question">輸入測試問題</label>
        <input
          id="motion-test-question"
          type="text"
          value={value}
          onChange={(event) => setValue(event.target.value)}
          placeholder="輸入你想詢問的問題…"
          disabled={disabled}
          maxLength={300}
          autoComplete="off"
        />
        <button type="submit" disabled={disabled || !value.trim()}>送出</button>
      </div>
    </form>
  );
}
