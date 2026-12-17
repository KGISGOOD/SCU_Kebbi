/**
 * 補上部分瀏覽器 Web Speech API 尚未完整提供的 TypeScript 全域型別。
 * 這個檔案只有型別宣告，不會產生任何瀏覽器端 JavaScript。
 */
interface SpeechRecognitionEvent extends Event {
  /** 本次事件從 results 的哪個索引開始更新。 */
  readonly resultIndex: number;
  /** 語音辨識候選結果集合。 */
  readonly results: SpeechRecognitionResultList;
}

/** Web Speech API 回報的辨識錯誤。 */
interface SpeechRecognitionErrorEvent extends Event {
  readonly error: string;
  readonly message: string;
}

/** 瀏覽器語音辨識實例會用到的設定、事件與控制方法。 */
interface SpeechRecognition extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onstart: (() => void) | null;
  onaudiostart: (() => void) | null;
  onaudioend: (() => void) | null;
  onsoundstart: (() => void) | null;
  onsoundend: (() => void) | null;
  onspeechstart: (() => void) | null;
  onspeechend: (() => void) | null;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

/** 讓程式可以用 new Recognition() 建立辨識器。 */
interface SpeechRecognitionConstructor { new (): SpeechRecognition; }

/**
 * Chrome 曾以 webkit 前綴提供 API，因此同時宣告標準與相容名稱。
 * 問號表示瀏覽器可能不支援這項功能。
 */
interface Window {
  SpeechRecognition?: SpeechRecognitionConstructor;
  webkitSpeechRecognition?: SpeechRecognitionConstructor;
}
