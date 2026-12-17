/** 使用者問題顯示在畫面上的毫秒數。 */
export const USER_QUESTION_DISPLAY_TIME = 4000;
/** 前端等待 /api/chat 回答的最長毫秒數。 */
export const CHAT_API_TIMEOUT = 60000;
/** 是否使用瀏覽器 SpeechSynthesis 朗讀 AI 回答。 */
export const ENABLE_TTS = true;
/** 是否顯示供開發與無麥克風環境使用的文字測試欄。 */
export const ENABLE_TEXT_TEST_INPUT = true;
/** 文字送出後，模擬「正在聆聽」動畫的時間。 */
export const TEXT_INPUT_LISTENING_PREVIEW_TIME = 1000;
/** Web Speech API 的辨識語系。 */
export const SPEECH_RECOGNITION_LANGUAGE = 'zh-TW';
/** 使用者停止說話多久後，自動結束本次收音並送出問題。 */
export const SPEECH_SILENCE_TIMEOUT = 2000;
/** 語音合成的朗讀語系。 */
export const TTS_LANGUAGE = 'zh-TW';
/** 語音合成速度；1 為正常速度。 */
export const TTS_RATE = 0.98;
/** 語音合成音高；1 為預設音高。 */
export const TTS_PITCH = 1;

/** 回答播放或文字字幕流程結束後，最後一句字幕額外保留的時間。 */
export const ANSWER_SUBTITLE_HIDE_DELAY = 2000;

/** 辨識啟動後，第一段辨識文字出現前的等待上限。 */
export const SPEECH_INITIAL_WAIT_TIMEOUT = 4000;
