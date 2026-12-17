/** Web Speech 沒有標準性別欄位；只比對已知中文男聲，避免意外選回女聲。 */
const MALE_VOICES = [/YunJhe/i, /Zhiwei/i, /Yunxi/i, /Yunyang/i, /Yunjian/i, /Kangkang/i];
export function selectMaleChineseVoice(voices: readonly SpeechSynthesisVoice[]) {
  const chinese = voices.filter(voice => /^(zh|cmn)(-|_)/i.test(voice.lang));
  for (const name of MALE_VOICES) {
    const match = chinese.find(voice => name.test(voice.name));
    if (match) return match;
  }
  return undefined;
}

/** 等待非同步載入的男聲清單，而不是在清單尚未就緒時使用預設女聲。 */
export async function waitForMaleChineseVoice(): Promise<SpeechSynthesisVoice | undefined> {
  const synth = window.speechSynthesis;
  const immediate = selectMaleChineseVoice(synth.getVoices());
  if (immediate) return immediate;
  return new Promise(resolve => {
    const complete = (voice?: SpeechSynthesisVoice) => {
      clearTimeout(timer); synth.removeEventListener('voiceschanged', changed); resolve(voice);
    };
    const changed = () => { const voice = selectMaleChineseVoice(synth.getVoices()); if (voice) complete(voice); };
    const timer = window.setTimeout(() => complete(selectMaleChineseVoice(synth.getVoices())), 1800);
    synth.addEventListener('voiceschanged', changed);
    changed();
  });
}
