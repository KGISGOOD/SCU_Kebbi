/** Collapse adjacent sentence punctuation while retaining the strongest intended pause. */
export function normalizeSentencePunctuation(text: string): string {
  return text.replace(/[，,、；;：:。.!?！？](?:[ \t]*[，,、；;：:。.!?！？])+/g, cluster =>
    cluster.match(/[。.!?！？]/g)?.at(-1) ?? cluster.match(/[；;]/g)?.at(-1)
      ?? cluster.match(/[：:]/g)?.at(-1) ?? cluster.replace(/[ \t]/g, '').at(-1)!);
}

/** Keep emoji in captions; do not send their Unicode names to either speech engine. */
export function prepareSpokenText(text: string): string {
  return normalizeSentencePunctuation(text
    // Emoji is too broad a Unicode property: it also includes ordinary digits.
    .replace(/[\p{Extended_Pictographic}\p{Regional_Indicator}]/gu, ' ')
    .replace(/[\p{Emoji_Modifier}\uFE0E\uFE0F\u200D\u20E3\u{E0020}-\u{E007F}]/gu, '')
    .replace(/[~～〜]+/g, '')
    .replace(/\s+([，。！？；：,.!?;:])/g, '$1')
    .replace(/([\u3400-\u9fff])\s+(?=[\u3400-\u9fff])/g, '$1')
    .replace(/\s{2,}/g, ' ')
    .trim());
}

export function hasSpokenContent(text: string): boolean {
  return /[\p{L}\p{N}]/u.test(text);
}

/** A standalone trailing emoji belongs to the preceding caption, not a silent audio chunk. */
export function attachSilentCaptionParts(parts: readonly string[]): string[] {
  const captions: string[] = [];
  let prefix = '';
  for (const part of parts) {
    if (!hasSpokenContent(prepareSpokenText(part))) {
      if (captions.length) captions[captions.length - 1] += ` ${part}`;
      else prefix += part;
    } else {
      captions.push(prefix ? `${prefix} ${part}` : part); prefix = '';
    }
  }
  if (prefix) captions.push(prefix);
  return captions;
}

export function buildSpokenSegments(captions: readonly string[]) {
  return captions.map((subtitle, captionIndex) => ({ subtitle, captionIndex, spoken: prepareSpokenText(subtitle) }))
    .filter(({ spoken }) => hasSpokenContent(spoken));
}
