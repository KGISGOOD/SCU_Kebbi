import { attachSilentCaptionParts, normalizeSentencePunctuation } from '@/src/services/speechText';

/** Keep line breaks until numbered items have been separated. */
function cleanMarkdown(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, '程式碼內容請看畫面。')
    .replace(/https?:\/\/\S+/g, '連結請看畫面。')
    .replace(/[*_~`>#]/g, '')
    .replace(/^\s*[-+•]\s+/gm, '')
    .replace(/\r\n?/g, '\n');
}

function prepareText(text: string): string {
  const joined = text.split(/\s*\n+\s*/).map(line => line.trim()).filter(Boolean).reduce((previous, line) => {
    if (!previous) return line;
    const alreadySeparated = /[，,、；;：:。.!?！？][」』”’"'）》】]*$/.test(previous)
      || /^[，,、；;：:。.!?！？」』”’）》】]/.test(line);
    return previous + (alreadySeparated ? '' : '，') + line;
  }, '');
  return normalizeSentencePunctuation(joined)
    .replace(/([\u3400-\u9fff])\s+(?=[\u3400-\u9fff])/g, '$1')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

const MAX_SUBTITLE_LENGTH = 32;

function splitLongSentence(sentence: string): string[] {
  if (sentence.length <= MAX_SUBTITLE_LENGTH) return [sentence];
  // Enumeration commas (、) remain inside a caption.
  const clauses = sentence.match(/[^，,；;：:]+(?:[，,；;：:]+|$)/g)
    ?.map(clause => clause.trim()).filter(Boolean) ?? [sentence];
  if (clauses.length === 1) return [sentence];
  const subtitles: string[] = [];
  let current = '';
  for (const clause of clauses) {
    const space = current !== '' && /[,;:]$/.test(current) && /^[A-Za-z0-9]/.test(clause);
    const combined = `${current}${space ? ' ' : ''}${clause}`;
    if (current && combined.length > MAX_SUBTITLE_LENGTH) {
      subtitles.push(current); current = clause;
    } else current = combined;
  }
  if (current) subtitles.push(current);
  return subtitles;
}

// Exclude decimals/version numbers such as 1.2 and 4.0. A marker is only
// considered at a text boundary; the separator remains with the prior item.
const ITEM_PREFIX = /^(?:\d{1,3}[.．、)）](?!\d)|[（(]\d{1,3}[)）])\s*/;
function listBlocks(text: string): string[] {
  const marker = /(^|\n[ \t]*|[。！？!?；;：:，,][ \t]*|[ \t]+)(?:\d{1,3}[.．、)）](?!\d)|[（(]\d{1,3}[)）])/g;
  const starts = [0];
  for (const match of text.matchAll(marker)) {
    const start = match.index! + match[1].length;
    if (start > starts[starts.length - 1]) starts.push(start);
  }
  return starts.map((start, index) => text.slice(start, starts[index + 1]).trim()).filter(Boolean);
}

/** Numbered markers and the first words of their item share one audio bookmark. */
export function splitIntoSubtitleSentences(text: string): string[] {
  const captions: string[] = [];
  for (const block of listBlocks(cleanMarkdown(text))) {
    const marker = block.match(ITEM_PREFIX)?.[0].trim() ?? '';
    const prepared = prepareText(marker ? block.slice(block.match(ITEM_PREFIX)![0].length) : block);
    if (!prepared) continue; // An empty list item has no content to present or speak.
    const sentences = typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function'
      ? Array.from(new Intl.Segmenter('zh-TW', { granularity: 'sentence' }).segment(prepared), item => item.segment.trim())
      : (prepared.match(/[^。！？!?]+(?:[。！？!?]+[」』》）】"'”’]*)?/g) ?? [prepared]).map(item => item.trim());
    const parts = attachSilentCaptionParts(sentences.filter(Boolean));
    if (marker && parts.length) parts[0] = `${marker} ${parts[0]}`;
    captions.push(...parts.flatMap(splitLongSentence));
  }
  return attachSilentCaptionParts(captions);
}
