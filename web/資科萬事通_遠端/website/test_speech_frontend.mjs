/* Runs the actual TTS selector with transport/browser stand-ins, never Azure. */
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import vm from 'node:vm';

const root = fileURLToPath(new URL('../01_網站前端/', import.meta.url));
const packages = process.env.SCU_BUILD_DEPS || path.join(root, 'node_modules');
const esbuild = createRequire(path.join(packages, 'build.cjs'))('esbuild');
const stubs = {
  settings: `export const TTS_LANGUAGE='zh-TW', TTS_PITCH=1, TTS_RATE=.98;`,
  speechText: `export const buildSpokenSegments=c=>c.map((s,i)=>({spoken:s,subtitle:s,captionIndex:i}));`,
  subtitleText: `export const splitIntoSubtitleSentences=t=>[t];`,
  speechVoices: `export const waitForMaleChineseVoice=async()=>({name:'test-browser-voice'});`,
  speechPlayback: `export const clearSpeechTimeline=()=>{};export const setSpeechPlayback=s=>fixture.playback.push(s);`,
  speechCloud: `export const getSpeechServiceStatus=async()=>fixture.status;
    export async function playAzureSpeech(sentences,signal,events){fixture.azureCalls++;
      if(fixture.failAzure)throw Error('mock Azure failed');
      events.onReady(fixture.status.voice);events.onPlaying();events.onSubtitle(0);}`,
};
const built = await esbuild.build({entryPoints:[path.join(root,'src/services/textToSpeech.ts')],
  bundle:true,write:false,format:'cjs',platform:'browser',plugins:[{name:'mock-transports',setup(build){
    build.onResolve({filter:/^@\//}, args=>({path:args.path.split('/').at(-1),namespace:'fixture'}));
    build.onLoad({filter:/.*/,namespace:'fixture'},args=>({contents:stubs[args.path],loader:'js'}));
  }}]});
function player(configured, failAzure=false) {
  const fixture={status:{configured,voice:'zh-TW-YunJheNeural',message:'mock SDK unavailable'},
    failAzure,azureCalls:0,browserCalls:0,playback:[],details:{}};
  const context={fixture,module:{exports:{}},AbortController,DOMException,
    SpeechSynthesisUtterance:class {constructor(text){this.text=text;}},
    window:{speechSynthesis:{cancel(){},speak(utterance){fixture.browserCalls++;utterance.onstart?.();utterance.onend?.();}}}};
  vm.runInNewContext(built.outputFiles[0].text,context);
  const timing={info:details=>Object.assign(fixture.details,details),start:()=>()=>{},mark(){}};
  return {fixture,speak:provider=>context.module.exports.speakText('相同的回答文字。',undefined,provider,timing)};
}
test('configured Azure uses the original Azure player and records its actual voice', async()=>{
  const {fixture,speak}=player(true);await speak('auto');
  assert.equal(fixture.azureCalls,1);assert.equal(fixture.browserCalls,0);
  assert.equal(fixture.details.provider,'azure');assert.equal(fixture.details.voice,'zh-TW-YunJheNeural');
});
test('unconfigured Azure keeps browser fallback and explicitly records its provider', async()=>{
  const {fixture,speak}=player(false);await speak('auto');
  assert.equal(fixture.azureCalls,0);assert.equal(fixture.browserCalls,1);
  assert.equal(fixture.details.provider,'browser');assert.equal(fixture.details.voice,'test-browser-voice');
});
test('an Azure synthesis failure never silently switches to the browser', async()=>{
  const {fixture,speak}=player(true,true);await assert.rejects(speak('auto'),/mock Azure failed/);
  assert.equal(fixture.azureCalls,1);assert.equal(fixture.browserCalls,0);
});
test('explicit Azure audition cannot pass via browser fallback', async()=>{
  const {fixture,speak}=player(false);await assert.rejects(speak('azure'),/mock SDK unavailable/);
  assert.equal(fixture.azureCalls,0);assert.equal(fixture.browserCalls,0);
});
