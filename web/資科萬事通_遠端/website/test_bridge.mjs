import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { webcrypto } from 'node:crypto';
import vm from 'node:vm';
import test from 'node:test';

const code = await readFile(new URL('./static/website/django_bridge.js', import.meta.url), 'utf8');
function bridge(fetch) {
  const location = new URL('https://site.test/');
  const window = { fetch, location, crypto: webcrypto };
  vm.runInNewContext(code, { window, document: { cookie: 'csrftoken=fixture-csrf' },
                            Request, Response, Headers, URL, Uint8Array, Map });
  return window.fetch;
}
test('same-origin unsafe APIs get CSRF and chat request IDs', async () => {
  const sent = [];
  const fetch = bridge(async request => { sent.push(request); return new Response('{}'); });
  await fetch('/api/chat', { method: 'POST', body: JSON.stringify({ message: '繁體中文' }) });
  assert.equal(sent[0].headers.get('X-CSRFToken'), 'fixture-csrf');
  assert.match(sent[0].headers.get('X-Request-ID'), /^[0-9a-f-]{36}$/);
  assert.equal((await sent[0].json()).message, '繁體中文');
  await fetch('/api/speech/warm', { method: 'POST' });
  assert.equal(sent[1].headers.get('X-CSRFToken'), 'fixture-csrf');
});
test('concurrent duplicate chat submits share one POST and preserve answers', async () => {
  let release, calls = 0;
  const fetch = bridge(() => { calls++; return new Promise(resolve => { release = resolve; }); });
  const options = { method: 'POST', body: '{"message":"同一個問題"}' };
  const first = fetch('/api/chat', options), second = fetch('/api/chat', options);
  for (let i = 0; i < 100 && !release; i++) await new Promise(resolve => setTimeout(resolve, 1));
  await new Promise(resolve => setTimeout(resolve, 10));
  assert.equal(calls, 1);
  release(new Response('{"answer":" 完整回答。 "}'));
  assert.deepEqual(await (await first).json(), { answer: ' 完整回答。 ' });
  assert.deepEqual(await (await second).json(), { answer: ' 完整回答。 ' });
});
test('GET and external requests never receive CSRF or private request IDs', async () => {
  const sent = [];
  const fetch = bridge(async request => { sent.push(request); return new Response('{}'); });
  await fetch('/api/speech');
  await fetch('https://external.test/api/chat', { method: 'POST', body: '{}' });
  for (const request of sent) {
    assert.equal(request.headers.get('X-CSRFToken'), null);
    assert.equal(request.headers.get('X-Request-ID'), null);
  }
});
