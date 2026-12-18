import assert from 'node:assert/strict';
import test from 'node:test';

import { accumulateToken, api, streamChat, stripWorkbenchBlocks } from '../src/api.js';

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

test('api preserves fetch options and lets explicit headers take precedence', async t => {
  let request;
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    request = { path, options };
    return jsonResponse({ ok: true });
  });
  const controller = new AbortController();
  const result = await api('/example', {
    method: 'POST',
    body: '{"value":1}',
    signal: controller.signal,
    headers: { 'Content-Type': 'application/vnd.myst+json', 'X-Test': 'yes' },
  });
  assert.deepEqual(result, { ok: true });
  assert.equal(request.path, '/api/example');
  assert.equal(request.options.method, 'POST');
  assert.equal(request.options.body, '{"value":1}');
  assert.equal(request.options.signal, controller.signal);
  assert.deepEqual(request.options.headers, {
    'Content-Type': 'application/vnd.myst+json',
    'X-Test': 'yes',
  });
});

test('api exposes structured server errors', async t => {
  t.mock.method(globalThis, 'fetch', async () => jsonResponse({ detail: 'Invalid scene' }, 400));
  await assert.rejects(api('/scenes/validate', { method: 'POST' }), error => {
    assert.equal(error.message, 'Invalid scene');
    assert.equal(error.status, 400);
    return true;
  });
});

test('token accumulation supports deltas and decoder replacement events', () => {
  let text = accumulateToken('', { text: 'hel', replace: false });
  text = accumulateToken(text, { text: 'lo', replace: false });
  assert.equal(text, 'hello');
  text = accumulateToken(text, { text: 'hello world', replace: true });
  assert.equal(text, 'hello world');
  text = accumulateToken(text, { text: '!', replace: false });
  assert.equal(text, 'hello world!');
  assert.equal(accumulateToken('prefix', { text: null }), 'prefix');
});

test('workbench artifacts are hidden without removing ordinary code', () => {
  const source = 'Before\n```myst-plan\n1. Check\n```\n```python\nprint("ok")\n```\n```myst-scene\n{}\n```\n```MYST-TOOL\n{"name":"myst_calculate"}\n```\nAfter';
  const cleaned = stripWorkbenchBlocks(source);
  assert.equal(cleaned, 'Before\n\n```python\nprint("ok")\n```\n\nAfter');
});

test('SSE parser handles split chunks, CRLF, replacement tokens, and a final frame', async t => {
  const frames = [
    'event: token\r\ndata: {"text":"hel","replace":false}\r\n\r\n',
    'event: token\ndata: {"text":"hello","replace":true}\n\n',
    'event: verifying\ndata: {"verification_id":"abc"}\n\n',
    'event: done\ndata: {"text":"hello","display_text":"hello"}',
  ];
  const bytes = new TextEncoder().encode(frames.join(''));
  const cuts = [1, 7, 29, 63, 101, bytes.length];
  let offset = 0;
  const chunks = cuts.map(end => {
    const chunk = bytes.slice(offset, end);
    offset = end;
    return chunk;
  });
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  }), { status: 200 }));
  const events = [];
  await streamChat({ content: 'hello' }, event => events.push(event), new AbortController().signal);
  assert.deepEqual(events.map(event => event.event), ['token', 'token', 'verifying', 'done']);
  assert.equal(accumulateToken('', events[0]), 'hel');
  assert.equal(accumulateToken('hel', events[1]), 'hello');
  assert.equal(events[2].verification_id, 'abc');
  assert.equal(events[3].display_text, 'hello');
});
