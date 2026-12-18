function errorFromBody(body, fallback) {
  const detail = body?.detail;
  const message = typeof detail === 'string' ? detail : detail?.message || (detail ? JSON.stringify(detail) : fallback);
  const error = new Error(message || fallback);
  error.verification = body?.verification || detail?.verification;
  return error;
}

export async function api(path, options = {}) {
  const { headers, ...fetchOptions } = options;
  const response = await fetch(`/api${path}`, {
    ...fetchOptions,
    headers: { 'Content-Type': 'application/json', ...(headers || {}) },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = errorFromBody(body, `${response.status} ${response.statusText}`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

export function stripWorkbenchBlocks(text) {
  return String(text || '')
    .replace(/```myst-(?:plan|test|check|scene|tool)[ \t]*\r?\n[\s\S]*?```/gi, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function accumulateToken(content, event) {
  const text = typeof event.text === 'string' ? event.text : '';
  return event.replace ? text : String(content || '') + text;
}

function parseFrame(frame, onEvent) {
  const lines = frame.split(/\r?\n/);
  const event = lines.find(line => line.startsWith('event:'))?.slice(6).trim() || 'message';
  const data = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n');
  if (!data) return;
  try {
    onEvent({ ...JSON.parse(data), event });
  } catch {
    onEvent({ event: 'error', detail: 'The local server sent an invalid verification event.' });
  }
}

export async function streamChat(payload, onEvent, signal) {
  const response = await fetch('/api/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload), signal,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = errorFromBody(body, `Chat failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  if (!response.body) throw new Error('Streaming is not supported by this browser.');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() || '';
    for (const frame of frames) if (frame.trim()) parseFrame(frame, onEvent);
    if (done) break;
  }
  if (buffer.trim()) parseFrame(buffer, onEvent);
}
