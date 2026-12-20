// Reusable headless probe: open :8003 with localStorage blocked, report session list.
const PORT = 9222;
const BASE = 'http://127.0.0.1:' + PORT;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const res = await fetch(BASE + '/json/new?about:blank', { method: 'PUT' });
const tab = await res.json();
const ws = new WebSocket(tab.webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.exceptionThrown') {
    console.log('PAGE-EXC:', (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text || '').slice(0, 200));
  }
};
const send = (method, params) => new Promise((r, j) => {
  const i = ++id;
  pending.set(i, r);
  ws.send(JSON.stringify({ id: i, method, params: params || {} }));
  setTimeout(() => j(new Error('timeout ' + method)), 8000);
});
const evalJs = async (expr) => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  const res0 = r.result || {};
  if (res0.exceptionDetails) return 'EXC: ' + (res0.exceptionDetails.exception?.description || '').slice(0, 120);
  return res0.result ? res0.result.value : 'NOVAL';
};
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
await send('Runtime.enable');
await send('Page.enable');
await send('Page.addScriptToEvaluateOnNewDocument', {
  source: "Object.defineProperty(window, 'localStorage', { configurable: false, get() { throw new DOMException('blocked'); } });",
});
await send('Page.navigate', { url: 'http://127.0.0.1:8003/' });
await wait(3500);
const t1 = await evalJs("[document.getElementById('sess-count'), document.getElementById('sess-list')].map((e) => (e ? (e.textContent || '').replace(/\\s+/g, ' ') : 'NULL')).join(' | ').slice(0, 100)");
const dbg1 = await evalJs("JSON.stringify({ seen: window.__pullSeen || 'none', applied: window.__sessionsApplied || 'none' })");
await send('Page.reload', { ignoreCache: true });
await wait(3000);
const t2 = await evalJs("[document.getElementById('sess-count'), document.getElementById('sess-list')].map((e) => (e ? (e.textContent || '').replace(/\\s+/g, ' ') : 'NULL')).join(' | ').slice(0, 100)");
const mirror = await (await fetch('http://127.0.0.1:8091/v1/ui-state?key=local')).text(); console.log(JSON.stringify({ t1, dbg1, t2, mirror: mirror.slice(0, 200) }));
process.exit(0);
// (diag tail appended by operator)
