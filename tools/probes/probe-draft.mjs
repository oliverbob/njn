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
};
const send = (me, p) => new Promise((r, j) => {
  const i = ++id;
  pending.set(i, r);
  ws.send(JSON.stringify({ id: i, method: me, params: p || {} }));
  setTimeout(() => j(new Error('timeout ' + me)), 8000);
});
const evalJs = async (e) => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  const x = r.result || {};
  if (x.exceptionDetails) return 'EXC: ' + (x.exceptionDetails.exception?.description || '').slice(0, 120);
  return x.result ? x.result.value : 'NOVAL';
};
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
await send('Runtime.enable');
await send('Page.enable');
await send('Page.addScriptToEvaluateOnNewDocument', {
  source: "Object.defineProperty(window, 'localStorage', { configurable: false, get() { throw new DOMException('blocked'); } });",
});
await send('Page.navigate', { url: 'http://127.0.0.1:8003/' });
await wait(3000);
await evalJs(`(() => { const ta = document.getElementById('inbox'); ta.value = 'draft-persist-probe'; ta.dispatchEvent(new Event('input', { bubbles: true })); return 'typed'; })()`);
await wait(1200);
await send('Page.reload', { ignoreCache: true });
await wait(3000);
const after = await evalJs(`document.getElementById('inbox').value`);
console.log(JSON.stringify({ afterReload: after }));
process.exit(0);
