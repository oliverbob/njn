// probe-hostchat.mjs — hosting-panel (sidebar) chat must render the FULL
// conversation after a reload: thoughts, tool calls, subagents — not a
// flattened text dump. Seeds the server mirror with a rich host session,
// loads the page with localStorage blocked, asserts on the DOM.
const PORT = 9222;
const BASE = 'http://127.0.0.1:' + PORT;
const MIRROR = 'http://127.0.0.1:8091/v1/ui-state?key=local';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const seed = {
  panel: 'host',
  host: {
    id: 'probe-host', title: 'host probe', workspace: '/var/www', updatedAt: 1,
    messages: [
      { role: 'user', content: 'probe user msg' },
      { role: 'assistant', agent: {
          status: 'complete', workspace: '/var/www', roots: [], error: null,
          turns: [
            { reasoning: 'PROBE-THOUGHT-777', text: 'PROBE-TEXT-888',
              tools: [{ name: 'bash', args: '{"cmd":"PROBE-CMD-999"}', output: 'PROBE-OUT-111', ok: true }] },
            { reasoning: '', text: '',
              tools: [{ sub: { desc: 'PROBE-SUB-222', tools: [{ name: 'read_file', ok: true }], text: 'PROBE-SUBTXT-333' } }] },
          ] } },
    ],
  },
};
await fetch(MIRROR, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(seed) });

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
await wait(3500);
const html = await evalJs(`document.getElementById('host-chat') ? document.getElementById('host-chat').innerHTML : 'NO-HOST-CHAT'`);
const checks = {
  hostChatPresent: !String(html).startsWith('NO-HOST-CHAT') && String(html).length > 0,
  userMsg: html.includes('probe user msg'),
  thought: html.includes('PROBE-THOUGHT-777'),
  text: html.includes('PROBE-TEXT-888'),
  toolCall: html.includes('PROBE-CMD-999') && html.includes('PROBE-OUT-111'),
  subagent: html.includes('PROBE-SUB-222') && html.includes('PROBE-SUBTXT-333'),
  agentCardClass: html.includes('turn-a'),
};
console.log(JSON.stringify(checks, null, 1));
const ok = Object.values(checks).every(Boolean);
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
