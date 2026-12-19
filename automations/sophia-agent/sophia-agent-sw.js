// sophia-agent service worker: frame registry + persistent agent memory.
//
// The harness reaches this worker as a CDP service_worker target and calls
// __handleAgentOp(json). Content scripts register their frame here on load;
// exec requests are routed to the matching frame via tabs.sendMessage.
'use strict';

// protocol version; harness force-installs (relaunches) on mismatch
globalThis.__AGENT_PROTO = 2;

const frames = new Map(); // key `${tabId}:${frameId}` -> {tabId, frameId, url, title, ts}

chrome.runtime.onMessage.addListener((msg, sender, respond) => {
  if (msg?.sophia === 'register') {
    const key = `${sender.tab?.id ?? -1}:${sender.frameId}`;
    frames.set(key, {
      key,
      tabId: sender.tab?.id ?? -1,
      frameId: sender.frameId,
      url: msg.url || '',
      title: msg.title || '',
      ts: Date.now(),
    });
    respond({ ok: true });
    return false;
  }
  return false;
});

chrome.tabs.onRemoved.addListener((tabId) => {
  for (const [key, f] of [...frames]) if (f.tabId === tabId) frames.delete(key);
});

function pickFrame(want) {
  const list = [...frames.values()].sort((a, b) => b.ts - a.ts);
  if (!want) return list[0] || null;
  return list.find((f) => f.url.includes(want) || (f.title || '').includes(want)) || null;
}

function sendToFrame(frame, msg) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve({ ok: false, value: 'frame did not answer' }), 8000);
    try {
      chrome.tabs.sendMessage(frame.tabId, { sophia: 'exec', ...msg }, { frameId: frame.frameId }, (resp) => {
        clearTimeout(timer);
        if (chrome.runtime.lastError) resolve({ ok: false, value: chrome.runtime.lastError.message });
        else resolve(resp || { ok: false, value: 'no response' });
      });
    } catch (e) {
      clearTimeout(timer);
      resolve({ ok: false, value: 'sendMessage failed: ' + e.message });
    }
  });
}

const OPS = {
  frames: async () => ({ frames: [...frames.values()].sort((a, b) => a.ts - b.ts) }),
  exec: async (p) => {
    const frame = pickFrame(p.frame);
    if (!frame) return { ok: false, value: 'no registered frame' + (p.frame ? ` matching ${p.frame}` : '') };
    // agent-level op → content-script DOM op
    const domOp = p.js ? 'js' : p.selector ? (p.value !== undefined ? 'type' : 'click') : (p.op2 || 'text');
    const resp = await sendToFrame(frame, { op: domOp, js: p.js, selector: p.selector, value: p.value });
    return { ...resp, frame: frame.url };
  },
  remember: async (p) => {
    await chrome.storage.local.set({ ['sophia.' + p.key]: p.value });
    return { ok: true, value: 'remembered ' + p.key };
  },
  recall: async (p) => {
    const v = await chrome.storage.local.get('sophia.' + p.key);
    return { ok: true, value: v['sophia.' + p.key] ?? null };
  },
  forget: async (p) => {
    await chrome.storage.local.remove('sophia.' + p.key);
    return { ok: true, value: 'forgot ' + p.key };
  },
  notes: async (p) => {
    const cur = (await chrome.storage.local.get('sophia.notes'))['sophia.notes'] || [];
    cur.push({ ts: Date.now(), text: String(p.text ?? '') });
    await chrome.storage.local.set({ 'sophia.notes': cur.slice(-200) });
    return { ok: true, value: 'note appended (' + cur.length + ')' };
  },
  journal: async () => {
    const cur = (await chrome.storage.local.get('sophia.notes'))['sophia.notes'] || [];
    return { ok: true, value: cur.map((n) => `${new Date(n.ts).toISOString()} ${n.text}`).join('\n') };
  },
};

// CDP entry point: Runtime.evaluate this with a JSON payload.
globalThis.__handleAgentOp = async (payload) => {
  const op = OPS[payload?.op];
  if (!op) return { ok: false, value: 'unknown op ' + payload?.op };
  try {
    return { ok: true, value: await op(payload) };
  } catch (e) {
    return { ok: false, value: 'op error: ' + e.message };
  }
};
