// sophia-agent content script: isolated-world DOM automation in every frame.
//
// The DOM is shared between the isolated world and the page, so selectors,
// clicks and typing work from here even under strict page CSPs; page JS
// globals stay invisible (by design). The service worker registers this
// frame and routes harness requests to it.
(() => {
  'use strict';
  const notify = (msg) => {
    try {
      chrome.runtime.sendMessage(msg, () => void chrome.runtime.lastError);
    } catch { /* SW not ready yet */ }
  };
  const register = () => notify({ sophia: 'register', url: location.href, title: document.title });
  register();
  // The MV3 worker idles out and is restarted; on restart its registry forgets
  // this frame. Re-register periodically and on page show / visibility so a
  // long-lived page stays reachable without a reload (the harness wakes the
  // worker on the next agent call, which then finds this frame again).
  setInterval(register, 10000);
  addEventListener('pageshow', register);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) register(); });

  chrome.runtime.onMessage.addListener((msg, _sender, respond) => {
    if (!msg || msg.sophia !== 'exec') return false;
    const flat = (s) => String(s ?? '').replace(/\s+/g, ' ').trim();
    try {
      const sel = msg.selector ? document.querySelector(msg.selector) : null;
      switch (msg.op) {
        case 'text':
          return respond({ ok: true, value: flat(document.body?.innerText).slice(0, msg.limit || 2000) });
        case 'title':
          return respond({ ok: true, value: document.title });
        case 'url':
          return respond({ ok: true, value: location.href });
        case 'click': {
          if (!sel) return respond({ ok: false, value: `NO_MATCH: ${msg.selector}` });
          sel.scrollIntoView({ block: 'center' });
          sel.click();
          return respond({ ok: true, value: 'clicked: ' + flat(sel.innerText || sel.value || sel.tagName).slice(0, 120) });
        }
        case 'type': {
          if (!sel) return respond({ ok: false, value: `NO_MATCH: ${msg.selector}` });
          sel.focus();
          if (sel.tagName === 'INPUT' || sel.tagName === 'TEXTAREA') {
            const proto = sel.tagName === 'INPUT' ? HTMLInputElement.prototype : HTMLTextAreaElement.prototype;
            Object.getOwnPropertyDescriptor(proto, 'value').set.call(sel, msg.value ?? '');
          } else {
            document.execCommand('insertText', false, msg.value ?? '');
          }
          sel.dispatchEvent(new Event('input', { bubbles: true }));
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          return respond({ ok: true, value: 'typed into ' + (sel.tagName || 'contenteditable') });
        }
        case 'js': {
          // isolated-world eval: DOM + extension APIs, not page globals
          try {
            const src = msg.js ?? msg.code;
            const out = new Function(`return (${src});`)();
            return respond({ ok: true, value: typeof out === 'string' ? out : JSON.stringify(out)?.slice(0, 2000) ?? String(out) });
          } catch (e) {
            return respond({ ok: false, value: 'js error: ' + e.message });
          }
        }
        default:
          return respond({ ok: false, value: 'unknown op ' + msg.op });
      }
    } catch (e) {
      respond({ ok: false, value: 'bridge error: ' + e.message });
      return true;
    }
  });
})();
