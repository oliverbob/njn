#!/usr/bin/env node
// One-shot web search through the Lightpanda headless browser.
//
// Ported from ginto.ai's tools/lightpanda-mcp: same engines, same selectors,
// same CDP handshake — but one run per invocation instead of a long-lived MCP
// server, so the harness can call it as a tool without managing a daemon.
//
// Usage: node cli.mjs "<query>" [engine] [max]
//   engine: duckduckgo (default) | google | bing
// Prints JSON on stdout: { success, query, engine, results: [...] }

import puppeteer from 'puppeteer-core';
import { lightpanda } from '@lightpanda/browser';

const PORT = parseInt(process.env.LIGHTPANDA_PORT || '9222', 10);
const TIMEOUT = parseInt(process.env.LIGHTPANDA_TIMEOUT || '30000', 10);

const ENGINES = {
  duckduckgo: (query) => `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`,
  google: (query) => `https://www.google.com/search?q=${encodeURIComponent(query)}`,
  bing: (query) => `https://www.bing.com/search?q=${encodeURIComponent(query)}`,
};

async function ensureBrowser() {
  // Reuse a running Lightpanda server when one is there, else start our own.
  try {
    const existing = await puppeteer.connect({ browserWSEndpoint: `ws://127.0.0.1:${PORT}` });
    await existing.version();
    return { browser: existing, own: false, proc: null };
  } catch {
    const proc = await lightpanda.serve({ host: '127.0.0.1', port: PORT });
    await new Promise((resolve) => setTimeout(resolve, 800));
    const browser = await puppeteer.connect({ browserWSEndpoint: `ws://127.0.0.1:${PORT}` });
    return { browser, own: true, proc };
  }
}

async function main() {
  const [query, engine, max] = process.argv.slice(2);
  if (typeof query !== 'string' || query.trim() === '') {
    console.error('usage: cli.mjs "<query>" [engine] [max]');
    process.exit(2);
  }
  const engineName = Object.hasOwn(ENGINES, engine) ? engine : 'bing';
  const { browser, own, proc } = await ensureBrowser();
  let context = null;
  let page = null;
  try {
    context = await browser.createBrowserContext();
    page = await context.newPage();
    page.setDefaultTimeout(TIMEOUT);
    await page.goto(ENGINES[engineName](query), { waitUntil: 'networkidle0' });
    const results = await page.evaluate((isDuck) => {
      const items = [];
      if (isDuck) {
        document.querySelectorAll('.result').forEach((row) => {
          const titleEl = row.querySelector('.result__title');
          const linkEl = row.querySelector('.result__url') || row.querySelector('a');
          const snippetEl = row.querySelector('.result__snippet');
          const title = titleEl && titleEl.innerText ? titleEl.innerText.trim() : null;
          const linkEl2 = linkEl;
          const link = linkEl2 ? (linkEl2.innerText ? linkEl2.innerText.trim() : linkEl2.href) : null;
          const snippet = snippetEl && snippetEl.innerText ? snippetEl.innerText.trim() : null;
          if (title && link) items.push({ title, link, snippet });
        });
      } else {
        const pick = (selector) => {
          let n = 0;
          document.querySelectorAll(selector).forEach((a) => {
            const t = a.innerText ? a.innerText.trim() : '';
            if (t && a.href && a.href.startsWith('http')) {
              items.push({ title: t.slice(0, 120), link: a.href });
              n += 1;
            }
          });
          return n;
        };
        if (!pick('li.b_algo h2 a')) {
          if (!pick('div.g a h3')) {
            if (!pick('h3 a')) {
              document.querySelectorAll('a').forEach((a) => {
                const t = a.innerText ? a.innerText.trim() : '';
                if (t.length > 30 && a.href && a.href.startsWith('http')) {
                  items.push({ title: t.slice(0, 120), link: a.href });
                }
              });
            }
          }
        }
      }
      return items.slice(0, 10);
    }, engineName === 'duckduckgo');
    const limit = Math.max(1, Math.min(20, parseInt(max || '10', 10) || 10));
    // Bing wraps every result in a /ck/a redirect; the real URL rides in the
    // u=a1<base64> parameter. Unwrap so the model gets links it can cite.
    const rows = results.map((r) => {
      const m = /bing\.com\/ck\/a?.*u=a1([A-Za-z0-9_\-]+)&/.exec(r.link || '');
      if (!m) return r;
      let b64 = m[1].replace(/-/g, '+').replace(/_/g, '/');
      b64 += '='.repeat((4 - (b64.length % 4)) % 4);
      try {
        return { ...r, link: Buffer.from(b64, 'base64').toString('utf8') };
      } catch {
        return r;
      }
    });
    console.log(JSON.stringify({ success: true, query, engine: engineName, results: rows.slice(0, limit) }));
  } catch (err) {
    console.log(JSON.stringify({ success: false, query, error: String((err && err.message) || err) }));
    process.exitCode = 1;
  } finally {
    try { if (page) await page.close(); } catch { /* gone */ }
    try { if (context) await context.close(); } catch { /* gone */ }
    if (own && proc) { try { proc.kill(); } catch { /* gone */ } }
  }
}

main();