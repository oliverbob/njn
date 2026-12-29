// One-shot web search through the Lightpanda headless browser.
//
// Usage: node cli.mjs "<query>" [engine]
//   engine: bing (default) | wikipedia
//
// DuckDuckGo, Google and Mojeek bot-block headless browsers, and Wikipedia's
// search page does not render for them — but Wikipedia's API does, so that
// engine asks the API. The chain tries bing first, then wikipedia, and the
// first engine with results wins.
//
// Output goes to stdout through process.stdout.write only: cli.mjs silences
// console.log so the Lightpanda package's banner never reaches a caller.

import puppeteer from 'puppeteer-core';
import { lightpanda } from '@lightpanda/browser';

const PORT = 9222;

function bingUrl(q) {
  return 'https://www.bing.com/search?q=' + encodeURIComponent(q);
}

function wikiUrl(q) {
  return 'https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch='
    + encodeURIComponent(q) + '&srlimit=10&format=json&origin=*';
}

async function ensureBrowser() {
  try {
    const existing = await puppeteer.connect({ browserWSEndpoint: 'ws://127.0.0.1:9222' });
    await existing.version();
    return { browser: existing, own: false, proc: null };
  } catch (err) {
    const proc = await lightpanda.serve({ host: '127.0.0.1', port: 9222 });
    await new Promise((resolve) => setTimeout(resolve, 800));
    const browser = await puppeteer.connect({ browserWSEndpoint: 'ws://127.0.0.1:9222' });
    return { browser, own: true, proc };
  }
}

// Bing wraps every real link in a /ck/a redirect whose u=a1 parameter is the
// base64 of the true URL. Decode it; leave anything else untouched.
function decodeBingLink(link) {
  const m = /bing\.com\/ck\/a?.*u=a1([A-Za-z0-9_-]+)&/.exec(link);
  if (!m) return link;
  let b64 = m[1].replace(/-/g, '+').replace(/_/g, '/');
  b64 += '='.repeat((4 - (b64.length % 4)) % 4);
  try {
    return Buffer.from(b64, 'base64').toString('utf8');
  } catch (err) {
    return link;
  }
}

async function searchBing(page, query) {
  await page.goto('https://www.bing.com/search?q=' + encodeURIComponent(query), {
    waitUntil: 'networkidle0',
    timeout: 30000,
  });
  const raw = await page.evaluate(() => {
    const items = [];
    document.querySelectorAll('li.b_algo').forEach((row) => {
      const anchor = row.querySelector('h2 a');
      if (anchor && anchor.href) {
        items.push({
          title: anchor.innerText ? anchor.innerText.trim() : '',
          link: anchor.href,
        });
      }
    });
    return items.slice(0, 10);
  });
  const out = [];
  for (const item of raw) {
    const link = decodeBingLink(item.link);
    if (/^https?:\/\/(www\.)?bing\.com\//.test(link)) continue;
    const lines = (item.title || '').split('\n').map((line) => line.trim())
      .filter((line) => line && line.indexOf('://') === -1 && line.indexOf('›') === -1);
    const title = lines[0] || (item.title || '').split('\n')[0].trim();
    if (title.length < 3) continue;
    out.push({ title, link, snippet: null });
  }
  return out;
}

const STOPWORDS = new Set([
  'what', 'when', 'where', 'which', 'who', 'how', 'why', 'that', 'this',
  'with', 'from', 'into', 'about', 'would', 'could', 'should', 'there',
]);

// An engine whose results none of which mention the question has answered
// something else: treat it as a failure and fall through to the next engine.
function relevant(got, query) {
  const tokens = (query.toLowerCase().match(/[a-z0-9]{4,}/g) || [])
    .filter((t) => !STOPWORDS.has(t));
  if (tokens.length === 0) return true;
  return got.some((r) => {
    const hay = ((r.title || '') + ' ' + (r.link || '') + ' ' + (r.snippet || '')).toLowerCase();
    return tokens.some((t) => hay.includes(t));
  });
}

async function searchWiki(page, query) {
  const data = await page.evaluate(async (url) => {
    const resp = await fetch(url);
    return await resp.json();
  }, 'https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch='
    + encodeURIComponent(query) + '&srlimit=10&format=json&origin=*');
  const rows = (data && data.query && data.query.search) || [];
  const out = [];
  for (const row of rows) {
    const title = (row.title || '').trim();
    if (!title) continue;
    out.push({
      title,
      link: 'https://en.wikipedia.org/wiki/' + encodeURIComponent(title.replace(/ /g, '_')),
      snippet: (row.snippet || '').replace(/<[^>]*>/g, '').trim() || null,
    });
  }
  return out.slice(0, 10);
}

async function main() {
  const argv = process.argv.slice(2);
  const query = argv[0];
  const engine = argv[1];
  if (typeof query !== 'string' || query.trim() === '') {
    process.stderr.write('usage: cli.mjs "<query>" [engine]\n');
    process.exit(2);
  }
  const order = engine === 'wikipedia' ? ['wikipedia', 'bing'] : ['bing', 'wikipedia'];
  const { browser, own, proc } = await ensureBrowser();
  let context = null;
  let page = null;
  try {
    context = await browser.createBrowserContext();
    page = await context.newPage();
    for (const name of (engine === 'wikipedia' ? ['wikipedia', 'bing'] : ['bing', 'wikipedia'])) {
      let got = [];
      try {
        got = name === 'wikipedia' ? await searchWiki(page, query) : await searchBing(page, query);
      } catch (err) {
        got = [];
      }
      if (got.length > 0 && relevant(got, query)) {
        process.stdout.write(JSON.stringify({ success: true, query, engine: name, results: got }) + '\n');
        return;
      }
    }
    process.stdout.write(JSON.stringify({ success: false, query, error: 'no engine returned results' }) + '\n');
    process.exitCode = 1;
  } catch (err) {
    process.stdout.write(JSON.stringify({ success: false, query, error: String((err && err.message) || err) }) + '\n');
    process.exitCode = 1;
  } finally {
    try { if (page) await page.close(); } catch (err) { /* gone */ }
    try { if (context) await context.close(); } catch (err) { /* gone */ }
    if (own && proc) { try { proc.kill(); } catch (err) { /* gone */ } }
  }
}

export { main };