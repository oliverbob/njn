#!/usr/bin/env node
// The Lightpanda package announces itself by writing straight to stdout, so
// only writes that carry our JSON are let through; everything else (its
// banner) is dropped before a caller or the harness ever sees it. The search
// itself lives in search.mjs.
const originalWrite = process.stdout.write.bind(process.stdout);
process.stdout.write = (chunk, ...rest) => {
  const text = typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8');
  if (text.includes('"success"')) return originalWrite(chunk, ...rest);
  return true;
};

const mod = await import('./search.mjs');
await mod.main();