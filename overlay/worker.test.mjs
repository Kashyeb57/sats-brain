import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { handle } from './worker.mjs';

const ref = JSON.parse(readFileSync(new URL('./fixtures/sats-reference.json', import.meta.url), 'utf8'));
const bars = ref.bars.map(([time, open, high, low, close, volume]) => ({ time, open, high, low, close, volume }));
const SITE = 'https://joyebkashyeb.com.np';
const lastT = bars[bars.length - 1].time;
const env = (b = bars, ok = true) => ({ MARKET: { fetch: async (r) => { env.url = r.url; return new Response(JSON.stringify({ bars: b }), { status: ok ? 200 : 500 }); } } });
const get = (q, origin = SITE) => new Request(`${SITE}/_x/overlay?${q}`, { headers: { Origin: origin } });
const call = (q, e = env(), now = lastT + 1000, origin = SITE) => handle(get(q, origin), e, null, now);

test('returns finished points only, never the inputs', async () => {
  const r = await call('symbol=mu&tf=3Min');
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('Access-Control-Allow-Origin'), SITE);
  const j = await r.json();
  assert.deepEqual(Object.keys(j).sort(), ['last', 'line', 'lower', 'lowerMarks', 'markers', 'status', 'trade']);
  assert.ok(j.line.length && j.markers.length && j.lower.length);
  assert.equal(j.last, lastT);
  assert.match(env.url, /symbol=MU&tf=3Min/);
});

test('the candle still forming is not used', async () => {
  const j = await (await call('symbol=MU&tf=3Min', env(), lastT + 60)).json();
  assert.equal(j.last, bars[bars.length - 2].time);
});

test('browsers keep a finished answer a minute and never a not-ready one', async () => {
  assert.equal((await call(`symbol=MU&tf=3Min&last=${lastT}`)).headers.get('Cache-Control'), 'public, max-age=60');
  assert.equal((await call(`symbol=MU&tf=3Min&last=${lastT + 180}`)).headers.get('Cache-Control'), 'no-store');
});

test('the shared cache: 5 minutes when final, 3 s if not, and a cached copy gets our own browser time', async () => {
  const store = new Map();
  globalThis.caches = { default: {
    match: async (k) => store.get(k.url),
    // Cloudflare hands cached copies back with its own long browser time.
    put: async (k, r) => {
      store.set(k.url + '#ttl', r.headers.get('Cache-Control'));
      const h = new Headers(r.headers);
      h.set('Cache-Control', 'public, max-age=14400');
      store.set(k.url, new Response(await r.text(), { headers: h }));
    },
  } };
  const waits = [];
  const ctx = { waitUntil: (p) => waits.push(p) };
  try {
    for (const [last, edge, browser] of [[lastT, 'public, max-age=300', 'public, max-age=60'], [lastT + 180, 'public, max-age=3', 'no-store']]) {
      const q = `symbol=MU&tf=3Min&last=${last}`;
      await handle(get(q), env(), ctx, lastT + 1000);
      await Promise.all(waits);
      assert.equal(store.get(`https://overlay.cache/MU/3Min/${last}#ttl`), edge);
      const again = await handle(get(q), env(), ctx, lastT + 1000);
      assert.equal(again.headers.get('Cache-Control'), browser);
      assert.equal(again.headers.get('Access-Control-Allow-Origin'), SITE);
      assert.equal((await again.json()).last, lastT);
    }
  } finally { delete globalThis.caches; }
});

test('bad requests and other websites', async () => {
  assert.equal((await call('symbol=BTC-USD&tf=3Min')).status, 400);
  assert.equal((await call('symbol=MU&tf=2Min')).status, 400);
  assert.equal((await call('symbol=MU&tf=3Min', env([], false))).status, 502);
  assert.equal((await call('symbol=MU&tf=3Min', env(), lastT + 1000, 'https://evil.example')).headers.get('Access-Control-Allow-Origin'), null);
  assert.equal((await handle(new Request(`${SITE}/_x/other`), env(), null)).status, 404);
});
