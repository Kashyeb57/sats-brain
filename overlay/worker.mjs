// Cloudflare Worker: computes chart drawings on the server. This source is public.
// The API returns finished drawings; candles come from a compatible market-data
// Worker through the MARKET service binding. See wrangler.example.toml.
import { buildOverlay } from './overlay.mjs';

const TF_SEC = { '1Min': 60, '3Min': 180, '5Min': 300, '15Min': 900, '1Hour': 3600, '1Day': 86400 };
const SYMBOL_RE = /^[A-Z.]{1,10}$/;
const ORIGINS = new Set(['https://joyebkashyeb.com.np', 'http://localhost:3000']);
const FINAL_TTL = 300, RETRY_TTL = 3;   // this Worker's shared cache
// Browsers: a finished answer for one minute, a 'not ready yet' one never. Every reply
// sets this itself: a copy returned straight from the cache came back with Cloudflare's
// 4-hour browser time, which kept old drawings and stale 'not ready' answers in browsers.
const BROWSER_FINAL = 'public, max-age=60';

function reply(origin, status, body, cacheControl = 'no-store') {
  const headers = { 'Content-Type': 'application/json', 'Cache-Control': cacheControl, Vary: 'Origin' };
  if (ORIGINS.has(origin)) headers['Access-Control-Allow-Origin'] = origin;
  return new Response(JSON.stringify(body), { status, headers });
}

function validBars(bars) {
  return Array.isArray(bars) && bars.every((bar, i) => bar !== null && typeof bar === 'object' && !Array.isArray(bar) &&
    Number.isSafeInteger(bar.time) && bar.time >= 0 && (i === 0 || bar.time > bars[i - 1].time) &&
    ['open', 'high', 'low', 'close'].every(field => Number.isFinite(bar[field]) && bar[field] > 0) &&
    Number.isFinite(bar.volume) && bar.volume >= 0 &&
    bar.high >= Math.max(bar.open, bar.close) && bar.low <= Math.min(bar.open, bar.close));
}

export async function handle(request, env, ctx, nowSec = Date.now() / 1000) {
  const url = new URL(request.url);
  const origin = request.headers.get('Origin') || '';
  if (url.pathname !== '/_x/overlay' || request.method !== 'GET') return reply(origin, 404, { error: 'Not found' });
  const symbol = (url.searchParams.get('symbol') || '').toUpperCase();
  const tf = url.searchParams.get('tf') || '';
  const want = Number(url.searchParams.get('last')) || 0;
  if (!SYMBOL_RE.test(symbol)) return reply(origin, 400, { error: 'Bad symbol' });
  if (!Object.hasOwn(TF_SEC, tf)) return reply(origin, 400, { error: 'Bad timeframe' });
  const gran = TF_SEC[tf];

  // One calculation per symbol, timeframe and closed bar, shared by all visitors.
  const cache = globalThis.caches && globalThis.caches.default;
  const key = new Request(`https://overlay.cache/${symbol}/${tf}/${want}`);
  if (cache) {
    const hit = await cache.match(key);
    if (hit) {
      const body = await hit.json();
      return reply(origin, 200, body, hit.headers.get('X-Overlay-Final') === '1' ? BROWSER_FINAL : 'no-store');
    }
  }

  const res = await env.MARKET.fetch(new Request(`https://joyebkashyeb.com.np/_m/bars?symbol=${encodeURIComponent(symbol)}&tf=${tf}`, {
    headers: { Origin: 'https://joyebkashyeb.com.np' },
  }));
  if (!res.ok) return reply(origin, 502, { error: 'No market data' });
  let payload;
  try { payload = await res.json(); }
  catch { return reply(origin, 502, { error: 'Invalid market data' }); }
  const bars = payload?.bars;
  if (!validBars(bars)) return reply(origin, 502, { error: 'Invalid market data' });
  const closed = bars.filter((b) => b.time + gran <= nowSec);
  if (!closed.length) return reply(origin, 200, { line: [], lower: [], markers: [], status: { text: 'no closed bars', tone: '' }, last: 0 });

  const last = closed[closed.length - 1].time;
  const final = last >= want;
  const body = { ...buildOverlay(closed, tf, false), last };
  const out = reply(origin, 200, body, final ? BROWSER_FINAL : 'no-store');
  if (cache && ctx) {
    const store = reply('', 200, body, `public, max-age=${final ? FINAL_TTL : RETRY_TTL}`);
    store.headers.set('X-Overlay-Final', final ? '1' : '0');
    ctx.waitUntil(cache.put(key, store));
  }
  return out;
}

export default {
  fetch(request, env, ctx) {
    return handle(request, env, ctx).catch(() => reply(request.headers.get('Origin') || '', 500, { error: 'Overlay failed' }));
  },
};
