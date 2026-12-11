// Turns the SATS + SuperSmoother result (./sats.mjs) into chart drawings.
// Public source export; the website API still returns finished points and marks.
import { satsSuperSmoother, regularSession } from './sats.mjs';

const TF_MIN = { '1Min': 1, '3Min': 3, '5Min': 5, '15Min': 15, '1Hour': 60, '1Day': 1440 };
const BULL = '#00E676', BEAR = '#FF5252', SKIP = '#787B86', TURN = '#FFEB3B';
// Second half of the triangle when the Ultimate Smoother twin (SATS_other) gave the same signal on the same bar.
const TWIN = '#B388FF';
export const OVERLAY_NAME = 'SATS';

const isGap = (dt, tfMinutes) => dt > Math.max(3 * tfMinutes * 60, 1800);

export function toMarkers(events, barAt = new Map()) {
  return events.map((e) => {
    const buy = e.dir === 1;
    const side = { time: e.time, position: buy ? 'belowBar' : 'aboveBar' };
    if (e.kind === 'skipped') return { ...side, shape: 'circle', color: SKIP, size: 0.6, text: e.flat ? 'FLAT' : '' };
    const label = Number.isFinite(e.score) ? e.score.toFixed(0) : '';
    const mark = { ...side, shape: buy ? 'arrowUp' : 'arrowDown', color: buy ? BULL : BEAR, text: e.kind === 'day' ? `${buy ? 'BUY' : 'SELL'} day` : label };  // arrow color/side already says BUY or SELL
    const bar = barAt.get(e.time);
    if (!bar) return mark;
    const tri = { ...mark, price: buy ? bar.low : bar.high };   // drawn as a solid triangle at the bar
    return e.both ? { ...tri, split: [mark.color, TWIN] } : tri;
  });
}

/* Lightweight Charts colors a segment by the point that starts it, so the point BEFORE a break is clear. */
export function toLine(line, tfMinutes) {
  return line.map((p, i) => {
    const next = line[i + 1];
    const blank = next && (next.trend !== p.trend || isGap(next.time - p.time, tfMinutes));
    return { time: p.time, value: p.value, color: blank ? 'transparent' : p.trend === 1 ? BULL : BEAR };
  });
}

export function toOsc(osc, tfMinutes) {
  return osc.map((p, i) => (i + 1 < osc.length && isGap(osc[i + 1].time - p.time, tfMinutes)
    ? { time: p.time, value: p.value, color: 'transparent' }
    : { time: p.time, value: p.value }));
}

const r2 = (x) => Math.round(x * 100) / 100;
/** ENTRY / SL / TP1-3 of the newest kept signal, and which were reached on later closed bars (until SL). */
export function tradeLevels(events, bars) {
  const e = [...events].reverse().find((x) => x.kind !== 'skipped' && x.levels);
  if (!e) return null;
  const buy = e.dir === 1, { entry, sl, tp } = e.levels;
  const hit = tp.map(() => false);
  let slHit = false;
  for (const b of bars) {
    if (b.time <= e.time) continue;
    if (buy ? b.low <= sl : b.high >= sl) { slHit = true; break; }
    tp.forEach((t, k) => { if (buy ? b.high >= t : b.low <= t) hit[k] = true; });
  }
  return { time: e.time, side: buy ? 'buy' : 'sell', entry: r2(entry), sl: r2(sl), tp: tp.map(r2), hit, slHit };
}

/** bars: closed candles from the chart. Regular session only for intraday stocks. */
export function buildOverlay(bars, tfKey, crypto) {
  const tfMinutes = TF_MIN[tfKey];
  if (!tfMinutes) throw new Error('unknown timeframe');
  const intraday = tfMinutes < 1440;
  const input = intraday && !crypto ? regularSession(bars, tfMinutes) : bars;
  const r = satsSuperSmoother(input, { tfMinutes, intraday: intraday && !crypto });
  const status = !r.line.length ? { text: 'needs more bars on this timeframe', tone: '' }
    : r.position === 1 ? { text: 'LONG', tone: 'up' }
      : r.position === -1 ? { text: 'SHORT', tone: 'down' } : { text: 'FLAT', tone: '' };
  return {
    line: toLine(r.line, tfMinutes),
    lower: toOsc(r.osc, tfMinutes),
    lowerMarks: r.turns.map((t) => ({ time: t.time, value: t.value, color: TURN })),
    markers: toMarkers(r.events, new Map(input.map((b) => [b.time, b]))),
    status,
    trade: tradeLevels(r.events, input),
  };
}
