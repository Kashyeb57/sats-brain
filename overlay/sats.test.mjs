// Archived reference comparison for this chart port: seeded random 3-minute bars
// and recorded sats_ehlers_b1 output in ./fixtures/sats-reference.json.
// This does not compare the separate current Python research model.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { satsCore, satsSuperSmoother, superSmoother, regularSession, nyClock, presetFor } from './sats.mjs';

const file = process.env.SATS_FIXTURE || new URL('./fixtures/sats-reference.json', import.meta.url);
const ref = JSON.parse(readFileSync(file, 'utf8'));
const bars = ref.bars.map(([time, open, high, low, close, volume]) => ({ time, open, high, low, close, volume }));
const close = (a, b, tol) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));

test('trend, line and warm-up match the reference on every bar', () => {
  const r = satsCore(bars, ref.tfMinutes);
  assert.equal(r.warmup, ref.warmup);
  assert.deepEqual(r.trend, ref.trend);
  const worst = r.line.reduce((m, v, i) => Math.max(m, Math.abs(v - ref.line[i])), 0);
  assert.ok(worst < 1e-5, `SATS line differs by up to ${worst}`);
});

test('kept and skipped flips, scores and day-start signals match', () => {
  const out = satsSuperSmoother(bars, { tfMinutes: ref.tfMinutes, intraday: true });
  const flips = out.events.filter((e) => e.kind !== 'day');
  assert.equal(flips.length, ref.flips.length);
  flips.forEach((e, i) => {
    const [time, dir, score, kept] = ref.flips[i];
    assert.equal(e.time, time);
    assert.equal(e.dir, dir);
    assert.equal(e.kind === 'signal', kept, `flip ${i} kept/skipped`);
    assert.ok(close(e.score, score, 1e-3), `score ${e.score} vs ${score}`);
  });
  assert.deepEqual(out.events.filter((e) => e.kind === 'day').map((e) => [e.time, e.dir]), ref.dayStart);
  assert.equal(out.position, ref.position);
  assert.ok(flips.some((e) => e.kind === 'signal') && flips.some((e) => e.kind === 'skipped'), 'the fixture exercises both');
});

test('the oscillator matches, and the line is only drawn after warm-up', () => {
  const out = satsSuperSmoother(bars, { tfMinutes: ref.tfMinutes, intraday: true });
  assert.ok(out.osc.every((p, i) => close(p.value, ref.osc[i], 1e-5)));
  assert.equal(out.line.length, bars.length - ref.warmup);
  assert.equal(out.line[0].time, bars[ref.warmup].time);
});

test('no look-ahead: later bars never change earlier signals', () => {
  const cut = Math.floor(bars.length * 0.6);
  const full = satsSuperSmoother(bars, { tfMinutes: 3, intraday: true });
  const part = satsSuperSmoother(bars.slice(0, cut), { tfMinutes: 3, intraday: true });
  const until = bars[cut - 1].time;
  const strip = (e) => [e.time, e.dir, e.kind, Math.round(e.score * 1e6)];
  assert.deepEqual(part.events.map(strip), full.events.filter((e) => e.time <= until).map(strip));
});

test('a skipped flip against the signal goes FLAT', () => {
  const out = satsSuperSmoother(bars, { tfMinutes: 3, intraday: false });
  let pos = 0;
  for (const e of out.events) {
    if (e.kind === 'signal') pos = e.dir;
    else if (pos !== 0 && e.dir !== pos) { assert.equal(e.flat, true); pos = 0; } else assert.ok(!e.flat);
  }
  assert.equal(out.position, pos);
});

test('helpers: presets, SuperSmoother, New York session filter', () => {
  assert.deepEqual([3, 5, 15, 60, 240, 1440].map(presetFor), ['Scalping', 'Scalping', 'Default', 'Default', 'Default', 'Swing']);
  assert.deepEqual(superSmoother([5, 5, 5, 5, 5, 5], 12).map((x) => +x.toFixed(9)), [5, 5, 5, 5, 5, 5], 'a flat series stays flat');
  // 2026-11-09 is EST (UTC-5): 14:30Z = 09:30, 21:00Z = 16:00, 13:00Z = 08:00.
  const at = (iso) => ({ time: Date.parse(iso) / 1000 });
  assert.deepEqual(nyClock(Date.parse('2026-11-09T14:30:00Z') / 1000), { day: '2026-11-09', min: 570 });
  const kept = regularSession([at('2026-11-09T13:00:00Z'), at('2026-11-09T14:30:00Z'), at('2026-11-09T20:57:00Z'), at('2026-11-09T21:00:00Z')]);
  assert.equal(kept.length, 2);
  assert.equal(regularSession([at('2026-11-09T14:00:00Z')], 60).length, 1, 'the 09:00 hourly bar holds 09:30-10:00');
  assert.equal(regularSession([at('2026-11-09T14:00:00Z')], 15).length, 0);
  assert.deepEqual(satsSuperSmoother([], { tfMinutes: 3 }).events, []);
});

test('drawing: no line across a session gap or a trend flip, marks follow the signals', async () => {
  const { toLine, toOsc, toMarkers, buildOverlay } = await import('./overlay.mjs');
  const T = 1794000000, m3 = 180;
  const line = toLine([
    { time: T, value: 10, trend: 1 },
    { time: T + m3, value: 11, trend: 1 },
    { time: T + 2 * m3, value: 12, trend: -1 },           // flip
    { time: T + 2 * m3 + 64800, value: 13, trend: -1 },   // overnight
    { time: T + 2 * m3 + 64800 + 2 * m3, value: 14, trend: -1 }, // one missing bar stays joined
  ], 3);
  assert.deepEqual(line.map((p) => p.color === 'transparent'), [false, true, true, false, false], 'the point before each break is clear');
  assert.equal(line[0].color, '#00E676');
  assert.equal(line[4].color, '#FF5252');
  assert.equal(toOsc([{ time: T, value: 1 }, { time: T + 64800, value: 2 }], 3)[0].color, 'transparent');
  const marks = toMarkers([
    { time: T, dir: 1, kind: 'signal', score: 61.6 },
    { time: T + m3, dir: -1, kind: 'skipped', score: 20, flat: true },
    { time: T + 2 * m3, dir: -1, kind: 'day', score: NaN },
  ]);
  assert.deepEqual(marks.map((x) => x.text), ['62', 'FLAT', 'SELL day']);
  assert.deepEqual(marks.map((x) => x.position), ['belowBar', 'aboveBar', 'aboveBar']);
  const out = buildOverlay(bars, '3Min', false);
  assert.equal(out.lower.length, bars.length);
  assert.ok(['LONG', 'SHORT', 'FLAT'].includes(out.status.text));
  assert.throws(() => buildOverlay(bars, '2Min', false));
});

test('slope turns: every bar where the oscillator changes direction, and only those', async () => {
  const r = satsSuperSmoother(bars, { tfMinutes: ref.tfMinutes, intraday: true });
  const v = r.osc.map((p) => p.value);
  const slope = v.map((x, i) => (i === 0 ? 0 : x - v[i - 1]));
  const want = [];
  for (let i = 2; i < v.length; i++) {
    if ((slope[i] > 0 && slope[i - 1] <= 0) || (slope[i] < 0 && slope[i - 1] >= 0)) want.push(r.osc[i].time);
  }
  assert.ok(want.length > 10);
  assert.deepEqual(r.turns.map((t) => t.time), want);
  const { buildOverlay } = await import('./overlay.mjs');
  const o = buildOverlay(bars, '3Min', false);
  assert.ok(o.lowerMarks.length > 0 && o.lowerMarks.every((m) => m.color === '#FFEB3B' && Number.isFinite(m.value)));
});

test('both: a main signal the Ultimate Smoother twin also kept, same bar and side', async () => {
  const r = satsSuperSmoother(bars, { tfMinutes: ref.tfMinutes, intraday: true });
  const both = r.events.filter((e) => e.both);
  assert.ok(both.length > 0 && both.length < r.events.filter((e) => e.kind !== 'skipped').length);
  assert.ok(both.every((e) => e.kind !== 'skipped'));
  const { buildOverlay } = await import('./overlay.mjs');
  const o = buildOverlay(bars, '3Min', false);
  const split = o.markers.filter((m) => m.split);
  assert.ok(split.length > 0);
  for (const m of split) {
    const b = bars.find((x) => x.time === m.time);
    assert.equal(m.price, m.position === 'belowBar' ? b.low : b.high);
    assert.equal(m.split[1], '#B388FF');
  }
});

test('trade levels: SL and TP1-3 are 1R/2R/3R around the entry, on the trade side, with hits up to the stop', async () => {
  const { buildOverlay } = await import('./overlay.mjs');
  const t = buildOverlay(bars, '3Min', false).trade;
  assert.ok(t, 'newest kept signal has levels');
  const R = t.entry - t.sl;
  const dir = t.side === 'buy' ? 1 : -1;
  assert.ok(dir * R > 0, 'stop on the losing side');
  t.tp.forEach((x, k) => assert.ok(Math.abs(x - (t.entry + R * (k + 1))) < 0.02, `TP${k + 1} = ${k + 1}R`));
  assert.equal(t.hit.length, 3);
  if (t.hit[2]) assert.ok(t.hit[0] && t.hit[1], 'TP3 implies TP1 and TP2');
});
