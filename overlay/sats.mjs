/* SPDX-License-Identifier: MPL-2.0
 * SATS v1.12.0 by WillyAlgoTrader; adaptation by Joyeb Kashyeb.
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
/*
 * SATS + SuperSmoother filter, for the Terminal chart.
 *
 * SATS = "Self-Aware Trend System" v1.12.0 by Willy (WillyAlgoTrader), an
 * adaptive SuperTrend: the band width is ATR x a multiplier that follows a
 * Trend Quality Index, and a flip of the trend is a BUY/SELL. This file is a
 * port of the owner's Pine script "SATS + SuperSmoother Filter" (v1.12.0-ss4),
 * default settings, auto-calibration off:
 *   - a SATS flip is KEPT only if the SuperSmoother 12/26 oscillator (John
 *     Ehlers' 2-pole filter) turned the same way on that bar or the bar before;
 *     other flips are SKIPPED (grey marks), and a skipped flip against the
 *     current signal makes it FLAT;
 *   - "fresh start each day" (intraday): the trend carried from yesterday, the
 *     first of the day's first two candles whose body agrees and whose
 *     SuperSmoother slope agrees.
 * Signals use closed bars only. It is an indicator, not advice: the owner's
 * own tests found no reliable edge in these signals.
 *
 * Pure functions, no DOM; checked against the archived synthetic reference
 * fixture in ./sats.test.mjs. That fixture names sats_ehlers_b1; this is not
 * a parity claim for the separate Python research model in this repository.
 */

const PRESETS = { // atrLen, baseMult, erLen, rsiLen
  Scalping: [10, 1.5, 14, 9],
  Default: [14, 2.0, 20, 14],
  Swing: [21, 2.5, 30, 21],
};
const P = {
  adaptStrength: 0.5, atrBaselineLen: 100, qualityStrength: 0.4, qualityCurve: 1.5,
  asymStrength: 0.5, charFlipMinAge: 5, charFlipHigh: 0.55, charFlipLow: 0.25,
  wEr: 0.35, wVol: 0.20, wStruct: 0.25, wMom: 0.20, structLen: 20, momLen: 10,
  pivotLen: 3, rsiOs: 30, rsiOb: 70, rsiLookback: 20, volLen: 20,
};
// Trade levels, as in the SATS source: stop from the last pivot + 1.5 ATR (capped at 4 ATR), targets 1R/2R/3R.
const STOP_BUFFER = 1.5, STOP_CAP = 4, TARGETS = [1, 2, 3];
const TQI_MULT_FLOOR = 0.6, TQI_MULT_RANGE = 0.8, ASYM_TIGHTEN_MAX = 0.3, ASYM_WIDEN_MAX = 0.4;
const MULT_SMOOTH_ALPHA = 0.15, BYPASS_SCORE = 12;
const SS_FAST = 12, SS_SLOW = 26, DAY_START_MAX = 2, OPEN_MIN = 570, CLOSE_MIN = 960;

const nz = (v, d = 0) => (Number.isFinite(v) ? v : d);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const mapClamp = (v, inLo, inHi, outLo, outHi) => outLo + clamp((v - inLo) / (inHi - inLo), 0, 1) * (outHi - outLo);

/** Rolling window helpers: NaN until the window is full (like pandas). */
function rolling(x, n, fn) {
  const out = new Array(x.length).fill(NaN);
  for (let i = n - 1; i < x.length; i++) out[i] = fn(x, i - n + 1, i);
  return out;
}
const winMean = (x, a, b) => { let s = 0; for (let i = a; i <= b; i++) s += x[i]; return s / (b - a + 1); };
const winSum = (x, a, b) => { let s = 0; for (let i = a; i <= b; i++) s += x[i]; return s; };
const winMax = (x, a, b) => { let m = -Infinity; for (let i = a; i <= b; i++) { if (Number.isNaN(x[i])) return NaN; if (x[i] > m) m = x[i]; } return m; };
const winMin = (x, a, b) => { let m = Infinity; for (let i = a; i <= b; i++) { if (Number.isNaN(x[i])) return NaN; if (x[i] < m) m = x[i]; } return m; };
function winStd(x, a, b) {
  const mean = winMean(x, a, b);
  let s = 0;
  for (let i = a; i <= b; i++) s += (x[i] - mean) ** 2;
  return Math.sqrt(s / (b - a + 1));
}

/** Pine ta.rma: SMA of the first n valid values, then Wilder smoothing. */
function rma(x, n) {
  const out = new Array(x.length).fill(NaN);
  const start = x.findIndex((v) => !Number.isNaN(v));
  if (start < 0 || x.length - start < n) return out;
  const seed = start + n - 1;
  out[seed] = winMean(x, start, seed);
  for (let i = seed + 1; i < x.length; i++) out[i] = x[i] / n + (1 - 1 / n) * out[i - 1];
  return out;
}

function atr(h, l, c, n) {
  const tr = h.map((hi, i) => (i === 0 ? hi - l[i] : Math.max(hi - l[i], Math.abs(hi - c[i - 1]), Math.abs(l[i] - c[i - 1]))));
  return rma(tr, n);
}

function rsi(c, n) {
  const up = rma(c.map((v, i) => (i === 0 ? NaN : Math.max(v - c[i - 1], 0))), n);
  const dn = rma(c.map((v, i) => (i === 0 ? NaN : Math.max(c[i - 1] - v, 0))), n);
  return up.map((u, i) => {
    if (Number.isNaN(u) || Number.isNaN(dn[i])) return NaN;
    if (dn[i] === 0) return 100;
    if (u === 0) return 0;
    return 100 - 100 / (1 + u / dn[i]);
  });
}

/** Pine ta.pivothigh/pivotlow(x, n, n): the value shows up n bars after the pivot. */
function pivots(x, n, high) {
  const out = new Array(x.length).fill(NaN);
  for (let i = 2 * n; i < x.length; i++) {
    const c = i - n;
    let ok = true;
    for (let k = 1; k <= n && ok; k++) {
      ok = high ? (x[c] > x[c - k] && x[c] >= x[c + k]) : (x[c] < x[c - k] && x[c] <= x[c + k]);
    }
    if (ok) out[i] = x[c];
  }
  return out;
}

/** Ehlers 2-pole SuperSmoother. */
export function superSmoother(x, period) {
  const a1 = Math.exp(-1.414 * Math.PI / period), b1 = 2 * a1 * Math.cos(1.414 * Math.PI / period);
  const c2 = b1, c3 = -a1 * a1, c1 = 1 - c2 - c3;
  const y = x.slice();
  for (let i = 2; i < x.length; i++) y[i] = c1 * (x[i] + x[i - 1]) / 2 + c2 * y[i - 1] + c3 * y[i - 2];
  return y;
}

/** Ehlers Ultimate Smoother (TASC Apr 2024): the input minus a 2-pole high-pass. */
export function ultimateSmoother(x, period) {
  const f = 1.414 * Math.PI / period, a1 = Math.exp(-f);
  const c2 = 2 * a1 * Math.cos(f), c3 = -a1 * a1, c1 = (1 + c2 - c3) / 4;
  const y = x.slice();
  for (let i = 3; i < x.length; i++) {
    y[i] = (1 - c1) * x[i] + (2 * c1 - c2) * x[i - 1] - (c1 + c3) * x[i - 2] + c2 * y[i - 1] + c3 * y[i - 2];
  }
  return y;
}

export function presetFor(tfMinutes) {
  return tfMinutes <= 5 ? 'Scalping' : tfMinutes <= 240 ? 'Default' : 'Swing';
}

/**
 * The SATS core on closed bars [{ open, high, low, close, volume }].
 * Returns arrays the length of bars: trend (+1/-1), line, score (on flip bars),
 * warm (past the warm-up).
 */
export function satsCore(bars, tfMinutes) {
  const n = bars.length;
  const [atrLen, baseMult, erLen, rsiLen] = PRESETS[presetFor(tfMinutes)];
  const h = bars.map((b) => b.high), l = bars.map((b) => b.low), c = bars.map((b) => b.close);
  const v = bars.map((b) => (Number.isFinite(b.volume) ? b.volume : NaN));

  const rawAtr = atr(h, l, c, atrLen).map((x) => nz(x));
  const baseline = rolling(rawAtr, P.atrBaselineLen, winMean).map((x, i) => (Number.isNaN(x) ? rawAtr[i] : x));
  const volRatio = rawAtr.map((x, i) => (baseline[i] !== 0 ? x / baseline[i] : 1));

  const absDiff = c.map((x, i) => (i === 0 ? NaN : Math.abs(x - c[i - 1])));
  const noise = rolling(absDiff, erLen, winSum);
  const er = c.map((x, i) => {
    if (i < erLen || Number.isNaN(noise[i]) || noise[i] === 0) return 0;
    return Math.abs(x - c[i - erLen]) / noise[i];
  });
  const atrVal = rawAtr.map((x, i) => x * (0.5 + 0.5 * er[i]));

  // Trend Quality Index: efficiency, volume, structure, momentum persistence.
  let seenVol = false;
  const hasVolume = v.map((x) => { if (x > 0) seenVol = true; return seenVol; });
  const vMean = rolling(v, P.volLen, winMean), vStd = rolling(v, P.volLen, winStd);
  const volzRaw = v.map((x, i) => (vStd[i] !== 0 && !Number.isNaN(vStd[i]) ? (x - vMean[i]) / vStd[i] : 0));
  const sHi = rolling(h, P.structLen, winMax), sLo = rolling(l, P.structLen, winMin);
  const m = P.momLen;
  const upBar = c.map((x, i) => (i > 0 && x > c[i - 1] ? 1 : 0)), dnBar = c.map((x, i) => (i > 0 && x < c[i - 1] ? 1 : 0));
  const upM = rolling(upBar, m, winSum).map((x) => nz(x)), dnM = rolling(dnBar, m, winSum).map((x) => nz(x));
  const wSum = P.wEr + P.wVol + P.wStruct + P.wMom;
  const tqi = c.map((x, i) => {
    const tEr = clamp(er[i], 0, 1);
    const tVol = hasVolume[i] ? mapClamp(nz(volzRaw[i]), -1, 2, 0, 1) : mapClamp(volRatio[i], 0.6, 1.8, 0, 1);
    const rng = sHi[i] - sLo[i];
    const pos = rng !== 0 && !Number.isNaN(rng) ? (x - sLo[i]) / rng : 0.5;
    const tStruct = clamp(Math.abs(pos - 0.5) * 2, 0, 1);
    const wchg = i >= m ? x - c[i - m] : NaN;
    const tMom = wchg > 0 ? upM[i] / m : wchg < 0 ? dnM[i] / m : 0;
    return clamp((tEr * P.wEr + tVol * P.wVol + tStruct * P.wStruct + tMom * P.wMom) / wSum, 0, 1);
  });

  // Band multipliers: tighter on the side price is leaving, wider on the other, smoothed.
  const act = new Array(n), pas = new Array(n);
  for (let i = 0; i < n; i++) {
    const legacy = 1 + P.adaptStrength * (0.5 - er[i]);
    const q = P.qualityStrength;
    const tqiMult = 1 - q + q * (TQI_MULT_FLOOR + TQI_MULT_RANGE * (1 - tqi[i]) ** P.qualityCurve);
    const sym = baseMult * legacy * tqiMult;
    const a = sym * (1 - P.asymStrength * tqi[i] * ASYM_TIGHTEN_MAX);
    const p = sym * (1 + P.asymStrength * tqi[i] * ASYM_WIDEN_MAX);
    act[i] = i === 0 ? a : act[i - 1] * (1 - MULT_SMOOTH_ALPHA) + a * MULT_SMOOTH_ALPHA;
    pas[i] = i === 0 ? p : pas[i - 1] * (1 - MULT_SMOOTH_ALPHA) + p * MULT_SMOOTH_ALPHA;
  }

  const cfw = Math.max(P.charFlipMinAge, 3);
  const tqiHigh = rolling(tqi, cfw, winMax);
  const rsiV = rsi(c, rsiLen).map((x) => nz(x, 50));
  const rsiLo = rolling(rsiV, P.rsiLookback, winMin), rsiHi = rolling(rsiV, P.rsiLookback, winMax);
  const pivH = pivots(h, P.pivotLen, true), pivL = pivots(l, P.pivotLen, false);
  const warmup = Math.max(50, atrLen, P.atrBaselineLen, erLen, rsiLen, P.rsiLookback, P.volLen, P.pivotLen * 2 + 1, m, P.structLen) + 10;

  const lower = new Array(n).fill(NaN), upper = new Array(n).fill(NaN);
  const trend = new Array(n).fill(1), score = new Array(n).fill(NaN), risk = new Array(n).fill(NaN);
  let trendStart = 0, lastPh = NaN, lastPl = NaN;
  for (let i = 0; i < n; i++) {
    const prev = i > 0 ? trend[i - 1] : 1;
    const lm = prev === 1 ? act[i] : pas[i], um = prev === 1 ? pas[i] : act[i];
    const lr = c[i] - lm * atrVal[i], ur = c[i] + um * atrVal[i];
    lower[i] = i === 0 || Number.isNaN(lower[i - 1]) ? lr : (c[i - 1] > lower[i - 1] ? Math.max(lr, lower[i - 1]) : lr);
    upper[i] = i === 0 || Number.isNaN(upper[i - 1]) ? ur : (c[i - 1] < upper[i - 1] ? Math.min(ur, upper[i - 1]) : ur);

    const breakUp = i > 0 && prev === -1 && c[i] > upper[i - 1];
    const breakDn = i > 0 && prev === 1 && c[i] < lower[i - 1];
    // Character flip: trend quality collapsed after having been high.
    const collapsed = i - trendStart >= P.charFlipMinAge && tqiHigh[i] > P.charFlipHigh && tqi[i] < P.charFlipLow;
    const flipDn = collapsed && prev === 1 && i >= cfw && c[i] < c[i - cfw];
    const flipUp = collapsed && prev === -1 && i >= cfw && c[i] > c[i - cfw];
    trend[i] = breakUp || flipUp ? 1 : breakDn || flipDn ? -1 : prev;
    if (i > 0 && trend[i] !== prev) trendStart = i;
    if (!Number.isNaN(pivH[i])) lastPh = pivH[i];
    if (!Number.isNaN(pivL[i])) lastPl = pivL[i];
    { // risk (entry to stop) if a trade opened on this bar in the current trend
      const up = trend[i] === 1, piv = up ? lastPl : lastPh, a = atrVal[i];
      const base = Number.isNaN(piv) ? (up ? l[i] : h[i]) : piv;
      risk[i] = Math.min(Math.max((up ? 1 : -1) * (c[i] - base) + STOP_BUFFER * a, STOP_BUFFER * a), STOP_CAP * a);
    }

    if (i >= 3 && trend[i] !== prev) { // the 0-100 score shown next to a signal (display only)
      const buy = trend[i] === 1;
      const av = atrVal[i] !== 0 ? atrVal[i] : NaN;
      const move = buy ? c[i - 3] - c[i] : c[i] - c[i - 3];
      const depth = buy ? Math.max(0, P.rsiOs - nz(rsiLo[i], P.rsiOs)) : Math.max(0, nz(rsiHi[i], P.rsiOb) - P.rsiOb);
      const piv = buy ? lastPl : lastPh;
      const pivDist = Number.isNaN(piv) ? 0 : Math.abs(c[i] - piv);
      const brk = buy ? Math.max(0, upper[i - 1] - c[i - 1]) : Math.max(0, c[i - 1] - lower[i - 1]);
      score[i] = mapClamp(nz(move / av), 0.3, 2, 0, 17)
        + mapClamp(er[i], 0.15, 0.7, 0, 17)
        + (hasVolume[i] ? mapClamp(volzRaw[i], 0, 3, 0, 17) : BYPASS_SCORE)
        + mapClamp(depth, 0, 15, 0, 17)
        + (16 - (clamp(nz(pivDist / av), 0, 1.5) / 1.5) * 10)
        + mapClamp(nz(brk / av), 0, 1, 0, 16);
    }
  }
  const line = trend.map((t, i) => (t === 1 ? lower[i] : upper[i]));
  const warm = trend.map((_, i) => i >= warmup);
  return { trend, line, score, warm, warmup, risk };
}

/* New York clock for a bar's start (epoch seconds): calendar day and minute of day. */
const NY = new Intl.DateTimeFormat('en-US', {
  timeZone: 'America/New_York', hourCycle: 'h23', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
});
export function nyClock(timeSec) {
  const p = {};
  for (const x of NY.formatToParts(new Date(timeSec * 1000))) p[x.type] = x.value;
  return { day: `${p.year}-${p.month}-${p.day}`, min: +p.hour * 60 + +p.minute };
}

/**
 * Bars that overlap the regular session (09:30-16:00 New York), which is what
 * the script expects for stocks. tfMinutes lets an hourly bar that starts at
 * 09:00 (and holds 09:30-10:00) count.
 */
export function regularSession(bars, tfMinutes = 1) {
  return bars.filter((b) => { const { min } = nyClock(b.time); return min + tfMinutes > OPEN_MIN && min < CLOSE_MIN; });
}

/**
 * The whole indicator on closed bars [{ time (epoch s), open, high, low, close, volume }].
 * opts: { tfMinutes, intraday (enables the day-start signal) }.
 * Returns {
 *   line:   [{ time, value, trend }]            the SATS line, after warm-up
 *   osc:    [{ time, value }]                   SuperSmoother 12/26 oscillator
 *   events: [{ time, dir, kind, score }]        kind: 'signal' | 'skipped' | 'day'
 *   position: 1 | -1 | 0                        LONG / SHORT / FLAT after the last bar
 * }
 */
export function satsSuperSmoother(bars, { tfMinutes, intraday }) {
  const n = bars.length;
  if (n < 3) return { line: [], osc: [], turns: [], events: [], position: 0, warmup: 0 };
  const { trend, line, score, warm, warmup, risk } = satsCore(bars, tfMinutes);
  const close = bars.map((b) => b.close);
  const main = filterFlips(bars, trend, warm, score, oscOf(close, superSmoother), intraday);
  // The Ultimate Smoother twin (SATS_other): same flips, faster filter. A main signal it also kept is 'both'.
  const twin = filterFlips(bars, trend, warm, score, oscOf(close, ultimateSmoother), intraday);
  const twinKept = new Set(twin.events.filter((e) => e.kind !== 'skipped').map((e) => e.time + ':' + e.dir));
  const events = main.events;
  for (const e of events) if (e.kind !== 'skipped' && twinKept.has(e.time + ':' + e.dir)) e.both = true;

  // Signal state: a kept signal sets LONG/SHORT; a skipped flip against it means FLAT.
  let position = 0;
  for (const e of events) {
    if (e.kind !== 'skipped') position = e.dir;
    else if (position !== 0 && e.dir !== position) { position = 0; e.flat = true; }
  }

  const { osc, turnUp, turnDn } = main;
  return {
    line: bars.map((b, i) => ({ time: b.time, value: line[i], trend: trend[i] })).filter((_, i) => warm[i]),
    osc: bars.map((b, i) => ({ time: b.time, value: osc[i] })),
    // Bars where the oscillator's slope changes sign (Pine "Osc Slope Turn (yellow line)").
    turns: bars.map((b, i) => (turnUp[i] || turnDn[i] ? { time: b.time, value: osc[i], up: turnUp[i] } : null)).filter(Boolean),
    events: events.map(({ i, ...e }) => {
      if (e.kind === 'skipped' || !Number.isFinite(risk[i])) return e;
      const entry = close[i], r = risk[i];
      return { ...e, levels: { entry, sl: entry - e.dir * r, tp: TARGETS.map((k) => entry + e.dir * r * k) } };
    }),
    position,
    warmup,
  };
}

const oscOf = (close, smooth) => { const f = smooth(close, SS_FAST), s = smooth(close, SS_SLOW); return f.map((x, i) => x - s[i]); };

/** Which SATS flips the oscillator keeps, plus the day-start signals. */
function filterFlips(bars, trend, warm, score, osc, intraday) {
  const n = bars.length;
  const slope = osc.map((x, i) => (i === 0 ? 0 : x - osc[i - 1]));
  const turnUp = slope.map((s, i) => i > 1 && s > 0 && slope[i - 1] <= 0);
  const turnDn = slope.map((s, i) => i > 1 && s < 0 && slope[i - 1] >= 0);

  const events = [];
  for (let i = 1; i < n; i++) {
    if (trend[i] === trend[i - 1] || !warm[i]) continue;
    const turn = trend[i] === 1 ? turnUp : turnDn;
    const kept = turn[i] || turn[i - 1];          // same bar or one bar before; never after
    events.push({ i, time: bars[i].time, dir: trend[i], kind: kept ? 'signal' : 'skipped', score: score[i] });
  }

  if (intraday) {
    const clock = bars.map((b) => nyClock(b.time));
    for (let f = 1; f < n; f++) {
      if (clock[f].day === clock[f - 1].day || clock[f].min !== OPEN_MIN) continue;
      const carried = warm[f - 1] ? trend[f - 1] : 0; // the direction SATS held coming into today
      if (!carried) continue;
      for (let j = f; j < Math.min(f + DAY_START_MAX, n) && clock[j].day === clock[f].day; j++) {
        const bodyOk = carried < 0 ? bars[j].close < bars[j].open : bars[j].close > bars[j].open;
        if (bodyOk && Math.sign(slope[j]) === carried) {
          events.push({ i: j, time: bars[j].time, dir: carried, kind: 'day', score: NaN });
          break;
        }
      }
    }
    events.sort((a, b) => a.i - b.i || (a.kind === 'day' ? 1 : 0) - (b.kind === 'day' ? 1 : 0));
  }
  return { osc, turnUp, turnDn, events };
}
