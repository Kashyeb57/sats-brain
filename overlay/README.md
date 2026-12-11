# SATS + SuperSmoother chart overlay

This directory contains the JavaScript implementation used to compute the website's SATS chart drawings. It is an indicator and drawing API, with no order execution.

The source is kept once: `worker.mjs` imports `overlay.mjs`, which imports `sats.mjs`. The tests import those same files. There is no second embedded or bundled implementation.

## What it computes

The SATS core is an adaptive ATR trend band. Its trend quality index combines efficiency, volume, structure and momentum; a change in the trend produces a candidate buy or sell flip. Timeframe presets select the ATR, band, efficiency and RSI lengths.

The main filter subtracts John Ehlers' 26-period two-pole SuperSmoother from its 12-period filter. A SATS flip is kept only when that oscillator's slope turns in the same direction on the flip bar or the preceding bar. Other flips are marked as skipped. A skipped flip against the last kept signal changes the displayed state to FLAT.

For intraday stocks, bars that overlap 09:30-16:00 New York time are retained. A new-day signal can use the carried trend during the first two opening candles when the candle body and oscillator slope agree. The Worker removes the candle still forming before calculation. The pure functions expect callers to supply closed bars in chronological order.

An Ultimate Smoother twin uses the same SATS flips. When it also keeps a main signal on the same bar and side, that main marker gets a split color. This adds a drawing annotation; it does not replace the main SuperSmoother decision.

`overlay.mjs` converts the result into a trend line, lower oscillator, oscillator-turn marks and signal markers. Lines are broken across trend changes and long gaps. The newest kept signal has display levels: a pivot/ATR stop, capped at four ATR, and targets at 1R, 2R and 3R. Later closed-bar highs/lows mark targets reached until a stop is touched; a bar that touches the stop is handled before its targets. These are indicator annotations, not simulated fills, orders or portfolio P&L. The source's 0-100 signal score is a display measurement, not a probability.

## Run the tests

Use Node.js 22 or newer. The tests use only Node built-ins; no dependency install, credentials, network access or market account is needed.

From the repository root:

```powershell
node --test overlay/sats.test.mjs overlay/worker.test.mjs
```

Or from this directory:

```powershell
node --test sats.test.mjs worker.test.mjs
```

The fixture `fixtures/sats-reference.json` contains 1,560 seeded synthetic three-minute bars and recorded reference arrays. Its original note names the historical `sats_ehlers_b1` Python port. The tests compare that recorded reference, check prefix stability when later bars are omitted, and exercise sessions, markers, levels, closed candles, request errors and cache behavior. They do not contact the live website or broker.

## Website drawings API

The preserved Worker handles:

```text
GET /_x/overlay?symbol=MU&tf=15Min&last=0
```

Supported timeframes are `1Min`, `3Min`, `5Min`, `15Min`, `1Hour` and `1Day`. Symbols are uppercased and restricted to one to ten letters or dots. The Worker currently invokes the stock-session path, not the crypto path.

Its `MARKET` service binding must supply a successful JSON response of this shape from `/_m/bars?symbol=...&tf=...`:

```text
{ bars: [{ time, open, high, low, close, volume }, ...] }
```

`time` is the bar's start in epoch seconds. The response contains `line`, `lower`, `lowerMarks`, `markers`, `status`, `trade` and `last` when closed bars are available. An empty history returns a shorter empty response. It does not send the input OHLCV bars back to the browser.

The source retains the original public website domain and localhost origin allowlist, plus the original market request URL. That request is made through `env.MARKET.fetch`, not a global network fetch. An independent integration must deliberately adapt those public origin/URL assumptions and provide its own compatible data service. CORS controls browser access; it is not authentication or authorization for a data provider.

Upstream bars must have strictly increasing, unique, nonnegative integer timestamps, finite positive
OHLC prices with coherent high/low bounds, and finite nonnegative volume. Empty history and zero-volume
bars are allowed. Invalid JSON, missing bars or malformed rows return 502 with `no-store` before any
calculation or cache write. Unsupported timeframes return 400.

Finished calculations are cached at the edge for five minutes; a result behind the requested `last` bar is cached for three seconds. Browser responses use one minute for a finished answer and `no-store` while behind. The Worker restores those browser headers on cache hits.

`wrangler.example.toml` documents the binding using a placeholder service name. It contains no account or zone identifiers, credentials, custom routes or production deployment settings. No actual Wrangler configuration or cache state is included. The market-data Worker, chart rendering client and broker integrations are outside this directory.

## Relationship to the research model

The JavaScript chart overlay and the Python research model under `brain/` are different implementations with different contracts. This overlay includes the SuperSmoother timing filter, new-day signals, Ultimate Smoother twin annotations and chart display levels. The research system has its own setup features, learned filters, fill simulation and evaluation reports. Passing the archived fixture tests establishes agreement only with the reference arrays shipped here; it does not establish parity with the current Python research model or the original TradingView Pine runtime.

Neither a displayed LONG/SHORT state, a target annotation nor a passing test establishes a trading edge. The source records that the owner's tests found no reliable edge in these signals.

## Attribution and permissions

The preserved `sats.mjs` header identifies SATS (Self-Aware Trend System) v1.12.0 by Willy / WillyAlgoTrader, the owner's Pine adaptation titled `SATS + SuperSmoother Filter` v1.12.0-ss4, and John Ehlers' two-pole SuperSmoother. The Ultimate Smoother comment identifies the April 2024 Technical Analysis of Stocks & Commodities implementation. These attributions come from the source comments; this export does not claim an independently verified upstream provenance or Pine parity audit.

The original SATS TradingView publication is open source; TradingView specifies MPL 2.0 by default when no alternative is stated. `sats.mjs` carries that file-level license and attribution. The root MIT license covers original additions outside separately governed files. See [NOTICE.md](../NOTICE.md) for the publication link, version/provenance limits, Ehlers method credits and full license scope.

The initial export preserved runtime formulas and fixture bytes. The subsequent input-validation fix
hardens the Worker boundary without changing indicator formulas. The newer [Pine SS5/US1 scripts](../pine/README.md)
are provided separately; the JavaScript overlay retains its SuperSmoother primary filter and Ultimate twin annotation.
