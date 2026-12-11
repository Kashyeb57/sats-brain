# SATS Brain

SATS trend research with learned setup filters and a SATS + SuperSmoother chart overlay.

This repository contains the research engine behind the [Brain dashboard](https://joyebkashyeb.com.np/brain)
and the overlay implementation used by the [market terminal](https://joyebkashyeb.com.np/terminal).
The website remains in [quant-finance-journey](https://github.com/Kashyeb57/quant-finance-journey).

The research question is specific: **when SATS identifies a setup, can a learned filter improve the
decision to take it after trading costs?** We compare SATS alone, a simple statistical readout and a
readout using features from a fixed fruit-fly connectome circuit under the same execution assumptions.

## Current evidence

The frozen MU 15-minute experiment fitted on 53 completed earlier setups. Its first fresh evaluation
window, September 25 through October 2, 2026, contained only two eligible setups:

| Method | Completed trades | Net simulated P&L |
| --- | ---: | ---: |
| SATS alone | 2 | -$7.46 |
| SATS + simple learning | 1 | -$3.13 |
| SATS + fly-informed learning | 1 | -$3.13 |

These results include an assumed five basis points per side. Both learned filters made the same
accept/skip decisions. **This sample shows no demonstrated fly-model advantage or profitable trading
edge.** Historical walk-forward folds are exploratory and are reported separately from the fresh test.
See [the experiment and assumptions](brain/SATS.md) and the [public saved report](examples/evaluation.json).

The new chart overlay is a separate implementation. It combines SATS with a SuperSmoother filter and
includes an Ultimate Smoother comparison. These overlay rules have not been evaluated as an additional
arm of the Python experiment above. Overlay marks are not the learned model's forecasts.

## What is included

| Directory | Purpose |
| --- | --- |
| [`brain/`](brain/) | Python indicator, shared simulator, simple/fly readouts, frozen observation runner and tests |
| [`overlay/`](overlay/) | JavaScript SATS + SuperSmoother indicator, chart payload adapter, Worker and tests |
| [`pine/`](pine/) | TradingView Pine v6 SS5 selectable smoother and US1 Ultimate-primary scripts |
| [`examples/`](examples/) | Curated historical report used by the existing dashboard |
| [`.github/workflows/`](.github/workflows/) | Research checks and an opt-in observation workflow |

The Python package remains named `joyeb_brain` so the existing imports and report contract continue to
work. The biological circuit's wiring is fixed; only its output readout is trained. It does not simulate
a fly learning to trade. The original fly-return experiment is retained for comparison.

## Run locally

Python 3.10+ is required for the research engine. From a checkout:

```sh
cd brain
python -m pip install -r requirements-github.txt
python -m unittest discover -s tests -v
```

To evaluate genuine MU OHLCV data with its provenance metadata:

```sh
python -m joyeb_brain.sats_research --csv /path/to/mu.csv --metadata /path/to/data.json
```

The learned comparison additionally needs locally prepared connectome features and model artifacts;
see [brain/SATS.md](brain/SATS.md). The repository does not ship decrypted trained models, raw market
history, connectome datasets or credentials. Existing encrypted deployment snapshots are preserved for
the owner's observation service; they are not a substitute for preparing your own reproducible inputs.

For the JavaScript overlay, Node.js 24 runs the tests without installing packages:

```sh
node --test overlay/sats.test.mjs overlay/worker.test.mjs
```

See [overlay/README.md](overlay/README.md) for the indicator API, archived reference fixture and Worker
integration. Running tests makes no broker calls and does not deploy a Worker.

For TradingView, use the [SS5 and US1 source files and setup notes](pine/README.md). SS5 defaults to
SuperSmoother and lets the user select Ultimate Smoother as the primary slope filter. US1 uses Ultimate
Smoother as its primary filter. These scripts are separate from the JavaScript overlay's Ultimate twin
annotation and the Python learned-filter experiment; sharing a repository does not establish parity.

## Connection to the website

The [website integration guide](docs/WEBSITE.md) describes the existing interfaces. The Python observer
can send a bounded report to the website's authenticated report endpoint, and the dashboard validates
and renders it. The overlay Worker returns chart-ready points through a separate endpoint.

This release preserves the website's existing deployment and API behavior. Publishing this repository
does not switch the live publisher, activate a second schedule or deploy the overlay. Observation is
opt-in and requires the owner to configure the new repository privately and stop the old publisher
before switching. [Observation setup](brain/GITHUB.md) records that handoff.

SATS observations cannot enable paper orders. The retained legacy paper-code paths are historical
research infrastructure; no current model qualifies for activation. The repository contains no
live-money execution path.

## Reproducibility and next research steps

- Verify Pine and Python values on identical candles and settings.
- Keep completed-bar features causal, mature outcome labels before training boundaries and fit
  preprocessing on the training period only.
- Collect more later, unseen setups before drawing conclusions or changing the frozen policy.
- Evaluate the SuperSmoother overlay under a declared, shared execution/cost protocol before comparing
  its chart signals with learned-filter results.
- Audit delayed data, scheduling, gaps and protective-order behavior before any future execution work.

This is an open research project. Results describe specific data, assumptions and software versions;
they do not promise future returns.

## Attribution and source history

SATS originates from the Self-Aware Trend System v1.12.0 by WillyAlgoTrader. The smoothing filters credit
John Ehlers. The fly circuit builds on the Drosophila computational brain model by Philip Shiu and Nico
Spiller and uses separately governed FlyWire data. Read [NOTICE.md](NOTICE.md) and
[brain/THIRD_PARTY.md](brain/THIRD_PARTY.md) before reuse.

The engine was extracted from the existing website project. [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)
records source revisions and file hashes so the initial release can be traced back to its inputs.
