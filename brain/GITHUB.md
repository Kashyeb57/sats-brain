# Optional scheduled SATS observations

This standalone repository retains the frozen SATS observation runtime and its encrypted snapshot.
The existing [Brain dashboard](https://joyebkashyeb.com.np/brain), market-data endpoint and report
storage stay in the [website repository](https://github.com/Kashyeb57/quant-finance-journey).
Publishing this repository does not activate the observer or change the live website.

SATS identifies a setup; simple and fly-informed readouts estimate subsequent net basis points
under the research assumptions. The workflow never retrains, enables controls or submits orders.
It is disabled by default, including manual runs, until the owner explicitly opts in.

## Owner setup and publisher migration

1. Wait for **Research tests** in this repository to pass. Review the workflow and Python source
   before supplying secrets to it; they become trusted publishing code.
2. Confirm or add `BRAIN_MODEL_KEY` and `BRAIN_OWNER_TOKEN` privately under this repository's
   **Settings → Secrets and variables → Actions → Secrets**. The first is the existing snapshot
   decryption key; the second is the existing website owner passphrase. Never enter either in
   source, workflow inputs, issues, logs or chat. The owner enters these values privately.
3. Stop any local publisher and disable the old website repository's **Run Brain** schedule before
   enabling this one. Two repositories must not compete to publish to the same report record.
   Keep all execution paused. This code release does not perform those account-setting changes.
4. Set repository variable `BRAIN_OBSERVATION_ENABLED=true`. Leave `BRAIN_SCHEDULE_ENABLED` absent
   or false for the first verification. Open **Actions → Observe SATS → Run workflow**, select
   `main`, and run once. This action publishes one observation to the existing website.
5. Confirm the job is green and the dashboard identifies MU model `a4df9760250e34c1`, pipeline
   `sats-setup-net-bps-v1`, source GitHub and a new receipt timestamp. A weekend observation can
   correctly refer to the last completed session, clearly marked stale.
6. Only after that verification, set `BRAIN_SCHEDULE_ENABLED=true` to opt into automatic reports.
   To stop future jobs, set either enable variable false or disable **Observe SATS**. A job already
   running may finish. No enable variable authorizes trades.

The workflow requires repository `Kashyeb57/sats-brain`, branch `main`, and explicit observation
opt-in. It fixes `BRAIN_RUN_MODE=observe` and `BRAIN_STRATEGY=sats-learning`; changing an unrelated
mode variable cannot select paper execution. It has read-only repository permissions, does not
retain checkout credentials and exposes secrets only to its observation step. It uploads no
reports, raw data or model plaintext as public Actions artifacts.

## Model and limits

The existing encrypted `brain/deployment/sats-model.fernet` is copied unchanged from the source
repository, alongside the historical `model.fernet`. No key, runtime folder, raw dataset, extracted
graph or fitted model plaintext is included. The public comparison omits fitted parameters.

The SATS snapshot is a six-file authenticated package: `models.npz`, `evaluation.json`, `graph.npz`,
`graph.json`, `data.json` and `seed.csv`. Validation checks file digests, frozen settings/features,
finite readouts, positive scales, graph shape/hash, model identity, chronology and seed provenance
before restoring artifacts or starting the simulator. Wrong keys or incompatible artifacts fail.

Each job fetches completed MU 15-minute IEX bars from the existing `/_m/brain/bars` endpoint,
extends the immutable seed and publishes through the protected `/_m/brain/report` contract.
Seed rows win later revisions; truncated downloads that cannot bridge the seed fail. Its 365-day
fetch limit requires a separately validated seed refresh before expiry. Forecasts do not rewrite
the saved evaluation or update the fitted coefficients.

The frozen model fitted 53 earlier completed setups. September 25–October 2, 2026 testing contained
only two fresh setups: direct SATS lost $7.46, while simple and fly filters each lost $3.13 and
made the same choices. No fly advantage is established. `paper_ready` remains false. See
[SATS.md](SATS.md) for assumptions and limits.

## Schedule behavior

The optional schedule requests one job at minutes 02, 17, 32 and 47 during weekday UTC hours
13–21. Each uses completed bars plus 60 seconds settlement, is serialized, has a 12-minute limit
and exits after one cycle. It does not guarantee exact entry or exit timing. Scheduled jobs may
be delayed, dropped or disabled for inactivity; consult GitHub's
[schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
Read the report timestamp and Actions results rather than treating a source label as proof that
scheduling is active. Review the account's [Actions allowance](https://docs.github.com/en/actions/concepts/billing-and-usage)
before enabling recurring runs; no paid runner or service is configured here.

## Separately evaluated replacements

After genuine data, a new frozen evaluation and its model have been verified locally, the existing
packaging command can produce an authenticated encrypted snapshot. From `brain/`:

```text
python -m pip install -r requirements-github.txt
python -m joyeb_brain.deployment --strategy sats-learning
```

It reads ignored local artifacts, writes `deployment/sats-model.fernet` and creates the private
`runtime/github-model.key` only if absent. It reuses that key on subsequent exports and preserves
the legacy encrypted snapshot. Publishing a replacement and updating owner secrets are separate
actions requiring review; an export does not approve or activate the replacement.

SATS paper execution has no verified adapter for its assumed protective orders. Python and the
website Worker reject its execution independently. The historical local fly code is retained for
research compatibility and must not be used to bypass these restrictions.
