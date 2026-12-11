# Website integration

The user interface and broker boundary remain in
[quant-finance-journey](https://github.com/Kashyeb57/quant-finance-journey).
This research repository owns the extracted engine and overlay source. The website continues using its
existing compatible snapshot until a separately reviewed migration is deployed.

## Python research reports

The observer uses the fixed website origin configured in `brain/joyeb_brain/data.py`:

- `GET /_m/brain/bars`: public completed MU 15-minute bars.
- `POST /_m/brain/report`: bounded public report, authenticated with the owner's publishing token.
- `/brain`: dashboard reading the website's stored report and curated historical fallback.

The learned evaluation contract is schema `3`, strategy `sats-learning`, pipeline
`sats-setup-net-bps-v1`, symbol `MU`, timeframe `15Min`, and `paper_ready: false`.
Frozen model identity, feature names and seed hashes are checked by the Python runtime. Publication
removes fitted parameters and keeps current forecasts separate from saved historical evidence.

```mermaid
flowchart LR
    Bars[Completed market bars] --> Engine[SATS plus frozen readouts]
    Engine --> Report[Bounded observation report]
    Report --> Worker[Existing website Worker]
    Worker --> Dashboard[Brain dashboard]
```

The website retains its report/schema validators, owner controls and Worker contract tests. The
standalone Python tests validate the fixed MU side of that contract; the website repository tests
that its Worker and runner agree. If either interface changes, both projects need explicit compatibility
verification. The Python package and JSON schema are retained in this release to avoid a protocol change.

## Chart overlay

The JavaScript overlay runs separately from the Python learned model. `overlay/sats.mjs` computes the
indicator, `overlay/overlay.mjs` shapes chart points/marks, and `overlay/worker.mjs` exposes the Worker API.
The current website asks its deployed overlay endpoint for finished chart payloads. Making the formula
public does not require moving it into the website bundle or changing that endpoint.

The example Worker configuration deliberately omits the owner's production account identifiers and
routes. It is a deployment reference, not an automatic live deployment. Consult the overlay README for
its service-binding requirement and response format.

## Publisher ownership and rollback

The observation workflow in this repository starts disabled. Repository secrets and the opt-in variable
are configured privately by the owner. No secret is needed for offline tests.

Before changing publisher ownership:

1. Confirm the original publisher is stopped or its schedule disabled.
2. Configure the required encrypted-snapshot key and report token privately in the new repository.
3. Run one manual observation cycle and check model identity, current timestamp and dashboard rendering.
4. Enable only one schedule and leave its mode at `observe`.

The release itself changes none of those settings. Existing site publishing continues under its current
configuration. If a future migration fails, disable the new publisher before restoring the old one;
do not run both while investigating. No model retraining or report migration is required by this split.

The scheduled runner's fills are not a demonstrated reproduction of the simulator's next-open fills.
SATS observation remains blocked from paper execution in both the runtime and website Worker.
