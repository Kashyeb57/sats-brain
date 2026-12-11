# TradingView SATS smoother scripts

These Pine Script v6 adaptations retain the SATS v1.12.0 core by WillyAlgoTrader and credit John Ehlers'
smoothing methods. Joyeb Kashyeb added the smoother filters, chart annotations and scalp-exit diagnostics.

| Source | Version | Primary slope filter |
| --- | --- | --- |
| [sats_supersmoother.pine](sats_supersmoother.pine) | 1.12.0-ss5, November 10, 2026 | SuperSmoother by default; Slope Filter Type also offers Ultimate Smoother |
| [sats_ultimate_smoother.pine](sats_ultimate_smoother.pine) | 1.12.0-us1, November 10, 2026 | Ultimate Smoother |

To use one, copy its complete source into a new TradingView Pine Editor script, save it and add it to
your chart. The oscillator uses its own pane while price drawings use force_overlay. Review the
session, lengths, exit assumptions and display settings in the script's inputs before interpreting it.

These are indicators with diagnostic exit statistics, not broker execution strategies. Historical
figures in source comments describe the originating research and have not been independently reproduced
by the repository's automated tests. They do not establish a trading edge.

The JavaScript [overlay](../overlay/README.md) retains the earlier SuperSmoother-primary behavior with an
Ultimate twin overlap annotation. It does not implement SS5's selectable primary mode or US1's primary
filter. The Python [learned-filter experiment](../brain/SATS.md) is another implementation. Compare
identical candles, sessions and settings before claiming numerical or signal parity across them.

Release checks verified source preservation and version declarations. Both exact release files compiled
with TradingView's server-side Pine checker on December 11, 2026: zero errors and two input-layout
warnings per file. The warnings concern inline input titles in Settings, not calculation errors.
The Python and JavaScript tests do not establish Pine numerical parity.

The release copies preserve the source formulas and settings; only MPL license and attribution comments
were added after the required version directive. [SOURCE_MANIFEST.json](../SOURCE_MANIFEST.json)
records the original and released SHA-256 hashes. These files are covered by
[MPL 2.0](../LICENSES/MPL-2.0.txt), as described in [NOTICE.md](../NOTICE.md).
