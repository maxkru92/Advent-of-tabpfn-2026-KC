# Door 15 — TabPFN REL

| | |
| --- | --- |
| **Deadline** | 2027-01-05 (5 January 2027) |
| **Status** | Open — scaffold ready, submission code pending |
| **Dataset** | [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) |
| **Task** | Binary classification — next-4-hour volatility expansion |
| **Primary metrics** | Brier score, ROC-AUC, log loss, ECE, reliability curve, selective-prediction coverage |

## Objective

**REL = reliability.** A forecast is only useful when its confidence is
trustworthy. This door benchmarks TabPFN-4 on a cross-asset volatility-regime
panel and asks for calibrated, well-documented predictions across calm and
stressed markets.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 4,164 hourly observations |
| Features | 21 numeric (ES OHLCV + VIX / VIX9D / VIX3M term structure) |
| Size | 0.548 MB (Parquet, zstd) |
| Positive rate | 0.254 |
| Time range | 2024-04-26 → 2026-09-18 (UTC) |
| Splits | train 2,915 · validation 625 · test 624 (chronological by timestamp) |

Feature groups:

- **Return & realized volatility:** `ret_1h`, `ret_4h`, `ret_24h`, `rv_4h`, `rv_24h`, `rv_72h`, `range_pct`, `log_volume`, `volume_z_120`
- **Volatility surface:** `vix`, `vix9d`, `vix3m`, `vix_chg_1h`, `vix_chg_24h`, `vix_term_9d`, `vix_term_3m`, `vix_contango`, `vix_z_120`, `iv_rv_ratio`
- **Clock:** `hour_utc`, `dow`

**Target:** `target = 1` if the realized volatility of the next four hourly
log returns exceeds `1.25 ×` the trailing 24-bar realized volatility, else `0`.

The export is filtered to hours with a complete VIX term structure and a valid
forward label. Missing values stay `NaN` (for example `vix_chg_24h` on ~22% of
rows near session gaps). Provenance and checksums are in
[`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

```python
import pandas as pd

df = pd.read_parquet("shared/datasets/door15_rel_vol_regime.parquet")
features = [c for c in df.columns if c not in {"ts_utc", "symbol", "target", "split"}]
```

## Protocol

1. Train on `train`, tune on `validation`, report final numbers on `test` only.
2. Report ROC-AUC, log loss and Brier score, plus a reliability diagram and expected calibration error (ECE).
3. Slice metrics by volatility regime (for example VIX quartiles or trailing-RV terciles) to expose regime-dependent miscalibration.
4. Optional: selective prediction — coverage vs accuracy as the confidence threshold moves.
5. Include at least one baseline (constant probability, logistic regression or gradient boosting) on the same split.

## Submission layout

```text
door-15-tabpfn-rel/
├── README.md
├── submission/            # reproducible notebook/script
└── results/               # metrics.json + reliability.png (KC dark theme)
```

Checklist: official split only, fixed seeds, baseline included, charts via
`kc_plot_theme`, `python3 shared/security_scan.py` → `0 findings`.

**Status note:** Dataset and brief are ready. Submission code and results are
not yet present in this folder.
