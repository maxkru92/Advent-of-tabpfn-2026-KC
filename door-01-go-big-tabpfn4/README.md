# Door 01 — Go Big with TabPFN-4

| | |
| --- | --- |
| **Deadline** | 2026-12-22 (22 December 2026) |
| **Status** | Open — scaffold ready, submission code pending |
| **Dataset** | [`shared/datasets/door01_go_big.parquet`](../shared/datasets/door01_go_big.parquet) |
| **Task** | Binary classification — next 15-bar direction of ES |
| **Primary metrics** | ROC-AUC, log loss, Brier score, calibration |

## Objective

Push TabPFN-4 on a large, noisy, realistic financial table: 107,969 rows of
point-in-time ES intraday market states with 20 features and a strict
chronological split. The door measures whether TabPFN-4 scales beyond classic
small-table demos without leaking future information.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 107,969 (RTH bars with a valid forward label) |
| Features | 20 numeric |
| Size | 13.154 MB (Parquet, zstd) |
| Positive rate | 0.497 |
| Time range | 2025-11-03 → 2026-12-04 (UTC) |
| Splits | train 74,969 · validation 16,200 · test 16,800 (chronological by session) |

Feature groups (strictly backward-looking at time `t`):

- **Returns & trend:** `ret_1m`, `ret_5m`, `ret_15m`, `ret_30m`, `ret_60m`, `sma_gap_15`, `sma_gap_60`
- **Volatility & range:** `rv_5m`, `rv_15m`, `rv_60m`, `range_pct`, `close_loc`
- **Liquidity:** `log_volume`, `volume_z_60`
- **Cross-asset context:** `vix_level`, `vix_chg_15m`, `vix_chg_60m`, `spx_basis_pct`
- **Clock:** `minute_et`, `dow`

**Target:** `target = 1` if the ES close 15 bars ahead within the same RTH
session is greater than the current close, else `0`.

Missing values are preserved as `NaN` (no imputation). Provenance, missingness
and checksums are documented in [`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

```python
import pandas as pd

df = pd.read_parquet("shared/datasets/door01_go_big.parquet")
features = [c for c in df.columns if c not in {"ts_utc", "symbol", "target", "split"}]
train, valid, test = (df[df["split"] == name] for name in ("train", "validation", "test"))
```

## Protocol

1. Use only the official `split` column. Never train or tune on `validation` + `test` together.
2. No look-ahead: features at row `t` use data at or before `t` only. Do not add future bars, labels or derived leakage.
3. Handle missing values with TabPFN-4's native NaN support or a fit-on-train-only pipeline.
4. Report ROC-AUC, log loss, Brier score and reliability on `test`; include at least one baseline (for example logistic regression or gradient boosting) with the same split.
5. Save benchmark charts at 300 dpi with the shared theme (`shared/kc_plot_theme.py`).

## Submission layout

```text
door-01-go-big-tabpfn4/
├── README.md              # this brief
├── submission/            # notebook or script that reproduces validation + test metrics
└── results/               # metrics.json + benchmark.png (KC dark theme)
```

Checklist before opening a pull request:

- [ ] Reproducible script/notebook with fixed seeds and documented runtime
- [ ] Metrics only from the official `split`
- [ ] Charts generated with `kc_plot_theme.save_figure`
- [ ] `python3 shared/security_scan.py` prints `0 findings`
- [ ] No raw caches, credentials or absolute local paths committed

**Status note:** The dataset and brief are ready. Submission code and results
are not yet present in this folder.
