# Door 08 — TabPFN-4 Thinking

| | |
| --- | --- |
| **Deadline** | 2026-12-29 (29 December 2026) |
| **Status** | Open — scaffold ready, submission code pending |
| **Dataset** | [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) |
| **Task** | Binary classification across nine in-context market windows |
| **Primary metrics** | ROC-AUC, Brier score, log loss (per context + macro mean) |

## Objective

This door is about **context engineering** with TabPFN-4: how should the
in-context training window be built, ordered, sized and cleaned when features
are sparse and partially missing? The benchmark bundles the nine MDQO
point-in-time context windows (ES / SPX / SPY × 0DTE / swing-short / swing)
in one self-contained table.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 4,344 across 9 contexts (500 / 458 / 490 per symbol) |
| Features | 26 numeric (PIT feature contract) |
| Size | 0.106 MB (Parquet, zstd) |
| Positive rate | 0.510 |
| Splits | train 3,042 · validation 654 · test 648 (chronological 70/15/15 within each context) |
| Meta columns | `context`, `symbol`, `horizon`, `row_order` |

Feature groups (from the source manifest):

- **Rough vol & macro:** `hurst`, `rv_5m`, `rv_30m`, `vix`, `us10y`, `hy_corr`
- **Dealer gamma:** `net_gex_norm`, `spot_flip_dist_pct`, `call_wall_dist_pct`, `put_wall_dist_pct`
- **Microstructure:** `kyle_lambda`, `fragility`, `atm_spread_bps`, `avwap_dist_pct`, `poc_dist_pct`
- **Vol surface:** `atm_iv`, `iv_minus_rv`, `skew_25d`, `ssvi_residual`, `net_vanna`, `net_charm`
- **Session / horizon:** `horizon_0dte`, `horizon_short_swing`, `horizon_swing`, `minutes_since_rth_open`, `macro_opex_flag`

The source follows a `PIT_ONLY_NO_LOOK_AHEAD` law: 12 option-surface features
are fully missing in the local cache and `us10y` is populated in ~2% of rows.
These `NaN` values are intentional and preserved — handling missingness is part
of the challenge.

**Target:** binary context label `y` from the MDQO `pfn_context` export
(positive rate ≈ 0.51). Row order is chronological within each context.

```python
import pandas as pd

df = pd.read_parquet("shared/datasets/door08_tabpfn4_thinking.parquet")
features = [c for c in df.columns if c not in {"context", "symbol", "horizon", "row_order", "target", "split"}]
```

## Suggested experiments

1. Vary context size (for example subsample train rows) and context ordering (chronological vs shuffled vs recency-weighted).
2. Compare TabPFN-4 with native NaN handling against fit-on-train imputation.
3. Ablate feature groups (`rough_vol_macro`, `microstructure`, `session_horizon`).
4. Report calibration (Brier, reliability diagram) for every context, not only pooled metrics.

## Submission layout

```text
door-08-tabpfn4-thinking/
├── README.md
├── submission/            # reproducible notebook/script
└── results/               # metrics.json + benchmark.png
```

Checklist: official split only, fixed seeds, baseline included, charts via
`kc_plot_theme`, `python3 shared/security_scan.py` → `0 findings`.

**Status note:** Dataset and brief are ready. Submission code and results are
not yet present in this folder.
