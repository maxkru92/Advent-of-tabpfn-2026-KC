# Door 08 — TabPFN-4 Thinking

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 08 of 8 · Status: **Open** · Deadline: **2026-12-29**

| | |
| --- | --- |
| **Status** | Open — scaffold ready, submission code pending |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-29 (29 December 2026) |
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

## Setup

Run from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -r requirements.txt                       # numpy, pandas, pyarrow, playwright
pip install playwright && playwright install chromium # optional: only for PNG chart export (Google Chrome is auto-detected)
pip install tabpfn                                    # official TabPFN-4 instructions, if model inference is needed
```

Rebuild shared assets (already committed; only needed after changes):

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into [`src/`](src/__init__.py).

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

```python
from shared.kc_echarts_renderer import render_kc_chart

render_kc_chart(
    option,
    title="Door 08 · Context benchmark",
    subtitle="Brier score by context · official test split (9 contexts)",
    takeaway="<one-sentence core message>",
    source="shared/datasets/door08_tabpfn4_thinking.parquet",
    rows=4344,
    metric="Brier score (test, macro mean)",
    out_png="door-08-tabpfn4-thinking/results/context_benchmark.png",
    out_html="door-08-tabpfn4-thinking/results/context_benchmark.html",
)
```

**Results placeholder:** `results/*.png` — until results exist, `results/` contains only `.gitkeep`. Every chart is committed as a deterministic 2× Retina PNG (default 700×410 CSS → 1400×820 px) named `results/*.png`, paired with `results/*.html` and embedded in this README.

## Submission layout

```text
door-08-tabpfn4-thinking/
├── README.md          # brief, setup, charts, protocol
├── pyproject.toml     # door package metadata
├── src/__init__.py    # submission code lives in src/
├── data/.gitkeep      # local scratch only — raw data is never committed
├── results/.gitkeep   # metrics.json, results/*.png, results/*.html
└── VIDEO_SCRIPT.md    # 60-second demo script
```

Checklist before opening a pull request:

- [ ] Reproducible code in `src/` with fixed seeds and documented runtime
- [ ] Metrics only from the official `split` (per context + macro mean)
- [ ] At least one baseline and calibration metrics (Brier, log loss, reliability) reported
- [ ] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [ ] `VIDEO_SCRIPT.md` finalized and consistent with the reported numbers
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [ ] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 60-second demo script (hook, dataset, method, result, takeaway); fill in the final numbers once results exist.

**Status note:** Dataset and brief are ready. Submission code and results are
not yet present in this folder.
