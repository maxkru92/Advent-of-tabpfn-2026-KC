# Door 01 — Go Big with TabPFN-4

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 01 of 8 · Status: **Open** · Deadline: **2026-12-22**

| | |
| --- | --- |
| **Status** | Open — scaffold ready, submission code pending |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-22 (22 December 2026) |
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
5. Render benchmark charts with `render_kc_chart(...)` from [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md); commit a deterministic 2× Retina PNG plus interactive HTML under `results/`.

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
    title="Door 01 · Model comparison",
    subtitle="ROC-AUC on official test split · chronological 70/15/15",
    takeaway="<one-sentence core message>",
    source="shared/datasets/door01_go_big.parquet",
    rows=16800,
    metric="ROC-AUC (test)",
    out_png="door-01-go-big-tabpfn4/results/benchmark.png",
    out_html="door-01-go-big-tabpfn4/results/benchmark.html",
)
```

**Results placeholder:** `results/*.png` — until results exist, `results/` contains only `.gitkeep`. Every chart is committed as a deterministic 2× Retina PNG (default 700×410 CSS → 1400×820 px) named `results/*.png`, paired with `results/*.html` and embedded in this README.

## Submission layout

```text
door-01-go-big-tabpfn4/
├── README.md          # brief, setup, charts, protocol
├── pyproject.toml     # door package metadata
├── src/__init__.py    # submission code lives in src/
├── data/.gitkeep      # local scratch only — raw data is never committed
├── results/.gitkeep   # metrics.json, results/*.png, results/*.html
└── VIDEO_SCRIPT.md    # 60-second demo script
```

Checklist before opening a pull request:

- [ ] Reproducible code in `src/` with fixed seeds and documented runtime
- [ ] Metrics only from the official `split`
- [ ] At least one baseline and a proper scoring rule (Brier or log loss) reported
- [ ] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [ ] `VIDEO_SCRIPT.md` finalized and consistent with the reported numbers
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [ ] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 60-second demo script (hook, dataset, method, result, takeaway); fill in the final numbers once results exist.

**Status note:** The dataset and brief are ready. Submission code and results
are not yet present in this folder.
