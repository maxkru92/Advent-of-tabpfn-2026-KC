# Door 15 — TabPFN REL

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 15 of 8 · Status: **Open** · Deadline: **2027-01-05**

| | |
| --- | --- |
| **Status** | Open — scaffold ready, submission code pending |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2027-01-05 (5 January 2027) |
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
6. Render charts with `render_kc_chart(...)` from [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md); commit a deterministic 2× Retina PNG plus interactive HTML under `results/`.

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
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html) — rendered from this door's dataset.

```python
from shared.kc_echarts_renderer import render_kc_chart

render_kc_chart(
    option,
    title="Door 15 · Reliability curve",
    subtitle="ECE / reliability on official test split · chronological 70/15/15",
    takeaway="<one-sentence core message>",
    source="shared/datasets/door15_rel_vol_regime.parquet",
    rows=4164,
    metric="ECE / reliability (test)",
    out_png="door-15-tabpfn-rel/results/reliability.png",
    out_html="door-15-tabpfn-rel/results/reliability.html",
)
```

**Results placeholder:** `results/*.png` — until results exist, `results/` contains only `.gitkeep`. Every chart is committed as a deterministic 2× Retina PNG (default 700×410 CSS → 1400×820 px) named `results/*.png`, paired with `results/*.html` and embedded in this README.

## Submission layout

```text
door-15-tabpfn-rel/
├── README.md          # brief, setup, charts, protocol
├── pyproject.toml     # door package metadata
├── src/__init__.py    # submission code lives in src/
├── data/.gitkeep      # local scratch only — raw data is never committed
├── results/.gitkeep   # metrics.json, results/*.png, results/*.html
└── VIDEO_SCRIPT.md    # 60-second demo script
```

Checklist before opening a pull request:

- [ ] Reproducible code in `src/` with fixed seeds and documented runtime
- [ ] Metrics only from the official `split` (ROC-AUC, log loss, Brier, ECE, reliability)
- [ ] At least one baseline and a proper scoring rule (Brier or log loss) reported
- [ ] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [ ] `VIDEO_SCRIPT.md` finalized and consistent with the reported numbers
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [ ] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 60-second demo script (hook, dataset, method, result, takeaway); fill in the final numbers once results exist.

**Status note:** Dataset and brief are ready. Submission code and results are
not yet present in this folder.
