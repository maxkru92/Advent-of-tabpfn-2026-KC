# Door 03 — Impress the Grandmaster

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 03 of 8 · Status: **Open** · Deadline: **2026-12-24**

| | |
| --- | --- |
| **Status** | Open — scaffold, detailed track brief pending |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-24 (24 December 2026) |
| **Dataset** | To be linked here; shared datasets are usable in the meantime |
| **Task** | Open-format TabPFN-4 showcase |
| **Primary metrics** | Defined by the submission protocol (must include calibration and a naive baseline) |

## Objective

"Impress the Grandmaster" is the open-format door: build a standout, honest
TabPFN-4 workflow on a problem you care about — feature engineering, context
design, ensembling, speed, interpretability or a domain-specific pipeline.

This folder is an honest placeholder. The detailed track brief and any
official dataset have not been frozen yet; nothing here claims otherwise.

### What is already available

- Shared, anonymized benchmark datasets in [`shared/datasets/`](../shared/datasets/MANIFEST.json)
  (Doors 01, 08, 15) — usable if the track brief allows it.
- KC Orderflow Terminal chart renderer in [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) with the binding spec in [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md).
- Pre-commit security gate in [`../shared/security_scan.py`](../shared/security_scan.py).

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
    title="Door 03 · Benchmark result",
    subtitle="<metric> on official test split",
    takeaway="<one-sentence core message>",
    source="shared/datasets/<dataset>.parquet",  # replace with the final dataset path
    rows=0,                                      # replace with the plotted dataset row count
    metric="<primary metric> (test)",
    out_png="door-03-impress-grandmaster/results/benchmark.png",
    out_html="door-03-impress-grandmaster/results/benchmark.html",
)
```

**Results placeholder:** `results/*.png` — until results exist, `results/` contains only `.gitkeep`. Every chart is committed as a deterministic 2× Retina PNG (default 700×410 CSS → 1400×820 px) named `results/*.png`, paired with `results/*.html` and embedded in this README.

## Submission layout

```text
door-03-impress-grandmaster/
├── README.md          # brief, setup, charts, protocol
├── pyproject.toml     # door package metadata
├── src/__init__.py    # submission code lives in src/
├── data/.gitkeep      # local scratch only — raw data is never committed
├── results/.gitkeep   # metrics.json, results/*.png, results/*.html
└── VIDEO_SCRIPT.md    # 60-second demo script
```

General rules that apply to every door:

1. Point-in-time features only; no look-ahead and no test-set tuning.
2. Publish metrics with a fixed seed, one naive baseline and a proper scoring rule (Brier or log loss).
3. Render charts with `render_kc_chart(...)` (KC Terminal Card, mandatory bottom legend) and save them as `results/*.png` + `results/*.html`.
4. Run `python3 shared/security_scan.py` → `0 findings` before committing.
5. Never commit raw caches, `.env` files or credentials.

Checklist before opening a pull request:

- [ ] Reproducible code in `src/` with fixed seeds and documented runtime
- [ ] Metrics only from the official split (or a documented public/clean protocol)
- [ ] At least one baseline and one calibration metric reported
- [ ] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [ ] `VIDEO_SCRIPT.md` finalized and consistent with the reported numbers
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [ ] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 60-second demo script (hook, dataset, method, result, takeaway); fill in the final numbers once results exist.

**Status note:** This door is reserved and scaffolded; the final brief, dataset
and scoring details will be added before the deadline.
