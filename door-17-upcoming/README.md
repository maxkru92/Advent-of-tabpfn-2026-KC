# Door 17 — Upcoming

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 17 of 8 · Status: **Upcoming** · Opens: **2026-12-17**

| | |
| --- | --- |
| **Status** | Upcoming — opens on 2026-12-17 |
| **Opens** | 2026-12-17 (17 December 2026) |
| **Deadline** | To be announced when the door opens |
| **Dataset** | To be announced |
| **Task** | Placeholder — task brief inserted on opening day |
| **Primary metrics** | To be defined with the brief |

## Objective

<!-- DOOR-BRIEF:START -->
_Placeholder: the Door 17 task brief is inserted here on 2026-12-17 using [`../shared/DOOR_PROMPT_TEMPLATE.md`](../shared/DOOR_PROMPT_TEMPLATE.md)._
<!-- DOOR-BRIEF:END -->

## Dataset

<!-- DOOR-DATASET:START -->
_Placeholder: dataset link, rows, features, target, splits, positive rate and missingness policy are filled in from [`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json) on opening day._
<!-- DOOR-DATASET:END -->

## Protocol

<!-- DOOR-PROTOCOL:START -->
_Placeholder: evaluation protocol, naive baselines, calibration metric and any door-specific experiments are inserted with the brief._
<!-- DOOR-PROTOCOL:END -->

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

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into [`src/`](src/__init__.py). On opening day, replace the placeholder package name with the final track slug.

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design, rendered through `render_kc_chart` in [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md).

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

```python
from shared.kc_echarts_renderer import render_kc_chart

render_kc_chart(
    option,
    title="Door 17 · <chart title>",
    subtitle="<metric> on official test split",
    takeaway="<one-sentence core message>",
    source="shared/datasets/<dataset>.parquet",  # replace on opening day
    rows=0,                                      # replace with the plotted dataset row count
    metric="<primary metric> (test)",
    out_png="door-17-upcoming/results/<name>.png",  # update path if the folder is renamed
    out_html="door-17-upcoming/results/<name>.html",
)
```

**Results placeholder:** `results/*.png` — until results exist, `results/` contains only `.gitkeep`. Every chart is committed as a deterministic 2× Retina PNG (default 700×410 CSS → 1400×820 px) named `results/*.png`, paired with `results/*.html` and embedded in this README.

## Opening-day playbook

[`OPENING_DAY_PLAYBOOK.md`](OPENING_DAY_PLAYBOOK.md) — executable step-by-step runbook for 2026-12-17: brief intake, local dataset selection from `shared/datasets/MANIFEST.json`, mandatory protocol (chronological split, naive + GBDT baselines, Brier/BSS/ECE, leaky control, live TabPFN-4 cache/timing), KC ECharts charts, and final gates.

## Submission layout

```text
door-17-upcoming/
├── README.md              # brief, setup, charts, protocol
├── OPENING_DAY_PLAYBOOK.md # step-by-step opening-day runbook
├── pyproject.toml         # door package metadata
├── src/
│   ├── __init__.py
│   ├── data_gate.py       # reusable fail-closed schema / split / leakage gate
│   ├── live_client.py     # fail-closed live TabPFN-4 + --offline-demo fallback
│   └── plot_template.py   # KC ECharts template via shared/kc_echarts_renderer.py
├── tests/test_smoke_skeleton.py # split, leakage, schema and skeleton checks
├── data/.gitkeep          # local scratch only — raw data is never committed
├── results/.gitkeep       # metrics.json, results/*.png, results/*.html
└── VIDEO_SCRIPT.md        # 60-second demo script
```

## Opening-day checklist

- [ ] Replace header/status and the Objective, Dataset and Protocol placeholders with the final brief (use [`../shared/DOOR_PROMPT_TEMPLATE.md`](../shared/DOOR_PROMPT_TEMPLATE.md))
- [ ] Rename the folder/package if the final track slug is known; update the root `README.md` door row (Status Open, opens/deadline, dataset)
- [ ] Document the official dataset (splits, schema, provenance) in `shared/datasets/MANIFEST.json`
- [ ] Update [`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) with the final scenes and numbers
- [ ] Reproducible code in `src/` with fixed seeds, at least one naive baseline, one GBDT baseline and a calibration metric (Brier/BSS/ECE)
- [ ] Reusable skeleton gates pass: `pytest door-17-upcoming/tests -q` and `data_gate.py --validate <dataset_id>`
- [ ] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [ ] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — scaffolded 60-second script; update scenes and numbers on opening day.

**Status note:** Reserved placeholder. The brief, dataset and deadline are published here when the door opens on 2026-12-17.
