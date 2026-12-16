# Door 10 — Best Predictive Agent

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 10 of 8 · Status: **Open** · Deadline: **2026-12-31**

| | |
| --- | --- |
| **Status** | Open — scaffold, track brief pending |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-31 (31 December 2026) |
| **Dataset** | Agent's choice from `shared/datasets/` or a clean, secret-free dataset added by the team |
| **Task** | Agentic predictive workflow built around TabPFN-4 |
| **Primary metrics** | Defined with the submission; must include calibration, a naive baseline and reproducibility |

## Objective

Build the best **predictive agent**: an agentic workflow that plans a
forecasting task, selects and validates features, builds in-context datasets,
runs TabPFN-4 (plus tool calls where useful), checks its own leakage and
calibration, and reports honest out-of-sample metrics.

This folder is an honest placeholder: the detailed agent track brief is still
being finalized. Shared datasets from Doors 01, 08 and 15 are available now if
the brief allows them.

## Example directions

- A tool-using agent that chooses between the shared datasets and produces a calibrated forecast report.
- A self-checking pipeline: leakage detector → feature builder → TabPFN-4 fit → calibration report.
- An agent that explains its context-window and feature-selection decisions.

## Guardrails

1. **No credential leakage:** the agent never prints or stores API keys; `.env` stays ignored; `python3 shared/security_scan.py` must report `0 findings`.
2. **No look-ahead:** every feature must be point-in-time; targets may only use future data for evaluation.
3. **Reproducible runs:** fixed seeds, pinned dependencies and a run log without secrets or local paths.
4. **Honest reporting:** report failed runs and calibration gaps; do not select hyperparameters on test.
5. **Cost and latency:** document runtime, token usage and model calls per run.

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

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into [`src/`](src/__init__.py). Any configuration example stays placeholder-only (`*.example`), never a real `.env`.

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

```python
from shared.kc_echarts_renderer import render_kc_chart

render_kc_chart(
    option,
    title="Door 10 · Agent benchmark",
    subtitle="<metric> on official test split",
    takeaway="<one-sentence core message>",
    source="shared/datasets/<dataset>.parquet",  # replace with the final dataset path
    rows=0,                                      # replace with the plotted dataset row count
    metric="<primary metric> (test)",
    out_png="door-10-best-predictive-agent/results/benchmark.png",
    out_html="door-10-best-predictive-agent/results/benchmark.html",
)
```

**Results placeholder:** `results/*.png` — until results exist, `results/` contains only `.gitkeep`. Every chart is committed as a deterministic 2× Retina PNG (default 700×410 CSS → 1400×820 px) named `results/*.png`, paired with `results/*.html` and embedded in this README.

## Submission layout

```text
door-10-best-predictive-agent/
├── README.md          # brief, setup, charts, protocol
├── pyproject.toml     # door package metadata
├── src/__init__.py    # agent code lives in src/ (+ config example, placeholders only)
├── data/.gitkeep      # local scratch only — raw data is never committed
├── results/.gitkeep   # metrics.json, results/*.png, results/*.html, run_log.md (redacted)
└── VIDEO_SCRIPT.md    # 60-second demo script
```

Checklist before opening a pull request:

- [ ] Reproducible agent code in `src/` with fixed seeds, pinned dependencies and documented runtime
- [ ] Metrics only from the official split; calibration, a naive baseline and cost/latency reported
- [ ] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [ ] Redacted run log without secrets or local paths
- [ ] `VIDEO_SCRIPT.md` finalized and consistent with the reported numbers
- [ ] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [ ] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 60-second demo script (hook, dataset, method, result, takeaway); fill in the final numbers once results exist.

**Status note:** Scaffold only; the benchmark contract and dataset link will
be published before the deadline.
