# Door 10 — Best Predictive Agent

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 10 of 8 · Status: **Ready · Verified (offline demo)** · Deadline: **2026-12-31**

| | |
| --- | --- |
| **Status** | Ready · Verified — submission complete (offline-demo benchmark verified; live path implemented) |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-31 (31 December 2026) |
| **Dataset** | [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) · [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) |
| **Task** | Two-stage Predictive Quant Agent — deterministic router + preflight guardrail + TabPFN-4 breakout tool |
| **Primary metrics** | Router accuracy, ROC-AUC, PR-AUC, Brier, Brier Skill Score, Log-Loss, ECE, LOFO drivers |

## Objective

Build the best **predictive agent**: an agentic workflow that classifies natural-language questions,
answers exact data lookups without ML hallucination, validates every prediction request with a
fail-closed preflight guardrail, runs a calibrated and explainable TabPFN-4 tool, and reports honest
out-of-sample metrics including calibration and failure modes.

This is the **offline-demo verified submission**. `--offline-demo` is the default and needs no API
key or GPU; `--live` uses a real TabPFN-4 backend and fails closed with exit code `2` when no backend
or key is available. The committed `results/metrics.json` is labelled
`meta.execution_mode = "offline_demo"`, `meta.live_tabpfn_used = false`,
`engine = "tabpfn4_offline_surrogate"`, `display_name = "TabPFN-4 · offline demo"`. It is a real,
seeded evaluation on the official splits using a scikit-learn HistGradientBoosting surrogate — it is
**not** a live TabPFN-4 API result.

## Architecture

```text
natural-language question
        │
        ▼
 Stage 1 — Intent & Schema Router (src/agent.py, deterministic keyword scores, no LLM key needed)
   ├── LOOKUP     → exact pandas aggregation (max / min / mean / median / count on a split column)
   ├── PREDICTION → Preflight Guardrail (src/tabpfn_tool.py, fail closed)
   │                   row limit ≤ 500 · feature limit ≤ 64 · numeric features
   │                   target present & valid · binary target values
   │                   chronology / leakage check (ts_utc ascending, split order by row_order)
   │                   native NaN preservation warning (12 all-NaN columns kept as NaN)
   │                        │
   │                        ▼
   │               TabPFN-4 tool (offline-demo surrogate | live tabpfn / tabpfn_client)
   │                   → calibrated probability · entropy · 90% CI windows · LOFO drivers
   └── AMBIGUOUS  → clarifying question + concrete schema suggestions (datasets, metrics, splits)
```

- **Tool schema** exported as `TABPFN_TOOL_DEFINITION` (OpenAI function-calling shape) and
  `ANTHROPIC_TABPFN_TOOL` (Anthropic `input_schema` shape) in `src/agent.py`.
- **Live path:** `src/tabpfn_tool.py` imports `tabpfn` (local) or `tabpfn_client` (remote, reads the
  `TABPFN_API_KEY` environment variable), fits only on the official train split and Platt-calibrates
  on the official validation split. Missing package or key raises `LiveBackendUnavailable`; the CLI
  exits non-zero. Unit tests cover the failure path and a mocked live backend (`tests/test_agent.py`).
- **Running an actual LLM planner** is optional and not required: the offline deterministic router is
  the reference implementation; the exported tool schema plugs into OpenAI/Anthropic tool calling.

## Datasets & scope

| Property | Value |
| --- | --- |
| Primary prediction dataset | `shared/datasets/door08_tabpfn4_thinking.parquet` — 4,344 rows, 9 PIT contexts, 26 features (12 all-NaN option-surface features preserved as `NaN`) |
| Official split (all horizons) | train 3,042 · validation 654 · test 648 (chronological 70/15/15 within each context) |
| Prediction scope | `0dte` horizon · train 1,050 · validation 225 · test 225 rows (ES/SPX/SPY × 75 test rows) |
| Positive rate (`target=1`) | train 0.4667 · validation 0.5867 · test 0.4578 |
| Lookup dataset | `shared/datasets/door15_rel_vol_regime.parquet` — 4,164 rows, 21 features, official split 2,915 / 625 / 624 |
| Target | binary MDQO `pfn_context` label `y` (UI label: breakout probability `P(target=1)`; not a tradeable definition) |

The tool is deliberately scoped to the official `0dte` horizon; PREDICTION requests for other horizons
return a structured `unsupported_horizon` error with the supported list instead of silently scoring
out-of-domain rows. All features are point-in-time; 12 all-NaN columns stay `NaN` (the live TabPFN-4
path uses native missingness handling; the offline surrogate uses HistGradientBoosting native NaN
splits).

## Router

| Intent | Example triggers | Action |
| --- | --- | --- |
| `LOOKUP` | "What was the maximum VIX level in the door15 test split?" · "How many rows are in the test split of door08?" · "positive rate of the target …" | Exact pandas aggregation; no ML; returns metric, aggregation, split, value, row count, source |
| `PREDICTION` | "Which 0DTE contexts have the highest breakout probability today?" · "Rank the ES 0DTE windows … and show the top drivers." | Preflight guardrail → TabPFN tool → calibrated context windows + LOFO explanation |
| `AMBIGUOUS` | "How does the market look right now?" · "Should I trade today?" · "What is the best setup?" | Clarifying question with concrete schema suggestions (datasets, metrics, splits) |

Scoring rules: lookup cues (`max`, `min`, `mean`, `how many`, `what was`, `positive rate`, …) score 2,
plus 1 for a recognised metric and 1 for split/dataset terms; prediction cues (`probability`,
`predict`, `breakout`, `forecast`, `rank`, `score`, …) score 2, plus 1 for scope terms
(`context`, `window`, `0dte`, `swing`) and 1 for ranking phrases (`top`, `highest`, `best` with
context/probability). An explicit lookup cue without a recognised metric is penalised, so vague
questions fall back to `AMBIGUOUS`. Labelled router test suite: **13/13 = 1.00 accuracy**.

## Results (offline-demo mode, official 0dte test split, n=225)

**Mode label:** `offline_demo` · engine `tabpfn4_offline_surrogate` (HistGradientBoosting
`max_depth=2`, `max_iter=100`, seed 20261216, Platt/sigmoid calibration on the official validation
split) · `live_tabpfn_used = false` · runtime 0.73 s · 0 external API calls. All numbers are copied
from [`results/metrics.json`](results/metrics.json).

| Model | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 · offline demo** (calibrated surrogate) | **0.5734** | **0.5238** | **0.2657** | **−0.0702** | 0.7482 | 0.1458 |
| Logistic Regression baseline | 0.4606 | 0.4280 | 0.2721 | −0.0958 | 0.7456 | 0.1299 |
| HistGradientBoosting (uncalibrated) | 0.4266 | 0.4215 | 0.2852 | −0.1488 | 0.7759 | 0.1608 |
| Climatology (train prevalence 0.4667) | 0.5000 | 0.4578 | 0.2483 | 0.0000 | 0.6897 | 0.0089 |

BSS reference: Brier score of the train-prevalence climatology (`0.2483`). The offline-demo tool has
the best ranking quality of the learned models (ROC-AUC 0.5734, PR-AUC 0.5238 vs 0.4578 test
prevalence) and beats both learned baselines on Brier, but its Brier score is **worse than
climatology** (BSS −0.0702) and ECE is 0.1458 — see [Failure modes & limitations](#failure-modes--limitations).

| Symbol (n=75 each) | ROC-AUC | PR-AUC | Brier | BSS | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| ES | 0.5361 | 0.5052 | 0.2789 | −0.1232 | 0.1539 |
| SPX | 0.5884 | 0.5478 | 0.2545 | −0.0249 | 0.1619 |
| SPY | 0.5929 | 0.5481 | 0.2638 | −0.0626 | 0.1293 |

### Context-window predictions and chart

15 chronological windows (5 per symbol, `n=15` rows each) are ranked by mean calibrated probability;
the 90% CI is the normal approximation for the mean probability. **2 of 15 windows clear the 0.58
action threshold:** `SPY 0DTE W2` P=0.6214 (90% CI 0.4155–0.8274, observed rate 0.3333) and
`SPY 0DTE W1` P=0.6124 (90% CI 0.4055–0.8193, observed rate 0.6000). Next: `ES 0DTE W2` P=0.5710,
`SPX 0DTE W2` P=0.5642, `SPX 0DTE W1` P=0.5543.

![Door 10 agent breakout context predictions](results/agent_prediction_output.png)

*KC Terminal Card rendered with `render_kc_chart(...)` from `shared/kc_echarts_renderer.py` —
deterministic 2× Retina PNG (1400×820 px), offline-demo surrogate; interactive version:
[`results/agent_prediction_output.html`](results/agent_prediction_output.html).*

### LOFO global drivers (offline-demo surrogate, test 0dte, deterministic sample of 120 rows)

Leave-one-feature-out occlusion: replace one feature with its train median and measure the mean
probability change.

| Rank | Feature | Mean \|ΔP\| | Mean ΔP | Direction |
| :---: | --- | ---: | ---: | --- |
| 1 | `rv_30m` | 0.0741 | −0.0701 | decreases |
| 2 | `hy_corr` | 0.0684 | −0.0684 | decreases |
| 3 | `vix` | 0.0580 | −0.0261 | decreases |
| 4 | `kyle_lambda` | 0.0408 | +0.0317 | increases |
| 5 | `avwap_dist_pct` | 0.0340 | +0.0012 | increases |
| 6 | `rv_5m` | 0.0269 | −0.0269 | decreases |
| 7 | `poc_dist_pct` | 0.0210 | +0.0076 | increases |
| 8 | `hurst` | 0.0073 | −0.0073 | decreases |

### LOOKUP exactness and tool response

- `"What was the maximum VIX level in the door15 test split?"` → **22.32** (624 rows), identical to
  `pandas` (`door15.query("split == 'test'")["vix"].max()`); `lookup_check.match = true`.
- PREDICTION tool response includes: calibrated probability, entropy (bits) and confidence,
  structured rationale, 5 LOFO drivers, 90% CI windows, guardrail result with native-NaN warnings and
  the 12 all-NaN feature names.
- Example explanation (highest-probability ES 0dte test row): `P(target=1)=0.782 (entropy 0.76 bits,
  confidence 0.24)`, top LOFO drivers `avwap_dist_pct (+0.134)`, `poc_dist_pct (+0.068)`,
  `rv_30m (−0.039)`.

## Demo CLI

Run from the door folder (also works from the repo root via
`python3 door-10-best-predictive-agent/src/demo_cli.py --demo --offline-demo`):

```bash
python3 -m src.demo_cli --demo --offline-demo
```

The demo runs four representative queries end-to-end with routing trace and writes
[`results/demo_transcript.json`](results/demo_transcript.json) (deterministic, no timestamps):

```text
1/4  LOOKUP      "What was the maximum VIX level in the door15 test split?"
     trace: route: intent=LOOKUP confidence=0.93 → lookup: pandas_exact metric=vix split=test → answer: ok
     answer: vix=22.32 on door15_rel_vol_regime test split (624 rows, exact pandas aggregation)

2/4  PREDICTION  "Which 0DTE contexts have the highest breakout probability today?"
     trace: route: intent=PREDICTION confidence=0.93 → preflight: ok=True rows=225 features=26
            → tabpfn_tool: predict mode=offline-demo engine=tabpfn4_offline_surrogate rows=225
            → explain: lofo_drivers=5 → answer: top_contexts=8 above_threshold=2
     answer: 2/15 0DTE windows above P>=0.58; top window=SPY 0DTE W2 P=0.621 (90% CI 0.415–0.827)

3/4  PREDICTION  "Which ES 0DTE windows rank highest for breakout probability and what drives the top window?"
     trace: preflight: ok=True rows=225 features=26 → tabpfn_tool: predict … rows=75 → explain: lofo_drivers=5
     answer: 0/5 ES 0DTE windows above P>=0.58; top window=ES 0DTE W2 P=0.571 (90% CI 0.361–0.781)

4/4  AMBIGUOUS   "How does the market look right now?"
     trace: clarify: schema_suggestions=3
     clarify: asks LOOKUP vs PREDICTION question with 3 concrete schema suggestions
```

Single query: `python3 -m src.demo_cli --query "What was the maximum VIX level in the door15 test split?" --offline-demo`.

## Decision rule

1. Score each `0dte` test window (15 rows) with its mean calibrated probability and a 90% CI.
2. **Action threshold: P ≥ 0.58** (gold dashed markLine in the chart). Below 0.58 the agent returns
   "no action".
3. 2 of 15 windows clear the threshold (`SPY 0DTE W2`, `SPY 0DTE W1`). Their 90% CIs are wide
   (≈ ±0.21) and overlap the threshold, so treat the signal as a research flag, not a trade signal.
4. Never act on a stale or failed guardrail: if preflight fails (row/feature limits, missing/invalid
   target, shuffled/reversed chronology or split leakage) the tool is not called.
5. This is a research benchmark, not investment advice.

## Failure modes & limitations

- **Offline surrogate, not live TabPFN-4.** The committed results use a deterministic
  HistGradientBoosting surrogate (`tabpfn4_offline_surrogate`, labelled "TabPFN-4 · offline demo").
  The live path (`tabpfn` / `tabpfn_client` + `TABPFN_API_KEY`) is implemented and tested with mocks
  and fails closed when unavailable, but it was not run against a real backend in this environment.
- **Negative Brier Skill Score.** Despite the best ROC-AUC/PR-AUC among learned models, the surrogate
  has Brier 0.2657 vs climatology 0.2483 (BSS −0.0702) and ECE 0.1458. Root causes: weak out-of-sample
  signal on this small slice, prevalence drift (validation 0.5867 vs test 0.4578) shifting the Platt
  calibration, and only 225 test rows. Do not read the threshold flags as calibrated edge.
- **Wide window uncertainty.** Each window is only 15 rows; 90% CIs are roughly ±0.21 and overlap
  the threshold. `n=75` per-symbol metrics are noisy (ES ROC-AUC 0.5361 vs SPY 0.5929).
- **Label semantics.** `target` is the MDQO binary context label `y`; "breakout probability" is the
  agent UI name for `P(target=1)`, not a tradeable breakout definition.
- **Missing features.** 12 of 26 features are all-NaN in the shared export and are preserved as NaN;
  they cannot contribute in the offline surrogate. The model uses the 14 informative columns plus
  native NaN handling.
- **Router is rule-based.** The deterministic keyword router handles the 13 labelled test queries
  but can misroute novel paraphrases; vague or mixed questions go to AMBIGUOUS and ask for
  clarification. The 13-query suite is self-authored and is a sanity check, not an independent
  benchmark. LOOKUP supports an enumerated metric list (see schema suggestions) and defaults to
  `split=test`, `dataset=door15_rel_vol_regime` when omitted. Symbols are matched as uppercase
  `ES`/`SPX`/`SPY` (plus `e-mini`, `S&P`).
- **Tool scope.** The prediction tool is scoped to the `0dte` horizon; other horizons return
  `unsupported_horizon`. No multi-turn state or external LLM planning is used in offline mode.
- **LOFO is an occlusion heuristic.** Replacing a feature with its train median measures model
  sensitivity, not causality; correlated features share credit.
- **Cost.** Offline demo: 0 external API calls, 0 tokens, 0.73 s runtime (single-run measurement; model metrics and transcript are deterministic); no latency SLA benchmarked.

## Setup

Run from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -r requirements.txt                       # numpy, pandas, pyarrow, playwright
pip install scikit-learn                              # offline surrogate + baselines
pip install playwright && playwright install chromium # optional: only for PNG chart export (Google Chrome is auto-detected)
pip install tabpfn                                    # optional for --live (or tabpfn_client + TABPFN_API_KEY, remote)
```

Rebuild shared assets (already committed; only needed after changes):

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code lives in [`src/`](src/__init__.py)
and tests in [`tests/test_agent.py`](tests/test_agent.py).

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

Chart script: [`src/plot_agent_output.py`](src/plot_agent_output.py) reads `results/metrics.json` and renders
[`results/agent_prediction_output.png`](results/agent_prediction_output.png) (1400×820 px) +
[`results/agent_prediction_output.html`](results/agent_prediction_output.html) (legend: calibrated
probability in `#00e5ff`, 90% CI band, action threshold 0.58 in `#d4af37`).

## Reproduce

From the door folder:

```bash
python3 src/benchmark_agent.py --offline-demo   # writes results/metrics.json (~0.7 s)
python3 src/plot_agent_output.py                # writes results/agent_prediction_output.png + .html
python3 -m src.demo_cli --demo --offline-demo   # writes results/demo_transcript.json
python3 -m pytest tests -q                      # 23 tests, no network
cd .. && python3 shared/security_scan.py        # OK — 0 findings
```

From the repository root the same scripts work as
`python3 door-10-best-predictive-agent/src/benchmark_agent.py --offline-demo` and
`python3 -m pytest door-10-best-predictive-agent/tests -q`.
Live mode: `python3 src/benchmark_agent.py --live` or `python3 -m src.demo_cli --demo --live`
(needs `tabpfn` or `tabpfn_client` plus the `TABPFN_API_KEY` environment variable; exits `2` if unavailable).

## Submission layout

```text
door-10-best-predictive-agent/
├── README.md                     # brief, architecture, results, limitations
├── pyproject.toml                # door package metadata
├── src/
│   ├── __init__.py
│   ├── agent.py                  # tool schema, deterministic router, LOOKUP/PREDICTION orchestration
│   ├── tabpfn_tool.py            # preflight guardrails, dual-mode TabPFN adapter, LOFO explanation
│   ├── metrics_utils.py          # ROC-AUC/PR-AUC/Brier/BSS/Log-Loss/ECE and CI helpers
│   ├── benchmark_agent.py        # offline-demo / live benchmark → results/metrics.json
│   ├── plot_agent_output.py      # KC Terminal Card chart → results/agent_prediction_output.png/.html
│   └── demo_cli.py               # interactive CLI with routing trace → results/demo_transcript.json
├── tests/
│   └── test_agent.py             # 23 tests (router, preflight, LOFO, live mock, CLI, outputs)
├── data/.gitkeep                 # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json              # metrics + router suite + LOFO + context windows
│   ├── demo_transcript.json      # 4-query demo transcript (deterministic)
│   ├── agent_prediction_output.png
│   └── agent_prediction_output.html
└── VIDEO_SCRIPT.md               # 90-second demo script with exact numbers
```

Checklist:

- [x] Reproducible agent code in `src/` with fixed seed `20261216`
- [x] Metrics only from the official `split` (0dte test slice, 225 rows); no test tuning
- [x] Baselines (Logistic Regression, uncalibrated HistGradientBoosting, climatology) + Brier/BSS/Log-Loss/ECE
- [x] LOFO drivers, entropy, 90% CI windows and structured rationale
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded above
- [x] Preflight guardrail fails closed before any TabPFN call; live path fails closed without backend/key
- [x] `VIDEO_SCRIPT.md` finalized with exact numbers from `results/metrics.json`
- [x] `pytest` (22 passed) and `python3 shared/security_scan.py` (0 findings in door files)
- [x] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 90-second demo script with the exact routing, lookup and
prediction numbers from this submission.
