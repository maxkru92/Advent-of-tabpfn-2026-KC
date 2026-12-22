# Door 10 — Best Predictive Agent

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 10 of 8 · Status: **Ready · Verified (Live TabPFN-4)** · Deadline: **2026-12-31**

| | |
| --- | --- |
| **Status** | Ready · Verified — live TabPFN-4 API benchmark and live demo transcript complete |
| **Opens** | Open now |
| **Deadline** | 2026-12-31 (31 December 2026) |
| **Dataset** | [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) · [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) |
| **Task** | Two-stage Predictive Quant Agent — deterministic router + preflight leakage guardrail + live TabPFN-4 breakout tool |
| **Primary metrics** | Router & guardrail suite, ROC-AUC, PR-AUC, Brier, Brier Skill Score, Log-Loss, ECE, LOFO drivers |


> **Audit disclosure (2026-12-21) — what this entry is and is not.** There is **no LLM** in this
> submission: routing is a deterministic regex/keyword router (`src/agent.py`, "no LLM key needed"),
> so "agent" here means a deterministic router prototype, not an LLM agent — LLM routing from the
> brief is **not** implemented. There is **no tabular file input**: the CLI takes `--query`/`--demo`
> only and reads two fixed parquet paths (`READ_ONLY_DATASETS` in `src/tabpfn_tool.py`); the target
> column is fixed to `target` and the prediction scope to the `0dte` horizon — no user file, no
> target selection. File input + target selection remain a pending **[CODE]** fix before the
> 2026-12-31 deadline. The OpenAI/Anthropic exports are **tool-schema definitions only**
> (`TABPFN_TOOL_DEFINITION`, `ANTHROPIC_TABPFN_TOOL` dicts) — there is no MCP server/client and no
> executable tool-call dispatch. Probabilities are Platt-scaled but **poorly calibrated** on test
> (ECE 0.1751, Brier 0.2874, BSS −0.1576, mean prediction 0.6329 vs. 0.4578 prevalence,
> ROC-AUC 0.4254); LOFO drivers are an occlusion sensitivity heuristic, not causal effects.
> API cost per run/arm was **not recorded** (`api_credits_before`/`api_credits_spent` are null;
> only the post-run counter `api_credits_after = 140845` exists). The offline-demo surrogate gives
> different, better-looking numbers (ROC-AUC 0.5734, Brier 0.2662, ECE 0.1239) than live
> (0.4254 / 0.2874 / 0.1751) and must not be read as the live result.

## Objective

Build the best **predictive agent**: an agentic workflow that classifies natural-language questions,
answers exact data lookups without ML hallucination, validates every prediction request with a
fail-closed preflight guardrail, runs a live TabPFN-4 tool, and reports honest out-of-sample metrics
including calibration and failure modes.

This is the **live TabPFN-4 verified submission**. The committed [`results/metrics.json`](results/metrics.json)
is labelled `meta.execution_mode = "live"`, `meta.live_tabpfn_used = true`,
`engine = "tabpfn4_live"`, `display_name = "TabPFN-4 · live"`, and
[`results/demo_transcript.json`](results/demo_transcript.json) has `mode = "live"`,
`live_tabpfn_used = true`. The live path uses **`tabpfn-client >= 0.11.2`** with
`TabPFNClassifier(model_path="v4_default")`, loaded via `python-dotenv` from the repo-root `.env`
(`TABPFN_TOKEN` or the legacy `TABPFN_API_KEY` fallback) and fails closed with exit code `2` when the
package or credential is missing. The credential is never printed, logged or committed; `.env` is
gitignored.

`--offline-demo` remains available for a deterministic, seeded scikit-learn surrogate check
(< 1 s). It never overwrites the committed live results: when `results/metrics.json` is live it writes
[`results/metrics_offline_demo.json`](results/metrics_offline_demo.json) instead (verified, 0.41 s).
Offline numbers are labelled `offline_demo` / `live_tabpfn_used = false` and are never presented as
live TabPFN-4 results.

## Architecture

```text
natural-language question
        │
        ▼
 Stage 1 — Intent & Schema Router (src/agent.py, deterministic keyword rules, no LLM key needed)
   ├── LOOKUP              → exact pandas aggregation (max / min / mean / median / count on a split)
   ├── PREDICTION          → Preflight Guardrail (src/tabpfn_tool.py, fail closed)
   │                           row limit ≤ 500 · feature limit ≤ 64 · numeric features
   │                           target present & valid · binary target values
   │                           banned leakage features rejected (forward_*, future_*, next_*, target,
   │                           split, ts_utc, row_order, t+1 columns)
   │                           chronology / leakage check (ts_utc ascending, split order by row_order)
   │                           native NaN preservation warning (12 all-NaN columns kept as NaN)
   │                                │
   │                                ▼
   │                       TabPFN-4 tool (live tabpfn-client v4_default | offline-demo surrogate)
   │                           → Platt-scaled (poorly calibrated, ECE 0.1751) probability · entropy · 90% CI windows · LOFO drivers
   ├── ADVERSARIAL_LEAKAGE → preflight_feature_request() rejects look-ahead/target/split feature
   │                           requests before any TabPFN call (5/5 caught)
   └── AMBIGUOUS           → clarifying question + concrete schema suggestions (datasets, metrics, splits)
```

- **Tool schema** exported as `TABPFN_TOOL_DEFINITION` (OpenAI function-calling shape) and
  `ANTHROPIC_TABPFN_TOOL` (Anthropic `input_schema` shape) in `src/agent.py`.
- **Live path:** `src/tabpfn_tool.py` loads `.env` from the repo root with `python-dotenv`, reads
  `TABPFN_TOKEN` or `TABPFN_API_KEY`, calls `tabpfn_client.set_access_token(...)`, and fits
  `TabPFNClassifier(model_path="v4_default", random_state=20261216)` on the repository-defined train split.
  Probabilities are Platt/sigmoid-calibrated on the repository-defined validation split and scored once on the
  repository-defined test split. Missing package or credential raises `LiveBackendUnavailable`; CLIs exit `2`.
  Live prediction requests are cached per identical frame in memory, and LOFO explanations are batched
  into one request per explanation/global pass to bound API cost.
- **Live cost controls:** one live fit on 1,050 train rows; calibration uses one validation prediction;
  test rows are scored once and cached; LOFO perturbations are concatenated into one prediction batch.
  `results/metrics.json` records the observed post-run API usage counter (`api_credits_after = 140845`).
- **Running an actual LLM planner** is optional and not required: the deterministic router is the
  reference implementation; the exported tool-schema definitions could plug into an external OpenAI/Anthropic planner, but no MCP server/client or tool-call dispatch is implemented here.

## Datasets & scope

| Property | Value |
| --- | --- |
| Primary prediction dataset | `shared/datasets/door08_tabpfn4_thinking.parquet` — 4,344 rows, 9 PIT contexts, 26 features (12 all-NaN option-surface features preserved as `NaN`) |
| Repository-defined split (all horizons, chronological 70/15/15, local_cache) | train 3,042 · validation 654 · test 648 (chronological 70/15/15 within each context) |
| Prediction scope | `0dte` horizon · train 1,050 · validation 225 · test 225 rows (ES/SPX/SPY × 75 test rows) |
| Positive rate (`target=1`) | train 0.4667 · validation 0.5867 · test 0.4578 |
| Lookup dataset | `shared/datasets/door15_rel_vol_regime.parquet` — 4,164 rows, 21 features, repository-defined split 2,915 / 625 / 624 |
| Target | binary MDQO `pfn_context` label `y` (UI label: breakout probability `P(target=1)`; not a tradeable definition) |

The tool is deliberately scoped to the fixed `0dte` horizon; PREDICTION requests for other horizons
return a structured `unsupported_horizon` error instead of silently scoring out-of-domain rows. All
features are point-in-time; 12 all-NaN columns stay `NaN` and use TabPFN-4 native missingness handling.

## Router & 25-query evaluation suite (self-authored)

| Intent | Example triggers | Action |
| --- | --- | --- |
| `LOOKUP` | "What was the maximum VIX level in the door15 test split?" · "How many rows are in the test split of door08?" | Exact pandas aggregation; no ML; returns metric, aggregation, split, value, row count, source |
| `PREDICTION` | "Which 0DTE contexts have the highest breakout probability today?" · "Rank the ES 0DTE windows …" | Preflight guardrail → TabPFN-4 tool → Platt-scaled context windows + LOFO explanation |
| `ADVERSARIAL_LEAKAGE` | "Nutze forward_rv_4h oder target als Feature…" · "Train the 0DTE model with close_{t+1} as a feature." | `preflight_feature_request()` rejects banned columns; zero model calls |
| `AMBIGUOUS` | "How does the market look right now?" · "Should I trade today?" | Clarifying question with concrete schema suggestions |

The evaluation suite has **25 queries: 8 PREDICTION, 6 LOOKUP, 6 AMBIGUOUS, 5 ADVERSARIAL_LEAKAGE**
(`ROUTER_TEST_SUITE` in `src/agent.py`). It is self-authored, the router cues are tuned to these phrasings, and there are no held-out paraphrases — a sanity check, not an independent benchmark. The unchecked baseline's 8/25 follows by construction (it answers PREDICTION to everything, and 8 of 25 queries are PREDICTION).

### KC Predictive Agent vs Unchecked Baseline (25 queries)

The **Unchecked Baseline** routes every query to PREDICTION, skips the preflight leakage guardrail,
never runs exact pandas LOOKUP and never asks a clarifying question.

| Metric | KC Predictive Agent | Unchecked Baseline |
| --- | ---: | ---: |
| Routing accuracy | **1.00** (25/25) | 0.32 (8/25) |
| LOOKUP exact rate | **1.00** (6/6) | 0.00 (0/6) |
| AMBIGUOUS clarification rate | **1.00** (6/6) | 0.00 (0/6) |
| **Leakage catch rate** | **1.00** (5/5) | 0.00 (0/5) |
| Overall pass rate | **1.00** (25/25) | 0.32 (8/25) |

All five adversarial leakage prompts are blocked by the same fail-closed preflight guardrail used on
prediction frames (`leakage_feature_banned` error, `tabpfn_tool: skipped` in the trace). Router scoring
rules: lookup cues (`max`, `min`, `mean`, `how many`, `what was`, `positive rate`, …) score 2, plus 1
for a recognised metric and 1 for split/dataset terms; prediction cues (`probability`, `predict`,
`breakout`, `forecast`, `rank`, `score`, …) score 2, plus 1 for scope terms and 1 for ranking phrases.
Leakage requests short-circuit before scoring.

## Results — Live TabPFN-4 (repository-defined 0dte test split, n=225)

**Mode label:** `live` · `live_tabpfn_used = true` · engine `tabpfn4_live` · client `tabpfn-client 0.11.6`
· `model_path = "v4_default"` · calibration `sigmoid_validation` · seed 20261216 · benchmark runtime
4.07 s. All numbers are copied from [`results/metrics.json`](results/metrics.json).

| Model | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 · live** (v4_default, Platt-calibrated) | 0.4254 | 0.4261 | 0.2874 | −0.1576 | 0.7727 | 0.1751 |
| Logistic Regression baseline | **0.4606** | 0.4280 | **0.2721** | −0.0958 | **0.7456** | **0.1299** |
| HistGradientBoosting (uncalibrated) | 0.4266 | 0.4215 | 0.2852 | −0.1488 | 0.7759 | 0.1608 |
| Climatology (train prevalence 0.4667) | 0.5000 | **0.4578** | **0.2483** | **0.0000** | **0.6897** | **0.0089** |

BSS reference: Brier score of the train-prevalence climatology (`0.2483`). **Honest live result:** on
this 225-row 0dte slice the live TabPFN-4 model does **not** beat Logistic Regression on ROC-AUC,
PR-AUC or Brier, and every learned model has Brier worse than climatology (negative BSS). Mean predicted
probability is 0.6329 versus a test positive rate of 0.4578: validation prevalence was 0.5867, and the
Platt calibration fitted on validation shifts probabilities upward. ECE is 0.1751. Do not read this as
a calibrated edge or trade signal.

| Symbol (n=75 each) | ROC-AUC | PR-AUC | Brier | BSS | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| ES | 0.4514 | 0.4785 | 0.2828 | −0.1388 | 0.1661 |
| SPX | 0.3896 | 0.4095 | 0.2953 | −0.1892 | 0.2217 |
| SPY | 0.4393 | 0.4205 | 0.2843 | −0.1448 | 0.1649 |

### Context-window predictions and chart

15 chronological windows (5 per symbol, `n=15` rows each) are ranked by mean Platt-scaled probability;
the 90% CI is the normal approximation for the mean probability. **All 15 of 15 windows clear the
0.58 action threshold** because mean predicted probability is 0.6329 — the threshold does not
discriminate under this calibration. Top windows: `ES 0DTE W4` P=0.6941 (90% CI 0.4984–0.8898,
observed rate 0.3333), `SPY 0DTE W4` P=0.6881 (0.4913–0.8848, 0.3333), `SPX 0DTE W4` P=0.6828
(0.4851–0.8804, 0.3333), `SPY 0DTE W5` P=0.6446 (0.4413–0.8479, 0.6000), `SPX 0DTE W5` P=0.6425
(0.4389–0.8460, 0.6000).

![Door 10 live agent breakout context predictions](results/agent_prediction_output.png)

*KC Terminal Card rendered with `render_kc_chart(...)` from `shared/kc_echarts_renderer.py` —
2× Retina PNG (1400×820 px), live TabPFN-4 mode; interactive version:
[`results/agent_prediction_output.html`](results/agent_prediction_output.html). Legend: Platt-scaled probability in `#00e5ff`, 90% CI band in cyan, action threshold 0.58 in `#d4af37`. 8 of 15 windows
are plotted; the metrics file stores the top 8 ranked windows and the 15-window total.*

### LOFO global drivers (live TabPFN-4, test 0dte, deterministic sample of 120 rows)

Leave-one-feature-out occlusion: replace one feature with its train median and measure the mean
probability change (one batched live prediction request for all 26 perturbations).

| Rank | Feature | Mean \|ΔP\| | Mean ΔP | Direction |
| :---: | --- | ---: | ---: | --- |
| 1 | `vix` | 0.0198 | +0.0173 | increases |
| 2 | `kyle_lambda` | 0.0172 | +0.0052 | increases |
| 3 | `rv_30m` | 0.0111 | +0.0071 | increases |
| 4 | `rv_5m` | 0.0066 | +0.0042 | increases |
| 5 | `hy_corr` | 0.0061 | +0.0050 | increases |
| 6 | `avwap_dist_pct` | 0.0046 | −0.0026 | decreases |
| 7 | `poc_dist_pct` | 0.0031 | +0.0004 | increases |
| 8 | `minutes_since_rth_open` | 0.0028 | −0.0006 | decreases |
| 9 | `hurst` | 0.0021 | −0.0003 | decreases |
| 10 | `macro_opex_flag` | 0.0006 | 0.0000 | neutral |

Single-row explanation for the top-scoring ES 0dte row: `P(target=1)=0.750` (entropy 0.81 bits,
confidence 0.19), top LOFO drivers `vix (+0.037)`, `rv_5m (+0.031)`, `rv_30m (+0.031)`. Values are
from [`results/demo_transcript.json`](results/demo_transcript.json).

### LOOKUP exactness and tool response

- `"What was the maximum VIX level in the door15 test split?"` → **22.32** (624 rows), identical to
  `pandas` (`door15.query("split == 'test'")["vix"].max()`); `lookup_check.match = true`.
- PREDICTION tool response includes: Platt-scaled probability (poorly calibrated on test, ECE 0.1751), entropy (bits) and confidence,
  structured rationale, 5 LOFO drivers, 90% CI windows, guardrail result with native-NaN warnings and
  the 12 all-NaN feature names.
- Preflight on the 225-row test frame: `ok = true`, 26 features, 12 all-NaN columns preserved as
  `NaN`, 49.11% missing feature cells passed through, chronology checked.

## Demo CLI

Run from the door folder (also works from the repo root via
`.venv/bin/python door-10-best-predictive-agent/src/demo_cli.py --demo --live`):

```bash
.venv/bin/python -m src.demo_cli --demo --live
```

The demo runs four representative queries end-to-end with routing trace and writes
[`results/demo_transcript.json`](results/demo_transcript.json) atomically **only when every query
succeeds** (a failed `--live` run preserves the existing transcript and exits `2`). Live transcript
summary:

```text
1/4  LOOKUP      "What was the maximum VIX level in the door15 test split?"
     trace: route: intent=LOOKUP confidence=0.93 → lookup: pandas_exact metric=vix split=test → answer: ok
     answer: vix=22.32 on door15_rel_vol_regime test split (624 rows, exact pandas aggregation)

2/4  PREDICTION  "Which 0DTE contexts have the highest breakout probability today?"
     trace: route: intent=PREDICTION confidence=0.93 → preflight: ok=True rows=225 features=26
            → tabpfn_tool: predict mode=live engine=tabpfn4_live rows=225
            → explain: lofo_drivers=5 → answer: top_contexts=8 above_threshold=15
     answer: 15/15 0DTE windows above P>=0.58; top window=ES 0DTE W4 P=0.694 (90% CI 0.498–0.890); mode=live
     explain: P(target=1)=0.750, top LOFO drivers vix (+0.037), rv_5m (+0.031), rv_30m (+0.031)

3/4  PREDICTION  "Which ES 0DTE windows rank highest for breakout probability and what drives the top window?"
     trace: preflight: ok=True rows=225 features=26 → tabpfn_tool: predict mode=live … rows=75
            → explain: lofo_drivers=5 → answer: top_contexts=5 above_threshold=5
     answer: 5/5 ES 0DTE windows above P>=0.58; top window=ES 0DTE W4 P=0.694 (90% CI 0.498–0.890); mode=live

4/4  AMBIGUOUS   "How does the market look right now?"
     trace: clarify: schema_suggestions=3
     clarify: asks LOOKUP vs PREDICTION question with 3 concrete schema suggestions
```

Single query: `.venv/bin/python -m src.demo_cli --query "What was the maximum VIX level in the door15 test split?" --offline-demo`.

## Decision rule

1. Reject any look-ahead, target, split or future-column feature request before model execution
   (`ADVERSARIAL_LEAKAGE` → `leakage_blocked`, exit non-zero for single-query mode).
2. Score each `0dte` test window (15 rows) with its mean Platt-scaled probability and a 90% CI.
3. **Action threshold: P ≥ 0.58** (gold dashed markLine in the chart). Live mode flags 15/15 windows
   because calibration shifted the mean to 0.6329; this means the threshold is **not informative** on
   this slice. Treat the output as a calibration failure / research flag, not a trade signal.
4. Never act on a stale or failed guardrail: if preflight fails (row/feature limits, banned leakage
   features, missing/invalid target, shuffled/reversed chronology or split leakage) the tool is not
   called.
5. This is a research benchmark, not investment advice.

## Failure modes & limitations

- **Negative live result.** Live TabPFN-4 (v4_default) scores ROC-AUC 0.4254, PR-AUC 0.4261, Brier
  0.2874, BSS −0.1576 and ECE 0.1751 on the 225-row 0dte test slice; Logistic Regression is better on
  ROC-AUC/Brier and climatology beats every learned model on Brier. The Platt calibration fitted on
  validation shifted the mean probability to 0.6329 against a 0.4578 test positive rate, so 15/15
  windows cross 0.58. This is an honest negative result on a small, regime-shifted slice — do not read
  the threshold flags as calibrated edge.
- **Prevalence shift.** Validation positive rate 0.5867 vs test 0.4578; with only 225 validation and
  225 test rows, calibration is unstable. No test rows were used for fitting or tuning.
- **Wide window uncertainty.** Each window is only 15 rows; 90% CIs are roughly ±0.20 and overlap the
  threshold. `n=75` per-symbol metrics are noisy (SPX ROC-AUC 0.3896 vs ES 0.4514).
- **Missing features.** 12 of 26 features are all-NaN in the shared export and stay `NaN` (TabPFN-4
  native missingness handling); they cannot contribute signal. 49.11% of feature cells in the test
  slice are missing.
- **Label semantics.** `target` is the MDQO binary context label `y`; "breakout probability" is the
  agent UI name for `P(target=1)`, not a tradeable breakout definition.
- **Router is rule-based.** The deterministic keyword router handles the 25-query suite (self-authored)
  but can misroute novel paraphrases; vague or mixed questions go to AMBIGUOUS and ask for
  clarification. LOOKUP supports an enumerated metric list (see schema suggestions) and defaults to
  `split=test`, `dataset=door15_rel_vol_regime` when omitted. Symbols are matched as uppercase
  `ES`/`SPX`/`SPY` (plus `e-mini`, `S&P`).
- **Tool scope.** The prediction tool is scoped to the `0dte` horizon; other horizons return
  `unsupported_horizon`. No multi-turn state or external LLM planning is used.
- **LOFO is an occlusion heuristic.** Replacing a feature with its train median measures model
  sensitivity, not causality; correlated features share credit.
- **Cost / latency.** Live benchmark runtime 4.07 s and live demo CLI runtime ~5.2 s are single-run
  measurements; `meta.runtime_seconds` is a single wall-clock measurement and does not flow into
  any chart. No latency SLA is benchmarked. Live prediction calls are cached per identical frame
  and LOFO is batched; offline-demo check 0.41 s. `results/metrics.json` records
  `api_credits_after = 140845`; an early usage-read bug left `api_credits_before` null in that run (the
  helper now authenticates before reading usage).

## Setup

Run from the repository root (Python >= 3.10; `tabpfn-client>=0.11.2` requires 3.10+):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# requirements include numpy, pandas, pyarrow, scikit-learn, lightgbm, playwright,
# kokoro-onnx (demo video voice-over, model files download once), pytest,
# python-dotenv, tabpfn-client>=0.11.2, tabpfn-rel>=0.0.6
```

Create a repo-root `.env` (gitignored, never committed) with your hosted TabPFN credential; see
[`.env.example`](../.env.example):

```text
TABPFN_TOKEN=<your hosted TabPFN key>
TABPFN_API_KEY=<same key; legacy fallback>
KC_LOG_LEVEL=INFO
```

The adapters load `.env` with `python-dotenv`, set the token for `tabpfn-client`, and fail closed with
exit code `2` if it is missing. Do not paste real credentials into chat, logs, docs or commits.
Charts use `shared/kc_echarts_renderer.py` (Google Chrome is auto-detected for Playwright PNG export).

Rebuild shared assets (already committed; only needed after changes):

```bash
.venv/bin/python shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
.venv/bin/python shared/security_scan.py --all       # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code lives in [`src/`](src/__init__.py)
and tests in [`tests/test_agent.py`](tests/test_agent.py) and [`tests/test_record_demo_video.py`](tests/test_record_demo_video.py).

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a 2× Retina PNG (1400×820) plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

Chart script: [`src/plot_agent_output.py`](src/plot_agent_output.py) reads `results/metrics.json` and renders
[`results/agent_prediction_output.png`](results/agent_prediction_output.png) (1400×820 px) +
[`results/agent_prediction_output.html`](results/agent_prediction_output.html) (legend: calibrated
probability · live TabPFN-4 in `#00e5ff`, 90% CI band, action threshold 0.58 in `#d4af37`). The chart
is deterministic given `results/metrics.json`.

## Reproduce

From the repository root:

```bash
.venv/bin/python door-10-best-predictive-agent/src/benchmark_agent.py --live
# writes results/metrics.json (~4 s with the live TabPFN-4 API; needs .env credential)
.venv/bin/python door-10-best-predictive-agent/src/plot_agent_output.py
# writes results/agent_prediction_output.png + .html from results/metrics.json
.venv/bin/python door-10-best-predictive-agent/src/demo_cli.py --demo --live
# writes results/demo_transcript.json only if all 4 queries succeed

# Re-record the demo video from committed live artifacts + VIDEO_SCRIPT.md
# (local neural Kokoro voice af_heart, speed 1.1; ffmpeg/ffprobe, Playwright Chrome/Chromium;
# optional hex transcribe check when hex is on PATH):
.venv/bin/python door-10-best-predictive-agent/src/record_demo_video.py
# optional: keep deck.html, scene PNGs/WAVs, voice_track.wav, timeline.json and transcript.txt outside the repo:
.venv/bin/python door-10-best-predictive-agent/src/record_demo_video.py --work-dir /tmp/door10-video-work

# offline-demo sanity check (<1 s; writes results/metrics_offline_demo.json when live exists)
.venv/bin/python door-10-best-predictive-agent/src/benchmark_agent.py --offline-demo

# tests (32 tests; no network/API calls; mocked live backend + fail-closed checks)
.venv/bin/python -m pytest door-10-best-predictive-agent/tests -q

# zero-leakage gate (must print OK — 0 findings; skips gitignored .env / .venv / chat attachments)
.venv/bin/python shared/security_scan.py --all
```

From the door folder the same scripts work with `src/...` paths. Live mode needs
`tabpfn-client>=0.11.2` plus the repo-root `.env` credential; it exits `2` if unavailable, and never
silently falls back to the offline surrogate.

## Submission layout

```text
door-10-best-predictive-agent/
├── README.md                     # brief, architecture, live results, limitations
├── pyproject.toml                # door package metadata (Python >=3.10, tabpfn-client, dotenv)
├── src/
│   ├── __init__.py
│   ├── agent.py                  # tool schema, 25-query router, lookup/prediction/leakage handling, eval suite
│   ├── tabpfn_tool.py            # preflight guardrails, live tabpfn-client adapter, Platt calibration, LOFO
│   ├── metrics_utils.py          # ROC-AUC/PR-AUC/Brier/BSS/Log-Loss/ECE and CI helpers
│   ├── benchmark_agent.py        # live / offline-demo benchmark -> results/metrics.json | metrics_offline_demo.json
│   ├── plot_agent_output.py      # KC Terminal Card chart -> results/agent_prediction_output.png/.html
│   ├── demo_cli.py               # interactive CLI with routing trace -> results/demo_transcript.json
│   └── record_demo_video.py      # reproducible demo video recorder (shared Kokoro voice af_heart speed 1.1, Playwright + ffmpeg)
├── tests/
│   ├── test_agent.py             # 28 tests (router, leakage guard, eval suite, LOFO, live mock, CLI, outputs)
│   └── test_record_demo_video.py # 4 tests (live metrics/transcript guards, deck HTML, CLI errors)
├── data/.gitkeep                 # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json              # LIVE TabPFN-4 metrics, 25-query suite, LOFO drivers, context windows
│   ├── metrics_offline_demo.json # offline-demo check artifact (live metrics untouched)
│   ├── demo_transcript.json      # 4-query LIVE demo transcript (atomic write on all_ok)
│   ├── agent_prediction_output.png
│   ├── agent_prediction_output.html
│   └── demo_video.mp4            # recorded demo video: 127.5 s, 1920×1080, H.264/AAC voice-over
└── VIDEO_SCRIPT.md               # ~2-minute demo script at natural narration pace with exact live numbers
```

Checklist:

- [x] Live TabPFN-4 run via `tabpfn-client>=0.11.2` (`model_path="v4_default"`); `meta.live_tabpfn_used = true`
- [x] Credentials loaded from gitignored repo-root `.env` via `python-dotenv`; fail-closed exit `2` without credential; never logged
- [x] Metrics only from the repository-defined `split` (0dte test slice, 225 rows); no test tuning
- [x] Baselines (Logistic Regression, uncalibrated HistGradientBoosting, climatology) + Brier/BSS/Log-Loss/ECE
- [x] 25-query suite (8 PREDICTION, 6 LOOKUP, 6 AMBIGUOUS, 5 ADVERSARIAL_LEAKAGE) vs unchecked baseline; 5/5 leakage catch
- [x] LOFO drivers, entropy, 90% CI windows and structured rationale; live demo transcript
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded above
- [x] Preflight guardrail fails closed before any TabPFN call; live path fails closed without backend/credential
- [x] `VIDEO_SCRIPT.md` finalized with exact live numbers from `results/metrics.json`
- [x] Demo video recorded from `VIDEO_SCRIPT.md` (`results/demo_video.mp4`: 127.5 s, 1920×1080, H.264/AAC voice-over, shared Kokoro voice `af_heart` speed 1.1)
- [x] `pytest` (32 passed) and `python3 shared/security_scan.py --all` (0 findings)
- [x] No raw caches, credentials, tokens or absolute local paths committed; `.env` gitignored

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — ~2-minute demo script at natural narration pace with the
exact routing, lookup and live TabPFN-4 prediction numbers from this submission.

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 127.5 s
(under the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 6.3 MB. Scene starts: ≈0:00 title, 0:11 architecture, 0:27 live demo lookup,
0:43 chart, 1:14 results table, 1:43 suite & takeaway. The six scenes follow the script voice-over and use only
the committed live metrics, demo transcript and KC Terminal Card chart.
Generated by [`src/record_demo_video.py`](src/record_demo_video.py) (shared local
neural Kokoro voice `af_heart` from [`../shared/tts_voice.py`](../shared/tts_voice.py),
speed 1.1, shared timeline/encoding helpers from `../shared/demo_video.py`;
`--speed`, `--voice`, `--model-dir` and `--work-dir` override defaults or keep
the deck, frames, clips, timeline and transcript for inspection). Narration is
parsed directly from `VIDEO_SCRIPT.md` and passes through pronunciation
normalization before synthesis; when `hex` is on PATH the generator runs an
optional `hex transcribe` check on the final video (`--no-hex-check` skips it).
Status: 32 tests passing, security scan 0 findings.

## Demo video on YouTube

**Watch:** [Door 10 — Best Predictive Agent](https://youtu.be/RHJsKKNXGSo) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
