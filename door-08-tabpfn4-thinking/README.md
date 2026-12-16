# Door 08 — TabPFN-4 Thinking

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 08 of 8 · Status: **Ready · Verified (offline demo)** · Deadline: **2026-12-29**

| | |
| --- | --- |
| **Status** | Ready · Verified — offline-demo benchmark + unit tests (live path implemented and mock-tested; see mode note) |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-29 (29 December 2026) |
| **Dataset** | [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) |
| **Task** | Binary classification across nine in-context market windows |
| **Primary metrics** | ROC-AUC, PR-AUC, Brier score, Brier Skill Score, log loss (pooled + per horizon) |

> **Mode note (important):** The numbers in this README and in `results/metrics.json`
> are from the seeded **offline demo** (model outputs deterministic; measured latency varies slightly) (`meta.execution_mode = "offline_demo"`,
> `meta.live_tabpfn_used = false`): scikit-learn surrogates on the real official
> splits, **not live TabPFN-4 API results**. The real TabPFN-4 path is implemented
> in `src/tabpfn_adapter.py` and `src/benchmark_thinking.py --live`; it fails loudly
> when the package or `TABPFN_API_KEY` is missing and is unit-tested with a mocked
> client. Live numbers must be regenerated with `--live` in an environment with
> TabPFN-4 access.

## Objective

This door is about **thinking budget and context engineering** with TabPFN-4: when
is extra test-time reasoning worth its latency, and when should a fast path handle
the routine ticks? The benchmark bundles nine MDQO point-in-time context windows
(ES / SPX / SPY × 0DTE / swing-short / swing) in one self-contained table and asks
for an honest comparison of:

- **Thinking OFF** — fast path, low compute;
- **Thinking ON** — higher-capacity reasoning, higher latency;
- **Adaptive KC Hybrid Gate** — `should_use_thinking(...)` keeps routine ticks OFF
  and escalates only uncertain `0dte` ticks or rows with high effective missingness.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 4,344 across 9 contexts (500 / 458 / 490 per symbol) |
| Features | 26 numeric (PIT feature contract) |
| Size | 0.106 MB (Parquet, zstd) |
| Positive rate | 0.510 (train 0.546 · validation 0.569 · test 0.284) |
| Splits | train 3,042 · validation 654 · test 648 (chronological 70/15/15 within each context) |
| Horizons | `0dte` (noisy intraday) · `short_swing` (medium vol; raw `swing_short`) · `swing` (calm trend) |
| Meta columns | `context`, `symbol`, `horizon`, `row_order` |

Feature groups (from the source manifest):

- **Rough vol & macro:** `hurst`, `rv_5m`, `rv_30m`, `vix`, `us10y`, `hy_corr`
- **Dealer gamma:** `net_gex_norm`, `spot_flip_dist_pct`, `call_wall_dist_pct`, `put_wall_dist_pct`
- **Microstructure:** `kyle_lambda`, `fragility`, `atm_spread_bps`, `avwap_dist_pct`, `poc_dist_pct`
- **Vol surface:** `atm_iv`, `iv_minus_rv`, `skew_25d`, `ssvi_residual`, `net_vanna`, `net_charm`
- **Session / horizon:** `horizon_0dte`, `horizon_short_swing`, `horizon_swing`, `minutes_since_rth_open`, `macro_opex_flag`

The source follows a `PIT_ONLY_NO_LOOK_AHEAD` law: 12 option-surface features are
100% missing across the dataset and `us10y` is populated in ~2% of rows (and is
all-NaN in train). These `NaN` values are preserved — no imputation is applied to
the stored data; the Thinking ON surrogate's HistGradientBoosting branch consumes
native NaNs, while the OFF surrogate and the ablation baseline use train-only
median imputation. **Effective missingness** is measured over the 14 columns that
are not structurally all-NaN (raw 26-column missingness is ~50% on every row and
carries no row-level signal).

**Target:** binary context label `y` from the MDQO `pfn_context` export.

## Results (offline demo)

Reproduce with `python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --offline-demo`
(~8 s, deterministic except measured latency) and `src/plot_pareto.py`. Exact
values live in [`results/metrics.json`](results/metrics.json).

### Model definitions (offline surrogates)

| Variant | Offline surrogate engine | Offline-demo display name |
| --- | --- | --- |
| Thinking OFF | median impute + standard scale + LogisticRegression (C=0.1) | TabPFN-4 Thinking OFF · offline demo |
| Thinking ON | soft-voting ensemble: HistGradientBoosting (native NaN) + ExtraTrees + RandomForest | TabPFN-4 Thinking ON · offline demo |
| Hybrid | `should_use_thinking(horizon, p_off, missingness)` routing OFF → ON | Adaptive KC Hybrid Gate · offline demo |

BSS = `1 - Brier_model / Brier_climatology` with climatology = **train** positive
rate (0.545694), i.e. the deployable reference known before the test period.

### Pooled test split (648 rows) — offline demo

| Variant | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking OFF | 0.3958 | 0.3075 | 0.3157 | −0.1613 | 0.8289 |
| Thinking ON | 0.4261 | 0.2346 | 0.2854 | −0.0498 | 0.7690 |
| Adaptive KC Hybrid | 0.4082 | 0.3126 | 0.3158 | −0.1619 | 0.8292 |

Validation split (654 rows): Thinking OFF Brier 0.2355 / BSS +0.0419 / ROC-AUC
0.6218 / PR-AUC 0.7219 / Log-Loss 0.6631; Thinking ON Brier 0.2583 / BSS −0.0510
/ ROC-AUC 0.5424 / PR-AUC 0.6352 / Log-Loss 0.7102; Hybrid Brier 0.2419 / BSS
+0.0157 / ROC-AUC 0.6030 / PR-AUC 0.7152 / Log-Loss 0.6764.

### Per-horizon test split — offline demo

| Horizon | Rows | Brier OFF | Brier ON | Brier Hybrid | Δ Brier ON (OFF−ON) | Δ Brier Hybrid (OFF−Hybrid) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0dte` | 225 | 0.2746 | 0.2696 | 0.2772 | **+0.0050** | −0.0027 |
| `short_swing` | 219 | 0.2931 | 0.2999 | 0.2920 | −0.0068 | +0.0010 |
| `swing` | 204 | 0.3853 | 0.2872 | 0.3840 | **+0.0981** | +0.0013 |

Per-horizon test ROC-AUC / PR-AUC: `0dte` OFF 0.3995 / 0.3894, ON 0.4296 / 0.4086,
Hybrid 0.4072 / 0.3923; `short_swing` OFF 0.7070 / 0.6309, ON 0.4076 / 0.2323,
Hybrid 0.7109 / 0.6343; `swing` OFF 0.6276 / 0.1563, ON 0.2922 / 0.0649, Hybrid
0.6324 / 0.1596. Positive Δ Brier = Thinking helps.

### Adaptive Thinking Gate (tuned on validation only) — offline demo

- **Policy:** escalate to Thinking ON iff `(horizon == "0dte" and |p_off - 0.5| < 0.04)` OR `effective_missingness > 0.20`.
- **Tuning:** margin grid 0.01…0.30 on validation, routed-share band `[0.20, 0.30]`; chosen margin **0.04** (136/654 = **20.8%** validation routed share, inside the band).
- **Test routing:** 107/648 = **16.5%** of ticks routed to ON (`0dte` 46.7%, `short_swing` 0.5%, `swing` 0.5%); the missingness rule alone fired on 3 test rows (0 validation rows).
- **Latency/compute (measured, 32 sample rows × 4 repeats, single-row predict):**

| Variant | mean ms | p50 ms | p99 ms | Relative compute cost (mean vs OFF) | Within 200 ms budget |
| --- | ---: | ---: | ---: | ---: | :---: |
| Thinking OFF | 0.736 | 0.731 | 0.971 | 1.00× | yes |
| Thinking ON | 28.708 | 28.498 | 39.334 | 39.01× | yes |
| Adaptive Hybrid | 4.304 | 0.736 | 32.706 | 5.85× | yes |

- **Extra latency vs always-ON (mean):** 12.8% (hybrid mean 4.30 ms vs OFF 0.74 ms; ON 28.71 ms).
- **Gain capture (pre-registered target: ≥90% of ON Brier gain at ~25% extra latency):**
  - Validation: Thinking ON **loses** 0.0228 Brier vs OFF, so no positive gain exists to capture (capture ratio `null`).
  - Test: Thinking ON gains 0.0303 Brier vs OFF, but the hybrid changes Brier by −0.0002 (capture ratio **−0.5%**, target **not met**). Routed share is within the ~25% latency target (16.5% test, 20.8% validation), but the ON gain is concentrated in `swing` (+0.0981), which the validation-tuned gate leaves on the OFF path.

### Native-NaN ablation (HistGradientBoosting branch) — offline demo

| Branch | Validation Brier | Test Brier | Validation ROC-AUC | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| HGB native NaN | 0.2790 | 0.2929 | 0.5357 | 0.4627 |
| HGB median imputed | 0.2778 | 0.2939 | 0.5574 | 0.4451 |

Test Brier delta (imputed − native) = **+0.0010** (native NaN slightly better on
test); the difference is tiny because 12 of the 26 columns are always NaN, and
median imputation is slightly better on validation. Missingness handling is not a
silver bullet on this table.

### Charts

![Door 08 — Thinking OFF vs ON Pareto frontier](results/pareto_thinking_tradeoff.png)

Interactive: [`results/pareto_thinking_tradeoff.html`](results/pareto_thinking_tradeoff.html)
(offline-demo Brier Skill vs mean latency on a log axis, with gold 200 ms live budget).

![Door 08 — Brier improvement by horizon](results/regime_thinking_delta.png)

Interactive: [`results/regime_thinking_delta.html`](results/regime_thinking_delta.html)
(offline-demo Δ Brier = Brier(OFF) − Brier(model), split by `0dte`, `short_swing`, `swing`).

Both charts are KC Terminal Cards rendered with `render_kc_chart(...)` from
[`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following
[`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) (2× Retina
1400×820 PNG + interactive HTML, tooltip `rgba(6,12,17,0.95)`).

## Decision rule

```python
from src.adaptive_thinking_gate import GatePolicy, should_use_thinking

policy = GatePolicy(uncertainty_margin=0.04, missingness_threshold=0.20)
use_on = should_use_thinking(horizon, p_off, effective_missingness, policy)
# ON iff (horizon == "0dte" and |p_off - 0.5| < 0.04) or effective_missingness > 0.20
```

Deployment rule in words:

1. Always run the fast Thinking OFF path first to get `p_off`.
2. Escalate to Thinking ON when the tick is `0dte` and uncertain (`|p_off - 0.5| < 0.04`) or when effective feature missingness exceeds 20%.
3. Keep all other ticks — including routine `swing` and `short_swing` ticks — on Thinking OFF.
4. On this validation split, the gate did **not** produce a positive validation Brier gain over always-OFF (OFF 0.2355 vs Hybrid 0.2419), so the pre-registered gate target is **not met**; deploy only after re-validating the margin on fresher data.

## Failure modes & limitations

- **Offline-demo surrogates, not live TabPFN-4.** Thinking OFF/ON are scikit-learn surrogates on the real official splits; live TabPFN-4 must be run with `--live` and `TABPFN_API_KEY` in the environment. No live API numbers are claimed here.
- **Severe label drift train → test.** Positive rate drops from 0.546 (train) to 0.284 (test); at horizon level the test positive rate is 0.458 (`0dte`), 0.283 (`short_swing`), 0.093 (`swing`) versus train rates above 0.46. Every model has negative Brier Skill Score on test against the train climatology (OFF −0.161, ON −0.050, Hybrid −0.162).
- **Thinking adds no value on `swing` in validation.** Validation Brier for `swing`: OFF 0.2098 vs ON 0.2612 (Δ −0.0514, ON worse). The test split reverses this (ON 0.2872 vs OFF 0.3853, Δ +0.0981) under the label drift above; we treat that reversal as non-generalising drift, not evidence for thinking on calm trend data. `short_swing` validation also slightly favours ON (0.2356 vs 0.2405) while test slightly favours OFF (0.2999 vs 0.2931).
- **Gate target not met.** The validation-tuned gate routes 20.8% of validation and 16.5% of test ticks to ON (≈13% extra mean latency vs always-ON, inside the ~25% latency target) but captures none of the pooled ON test gain (capture ratio −0.5%; 0.9 target not met). Routed `0dte` rows actually hurt test Brier by 0.0027, while 3 high-missingness rows in `short_swing`/`swing` helped slightly. A gate tuned or structured differently (for example horizon-aware routing that can escalate `swing` when validation supports it) is future work.
- **Effective missingness is nearly inert in this cohort.** Raw 26-column missingness is ~50% for every row because of the 12 contract-level all-NaN columns; after excluding them, effective missingness averages ~6–7% and the `>0.20` threshold fires on 0 validation and 3 test rows. The missingness trigger is implemented and unit-tested synthetically, but cannot carry the gate on this dataset.
- **Latency is tiny relative to the 200 ms budget.** All variants are far below 200 ms p99 in the offline demo (OFF 0.97 ms, ON 39.33 ms, Hybrid 32.71 ms), so the budget line is non-binding here; relative compute cost (39× for ON, 5.8× for Hybrid) is the meaningful trade-off. Hybrid p99 approaches ON p99 because tail ticks include the routed ON calls. Latency is hardware-dependent and is the only non-deterministic field in `results/metrics.json`.
- **Native NaN handling is not clearly better.** HGB native NaN improves test Brier by only 0.0010 vs median imputation and loses 0.0012 on validation; most missing columns are structurally absent, so missingness-aware modelling has limited leverage on this table.

## Setup

Run from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -r requirements.txt                       # numpy, pandas, pyarrow, playwright
pip install "scikit-learn>=1.3"                       # offline-demo surrogates + baselines
pip install playwright && playwright install chromium # optional: only for PNG chart export (Google Chrome is auto-detected)
# Live mode only: install tabpfn or tabpfn-client and set TABPFN_API_KEY in your shell env (never commit it)
```

Rebuild shared assets (already committed; only needed after changes):

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into [`src/`](src/__init__.py).

## Reproduce

```bash
# deterministic offline demo (default; ~8 s) -> results/metrics.json
python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --offline-demo

# deterministic KC ECharts from results/metrics.json -> results/*.png + *.html
python3 door-08-tabpfn4-thinking/src/plot_pareto.py

# tests (13 tests, offline + mocked live path + CLI + chart checks)
python3 -m pytest door-08-tabpfn4-thinking/tests -q

# live TabPFN-4 path (requires tabpfn/tabpfn-client + TABPFN_API_KEY; fails loudly otherwise)
python3 door-08-tabpfn4-thinking/src/benchmark_thinking.py --live

# security gate
python3 shared/security_scan.py
```

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

Charts are generated exclusively via `render_kc_chart(...)` and committed as
`results/pareto_thinking_tradeoff.png` + `.html` and
`results/regime_thinking_delta.png` + `.html` (default 700×410 CSS → 1400×820 px).

## Submission layout

```text
door-08-tabpfn4-thinking/
├── README.md                     # brief, results, decision rule, setup, limitations
├── pyproject.toml                # door package metadata (scikit-learn dependency)
├── src/
│   ├── __init__.py
│   ├── data.py                   # dataset/split/missingness/metric helpers
│   ├── adaptive_thinking_gate.py # should_use_thinking + validation-only tuning
│   ├── tabpfn_adapter.py         # live TabPFN-4 runner (env credential, loud failure)
│   ├── benchmark_thinking.py     # dual-mode benchmark (--offline-demo | --live)
│   └── plot_pareto.py            # KC Terminal ECharts from metrics.json
├── tests/
│   └── test_thinking.py          # 13 tests
├── data/.gitkeep                 # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json
│   ├── pareto_thinking_tradeoff.png / .html
│   └── regime_thinking_delta.png / .html
└── VIDEO_SCRIPT.md               # 105-second demo script
```

Checklist before opening a pull request:

- [x] Reproducible code in `src/` with fixed seeds and documented runtime
- [x] Metrics only from the official `split` (pooled + per horizon)
- [x] Baselines and calibration metrics reported (Brier, BSS, log loss, ROC-AUC, PR-AUC)
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [x] `VIDEO_SCRIPT.md` finalized and consistent with `results/metrics.json`
- [x] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [x] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 105-second demo script with the exact
numbers from `results/metrics.json`.
