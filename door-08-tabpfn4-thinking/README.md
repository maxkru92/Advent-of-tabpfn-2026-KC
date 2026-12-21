# Door 08 — TabPFN-4 Thinking

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 08 of 8 · Status: **Ready · Verified (Live TabPFN-4)** · Deadline: **2026-12-29**

| | |
| --- | --- |
| **Status** | Ready · Verified — genuine hosted TabPFN-4 API benchmark (`live_tabpfn_used: true`) + 23 unit tests |
| **Opens** | Open now |
| **Deadline** | 2026-12-29 (29 December 2026) |
| **Dataset** | [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) |
| **Task** | Binary classification across nine in-context market windows |
| **Primary metrics** | ROC-AUC, PR-AUC, Brier score, Brier Skill Score, log loss (pooled + per horizon). **ECE is not reported** for this door (no ECE field in `results/metrics.json`) |

> **Live mode note:** All headline numbers in this README and in `results/metrics.json` are
> genuine **Live TabPFN-4 API** results (`tabpfn-client 0.11.6`, `model_path="v4_default"`,
> `meta.execution_mode = "live"`, `meta.live_tabpfn_used = true`) produced with the
> `--live` runner on the repository-defined chronological 70/15/15 splits (per context; no organiser-provided split). They are **not** surrogate
> numbers. Measured wall-clock timings and API quota usage are stored separately in
> `results/timing.json`; `results/metrics.json` contains no wall-clock fields, and the
> Pareto chart takes its x-values from `results/timing.json`, so both charts are
> deterministic given `results/metrics.json` + `results/timing.json`. The deterministic
> `--offline-demo` path (scikit-learn surrogates, explicitly labelled offline demo)
> remains available for credential-free checks and writes
> `results/metrics_offline_demo.json` when live `results/metrics.json` exists.

## Objective

This door is about **thinking budget and context engineering** with TabPFN-4: when is
extra test-time reasoning worth its additional compute, and when should a fast path handle
the routine ticks? The benchmark bundles nine MDQO point-in-time context windows
(ES / SPX / SPY × 0DTE / swing-short / swing) in one self-contained table and compares:

- **Thinking OFF** — hosted TabPFN-4 `v4_default` fast path (native NaN, 26 features);
- **Thinking ON** — pooled multi-context TabPFN-4 with
  `thinking_metric="log_loss"`, `group_col="context"`, `group_time_col="row_order"`,
  evaluated at efforts `micro` and `mini` (strictly without `fit_with_cache`,
  `sample_weight` or `time_col`);
- **Adaptive KC Hybrid Gate** — `should_use_thinking(...)` derived from **validation only**:
  a horizon is routed to Thinking ON iff its validation Brier(ON) is strictly lower than
  validation Brier(OFF).

## Dataset

> **Brief gap, stated plainly:** the brief asks for two or three datasets. This entry
> uses **one** internal dataset sliced into nine correlated contexts (ES/SPX/SPY × three
> horizons; the three symbols share the same `row_order` time steps per horizon — 216
> test clusters of three correlated rows), not two or three independent datasets.
> Provenance is an internal local-cache export (`MANIFEST.json`: `mode="local_cache"`,
> internal intraday futures & options cache), not a public dataset.

| Property | Value |
| --- | --- |
| Rows | 4,344 across 9 contexts (500 / 458 / 490 per symbol) |
| Features | 26 numeric (PIT feature contract) |
| Size | 0.106 MB (Parquet, zstd) |
| Positive rate | 0.510 (train 0.546 · validation 0.569 · test 0.284) |
| Splits | train 3,042 · validation 654 · test 648 (repository-defined chronological 70/15/15 within each context) |
| Provenance | Internal local-cache export (`local_cache`), not public; one dataset, nine correlated slices |
| Horizons | `0dte` (noisy intraday) · `short_swing` (medium vol; raw `swing_short`) · `swing` (calm trend) |
| Meta columns | `context`, `symbol`, `horizon`, `row_order` |

**Missingness contract:** 12 option-surface features are 100% NaN across the dataset, and
`us10y` is ~98% NaN (all-NaN in train; observed only in test, 82 rows). Native NaN values
are preserved end-to-end. Effective missingness uses the 14 columns observed at least once
across the dataset; the **Active-13** ablation drops `us10y` and uses the 13 features
observed on the train split (no validation/test information).

**Target:** binary context label `y` from the MDQO `pfn_context` export.

## Method (live execution)

- **Authentication:** `tabpfn_adapter.py` loads the repository-root `.env` with
  python-dotenv (`TABPFN_TOKEN` or `TABPFN_API_KEY`), calls
  `tabpfn_client.set_access_token(...)` and fails closed when no credential is present.
  The credential is never printed, logged or written to any artifact. `.env` is gitignored
  and skipped by `shared/security_scan.py --all`.
- **Thinking OFF:** `TabPFNClassifier(model_path="v4_default", random_state=42)` fitted on
  the 3,042 train rows (26 features, native NaN).
- **Thinking ON:** pooled 9-context fit on the same 3,042 train rows as DataFrames with
  the 26 features plus `context` and `row_order`;
  `thinking_mode=True`, `thinking_metric="log_loss"`, `group_col="context"`,
  `group_time_col="row_order"`, `thinking_effort ∈ {"micro", "mini"}`. The adapter never
  passes `fit_mode="fit_with_cache"`, `sample_weight` or `time_col` in thinking mode.
  Effort is selected on **validation only** (lowest pooled validation Brier; tie-break
  lower validation log loss, then micro before mini).
- **Quota discipline:** `medium` was not run because `estimate_cost` quoted 2,966,400
  quota units for `thinking_fit` (3,042×26), above the 1,600,000 door cap; micro and mini
  were both executed live.
- **Live ablation (TabPFN-4 `v4_default`, thinking OFF):** native NaN (26 features) vs
  Active-13 vs median-imputed `SimpleImputer(strategy="median", keep_empty_features=True)`
  (26 features, imputer fitted on train only).
- **Validation-derived gate:** per horizon, enable Thinking ON iff validation
  Brier(ON) < validation Brier(OFF) (strict). No probability threshold tuning; the test
  split is never used to choose horizons, efforts or thresholds.
- **Overlap-aware uncertainty:** cluster bootstrap (1,000 replicates, seed 42) over
  `(horizon_key, row_order)` blocks — 216 test clusters, each holding the three correlated
  ES/SPX/SPY rows sharing a horizon time step. Pooled CIs cover Brier, BSS, log loss,
  ROC-AUC and PR-AUC; per-horizon CIs cover Brier, BSS and log loss.
- **Wall-clock separation:** measured fit/predict seconds and API usage are written only
  to `results/timing.json`. `results/metrics.json` is wall-clock-free and deterministic.

## Results (live TabPFN-4 API)

Exact values: [`results/metrics.json`](results/metrics.json) (predictive metrics) and
[`results/timing.json`](results/timing.json) (wall-clock timings, API usage).
BSS = `1 - Brier_model / Brier_climatology` with climatology = train positive rate
(0.545694).

### Pooled test split (648 rows, positive rate 0.284)

| Variant | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Thinking OFF** | **0.4220** | **0.2305** | **0.3228** | **−0.1875** | **0.9052** |
| Thinking ON (micro, validation-selected) | 0.3712 | 0.2165 | 0.3796 | −0.3963 | 1.0149 |
| Adaptive KC Hybrid (gate empty → OFF path) | 0.4220 | 0.2305 | 0.3228 | −0.1875 | 0.9052 |

### Pooled validation split (654 rows, positive rate 0.569)

| Variant | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking OFF | **0.6061** | **0.6433** | **0.2861** | **−0.1639** | **0.7916** |
| Thinking ON (micro) | 0.5536 | 0.5867 | 0.2983 | −0.2138 | 0.9075 |
| Adaptive KC Hybrid | 0.6061 | 0.6433 | 0.2861 | −0.1639 | 0.7916 |

### Thinking effort sweep (effort chosen on validation only)

| Effort | Val Brier | Val Log-Loss | Val ROC-AUC | Test Brier | Test BSS | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `micro` | **0.2983** | 0.9075 | 0.5536 | 0.3796 | −0.3963 | **yes** |
| `mini` | 0.2985 | **0.9074** | 0.5536 | 0.3782 | −0.3914 | no |

The validation gap between micro and mini is only 0.000168 Brier (log loss differs by
0.000040 in the other direction), so effort selection is effectively a near-tie.

### Per-horizon test split (live)

| Horizon | Rows | Brier OFF | Brier ON | Δ Brier ON − OFF (negative = ON better) | Brier Hybrid | ROC-AUC OFF / ON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0dte` | 225 | 0.2741 | 0.2677 | **−0.0064** | 0.2741 | 0.4016 / 0.4630 |
| `short_swing` | 219 | 0.4054 | 0.3133 | **−0.0921** | 0.4054 | 0.3418 / 0.6284 |
| `swing` | 204 | 0.2878 | 0.5741 | **+0.2863** | 0.2878 | 0.2358 / 0.3576 |

Negative Δ Brier = Thinking ON helps (lower Brier). On test, Thinking ON wins in `0dte` and
`short_swing` but degrades `swing` sharply; pooled test Brier is worse than OFF.

### Validation-derived Adaptive Thinking Gate

| Horizon | Val rows | Val Brier OFF | Val Brier ON | Δ Brier ON − OFF (positive = worse) | Gate decision |
| --- | ---: | ---: | ---: | ---: | :---: |
| `0dte` | 225 | 0.2714 | 0.2871 | +0.0158 | OFF |
| `short_swing` | 222 | 0.2499 | 0.2664 | +0.0165 | OFF |
| `swing` | 207 | 0.3409 | 0.3448 | +0.0039 | OFF |

- **Policy:** `enabled_horizons = []` — Thinking ON does not beat Thinking OFF on
  validation for any horizon, so the validation-derived gate disables Thinking ON
  everywhere.
- **Routing:** 0/654 validation rows (0.0%) and 0/648 test rows (0.0%) are routed to ON;
  the hybrid equals Thinking OFF on every metric. The gate is therefore degenerate on
  this snapshot: formally validation-derived, but with zero routing effect — **no
  routing benefit is demonstrated**. Prevalence drift behind it: train 0.5457 ·
  validation 0.5688 · test 0.2840.
- **Honest negative result:** the pre-registered 0.90 gain-capture target is **not met**
  (capture ratio `null`; pooled ON Brier is worse than OFF on validation and test). The
  test-side gains in `0dte`/`short_swing` and loss in `swing` are reported as drift and
  were not used to tune the gate.

### Cluster-bootstrap confidence intervals (test, 1,000 replicates over 216 blocks)

| Variant | Brier | 95% CI | BSS | 95% CI |
| --- | ---: | --- | ---: | --- |
| Thinking OFF | 0.3228 | [0.2953, 0.3496] | −0.1875 | [−0.2902, −0.0819] |
| Thinking ON (micro) | 0.3796 | [0.3521, 0.4083] | −0.3963 | [−0.4863, −0.3100] |
| Adaptive KC Hybrid | 0.3228 | [0.2953, 0.3496] | −0.1875 | [−0.2902, −0.0819] |

Δ Brier (OFF − ON) on test = **−0.0568**, 95% CI **[−0.0936, −0.0228]** (negative = ON
worse; the interval excludes zero). Pooled ROC-AUC 95% CIs: OFF [0.3643, 0.4841], ON
[0.3032, 0.4337]; PR-AUC CIs: OFF [0.1873, 0.2826], ON [0.1708, 0.2713].

### Native-NaN vs Active-13 vs Imputed ablation (live TabPFN-4, thinking OFF)

| Arm | Features | Val Brier | Val ROC-AUC | Test Brier | Test BSS | Test ROC-AUC | Test PR-AUC | Test Log-Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native NaN (26) | 26 | 0.2861 | **0.6061** | 0.3228 | −0.1875 | 0.4220 | 0.2305 | 0.9052 |
| Active-13 | 13 | 0.2861 | **0.6061** | 0.3228 | −0.1875 | 0.4220 | 0.2305 | 0.9052 |
| Median-imputed, `keep_empty_features=True` (26) | 26 | **0.2853** | 0.5919 | **0.3187** | **−0.1725** | **0.4232** | **0.2310** | **0.8962** |

Test Brier delta vs native NaN: Active-13 **+0.0000**, imputed **−0.0041** (negative =
lower Brier than native). Active-13 predictions are identical to native-26 because all 13
dropped columns are constant NaN/zero in train; imputation slightly improves Brier on both
validation and test while lowering validation ROC-AUC.

### Wall-clock timings and API usage (`results/timing.json` only)

| Variant | Fit (s) | Predict val (s) | Predict test (s) | Total (s) | Amortised wall ms per test row | Test Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking OFF | 1.58 | 0.48 | 0.44 | 2.50 | 3.85 | 0.3228 |
| Thinking ON (`micro`, selected) | 68.46 | 4.24 | 4.76 | 77.45 | 119.52 | 0.3796 |
| Thinking ON (`mini`) | 68.42 | 4.29 | 4.59 | 77.30 | 119.28 | 0.3782 |
| Hybrid (test routed share 0%) | — | — | — | — | 3.85 | 0.3228 |

- Thinking ON costs **43.3×** the OFF fit time and **31.0×** the total wall-clock compute
  measured here; its gain is negative on validation and pooled test.
- The Pareto x-axis is an **amortised compute proxy**, not single-tick latency:
  `(fit + validation predict + test predict) / 648 × 1000` ms from `timing.json`
  (hybrid adds the routed ON test-predict share, which is zero here). OFF/hybrid
  3.85 ms and ON 119.52 ms sit below the gold 200 ms line **only on this amortised
  proxy**; the 200 ms budget is not a measured per-tick latency, and the ON fit alone
  took 68.46 s of API time. No single-row latency was measured.
- API usage recorded in `timing.json`: the run finished at 633,476 of 5,000,000 monthly
  credits (`api_usage.after`; the pre-run snapshot was not captured because the client
  authenticates lazily, so `api_usage.before` is `null`). **Per-arm API cost was not
  recorded** — there is no OFF/ON/effort credit split, so the brief's cost-per-arm
  reporting is met only for runtime, not for credits. ECE is likewise not reported.

### Offline-demo path (separate, clearly labelled)

`--offline-demo` still runs deterministic scikit-learn surrogates in ~7 s without
credentials and writes [`results/metrics_offline_demo.json`](results/metrics_offline_demo.json)
when live `results/metrics.json` exists (live metrics and charts are left untouched).
Offline test Brier: OFF 0.3157, ON 0.2854, Hybrid 0.3180 — **offline-demo surrogates,
not live TabPFN-4 API results**. Note the **direction inverts offline**: the surrogate
gate enables `short_swing` and routes 33.8% of test rows to ON because offline ON beats
OFF, the opposite of the live result (0% routed). Offline numbers must not be read as
evidence about live Thinking.

### Charts

![Door 08 — Thinking OFF vs ON Pareto frontier (live TabPFN-4 API)](results/pareto_thinking_tradeoff.png)

Interactive: [`results/pareto_thinking_tradeoff.html`](results/pareto_thinking_tradeoff.html)
— live Brier Skill Score vs amortised wall-clock ms per test row (log scale; x-values
from `results/timing.json`; amortised proxy, not single-tick latency), with the gold
200 ms budget line on that proxy. Because the validation-derived
gate enables no horizon, the Hybrid marker overlays Thinking OFF at 3.85 ms / BSS −0.187.

![Door 08 — Brier improvement by horizon (live TabPFN-4 API)](results/regime_thinking_delta.png)

Interactive: [`results/regime_thinking_delta.html`](results/regime_thinking_delta.html)
— live Δ Brier = Brier(OFF) − Brier(model), split by `0dte`, `short_swing`, `swing`.
Hybrid bars are zero because the gate routes 0% of ticks to ON.

Both charts are KC Terminal Cards rendered with `render_kc_chart(...)` from
[`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following
[`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) (2× Retina 1400×820 PNG +
interactive HTML, bottom legend, colors `#00e5ff` OFF/TabPFN-4, `#00ffbb` Thinking/gains,
`#3b82f6` hybrid, `#d4af37` thresholds, tooltip `rgba(6,12,17,0.95)`).

## Decision rule

```python
from src.adaptive_thinking_gate import GatePolicy, should_use_thinking

# Derived on validation only from the live TabPFN-4 run: no horizon beat OFF.
policy = GatePolicy(enabled_horizons=())
use_on = should_use_thinking(horizon, p_off, effective_missingness, policy)
# -> False for every horizon on this dataset snapshot
```

Deployment rule in words:

1. Run the fast Thinking OFF path first (`v4_default`, native NaN, 26 features).
2. Derive `enabled_horizons` on the **validation** split: route a horizon to Thinking ON
   only if validation Brier(ON) < validation Brier(OFF).
3. On this live validation snapshot Thinking ON is worse on every horizon
   (`0dte` +0.0158, `short_swing` +0.0165, `swing` +0.0039 Brier), so the gate keeps all
   ticks on Thinking OFF; the hybrid equals Thinking OFF.
4. Do not flip the gate on the test split; re-derive it on fresh validation data when the
   model or regime changes. The large validation→test reversals (for example `swing`
   Brier OFF 0.2878 vs ON 0.5741) are evidence of instability, not a tuning signal.

## Failure modes & limitations

- **Honest negative live result.** With `v4_default`, pooled multi-context Thinking ON
  (`micro` and `mini`, `group_col="context"`, `group_time_col="row_order"`,
  `thinking_metric="log_loss"`) underperforms Thinking OFF on validation Brier for all
  three horizons and on pooled test (0.3796 vs 0.3228). The validation-derived gate
  therefore disables Thinking ON completely and the 0.90 gain-capture target is not met.
- **Severe label drift train → test.** Positive rate drops from 0.546 (train) to 0.284
  (test); every test BSS is negative (OFF −0.187, ON −0.396, Hybrid −0.187).
- **Validation ↔ test reversals.** On validation ON is worse on every horizon; on test ON
  improves `0dte` and `short_swing` (Brier gains +0.0064 and +0.0921) but degrades `swing`
  (gain −0.2863) and loses pooled. With 204–225 test rows per horizon these slices are noisy;
  the test split was not used for tuning.
- **Effort selection is fragile.** `micro` beat `mini` on validation Brier by 0.000168,
  while `mini` had marginally lower validation log loss and slightly better test Brier
  (0.3782 vs 0.3796). `medium` was skipped because its `estimate_cost` quote (2,966,400
  quota units) exceeded the 1,600,000 door cap; no claim is made about larger thinking
  efforts.
- **Thinking cost is fit-time heavy.** A live Thinking ON fit takes 68.46 s vs 1.58 s for
  OFF (43.3×); total measured compute is 31.0×. Latency and API usage are hardware/network
  and quota dependent and live only in `results/timing.json`; the Pareto x-axis is an
  explicitly documented wall-clock proxy, not an offline single-row latency benchmark.
- **Bootstrap uncertainty is wide.** With 648 test rows in 216 blocks (3 correlated
  symbols per block), 95% Brier CIs span roughly 0.05–0.06; the Δ Brier (OFF−ON) CI
  [−0.0936, −0.0228] supports OFF being better on pooled test, but per-horizon decisions
  would need more data.
- **Native NaN is not clearly superior.** Active-13 predictions are identical to native-26
  (the dropped columns carry no train signal; `us10y` is all-NaN in train and observed in
  only 82 test rows). Median imputation with `keep_empty_features=True` slightly lowers
  Brier on validation (−0.0008) and test (−0.0041) but lowers validation ROC-AUC
  (0.5919 vs 0.6061). Missingness-aware modelling has limited leverage on this table.
- **Live service snapshot.** Results depend on the hosted TabPFN-4 service version and
  model path (`v4_default`) at run time; repeated live runs may differ slightly and consume
  API quota. Tests mock the live client and make no real API calls.
- **Offline demo is a separate surrogate benchmark.** Its numbers (`metrics_offline_demo.json`)
  are not live TabPFN-4 results and are never mixed with the live tables above; its gate
  direction inverts the live result (33.8% routed offline vs 0% live).
- **One dataset, not two or three.** Nine correlated slices of one internal local-cache
  dataset (symbols share time steps per horizon); the brief's 2–3-dataset requirement
  is not met and no cross-dataset generality is claimed.
- **Thinking ON evidence limit.** `live_tabpfn_used: true` is self-reported in
  `metrics.json`; no API call logs or server confirmation of the thinking/effort
  parameters are committed. The adapter passes the flags only if the client signature
  accepts them (`tabpfn-client 0.11.6` does; micro/mini validation Brier 0.298348 vs
  0.298516 shows the effort parameter changed results, but that is indirect evidence).
- **Gate degeneracy, ECE and cost gaps.** The validation gate routes 0/648 rows, so no
  routing benefit is demonstrated; ECE is not reported; per-arm API credits were not
  recorded (only the post-run total, 633,476 used, `before: null`).

## Setup

Run from the repository root (Python >= 3.10; `tabpfn-client >= 0.11.2` requires 3.10+):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# or door-specific extras: python-dotenv, tabpfn-client>=0.11.2, playwright for charts
cp .env.example .env   # fill TABPFN_TOKEN (or TABPFN_API_KEY) locally; never commit .env
```

`.env` is gitignored (checked with `git status --ignored`) and skipped by
`shared/security_scan.py --all`. `python-dotenv` loads it at run time; credentials are never
printed, logged or written to JSON/Markdown. `TABPFN_DISABLE_DOTENV=1` disables `.env`
loading (used by the fail-closed unit test).

Rebuild shared assets (already committed; only needed after changes):

```bash
.venv/bin/python shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
.venv/bin/python shared/security_scan.py --all      # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into
[`src/`](src/__init__.py).

## Reproduce

```bash
# 1) Live TabPFN-4 benchmark (needs .env credentials; writes results/metrics.json + timing.json)
.venv/bin/python door-08-tabpfn4-thinking/src/benchmark_thinking.py --live

# 2) Deterministic KC ECharts from results/metrics.json + results/timing.json
.venv/bin/python door-08-tabpfn4-thinking/src/plot_pareto.py

# 3) Offline-demo check (surrogates, ~7 s, no credentials; writes metrics_offline_demo.json
#    when live results/metrics.json exists and leaves live metrics/charts untouched)
.venv/bin/python door-08-tabpfn4-thinking/src/benchmark_thinking.py --offline-demo

# 4) Re-record the demo video from committed live metrics, timing and charts (shared
#    Kokoro voice af_heart, speed 1.1, pronunciation normalization; Playwright +
#    ffmpeg; optional `hex transcribe` check when hex is on PATH; no API calls):
.venv/bin/python door-08-tabpfn4-thinking/src/record_demo_video.py
# optional: keep deck.html, scene PNGs/WAVs, voice_track.wav, timeline.json and transcript.txt outside the repo:
.venv/bin/python door-08-tabpfn4-thinking/src/record_demo_video.py --work-dir /tmp/door08-video-work

# 5) Tests (23 tests: live metrics contract, gate, bootstrap, ablation, charts,
#    offline determinism, mocked live client + fail-closed CLI, video generator; no real API calls)
.venv/bin/python -m pytest door-08-tabpfn4-thinking/tests -q

# 6) Security gate
.venv/bin/python shared/security_scan.py --all
```

Resume an interrupted live run (only stages missing from the local live cache
(`live_cache.json`) are re-run; the cache is deleted after a successful run):

```bash
.venv/bin/python door-08-tabpfn4-thinking/src/benchmark_thinking.py --live --reuse-cache
```

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design —
no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) —
  `render_kc_chart(...)` wraps the option in a KC Terminal Card and exports a deterministic
  2× Retina PNG (1400×820 px) plus interactive HTML.
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md).
- **Data inputs:** `results/metrics.json` (predictive metrics, wall-clock-free) and
  `results/timing.json` (live wall-clock timings and Pareto x-values).
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) ·
  [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

Charts are committed as `results/pareto_thinking_tradeoff.png` + `.html` and
`results/regime_thinking_delta.png` + `.html`.

## Submission layout

```text
door-08-tabpfn4-thinking/
├── README.md                     # brief, live results, decision rule, setup, limitations
├── VIDEO_SCRIPT.md               # ~135-second live demo script (natural narration pace)
├── pyproject.toml                # tabpfn-client>=0.11.2, python-dotenv, scikit-learn
├── src/
│   ├── __init__.py
│   ├── benchmark_thinking.py     # CLI + orchestration (--live | --offline-demo); re-exports all helpers
│   ├── cache_io.py               # atomic JSON/cache I/O, live-stage cache, API usage snapshot
│   ├── metrics_stats.py          # evaluation tables, gate block, timing block, gain capture, limitations
│   ├── models.py                 # offline surrogate estimators, model metadata, NaN ablation
│   ├── data.py                   # splits, missingness, metrics, cluster bootstrap
│   ├── adaptive_thinking_gate.py # validation-derived horizon gate
│   ├── tabpfn_adapter.py         # hosted TabPFN-4 v4_default / Thinking adapter
│   ├── plot_pareto.py            # KC Terminal ECharts from metrics.json + timing.json
│   └── record_demo_video.py      # reproducible demo video recorder (shared Kokoro voice, Playwright + ffmpeg)
├── tests/
│   ├── test_thinking.py          # 17 tests, mocked live path, no real API calls
│   └── test_record_demo_video.py # 6 video generator tests (validation, deck HTML, CLI; no network/model calls)
├── data/.gitkeep                 # local scratch only
├── results/
│   ├── metrics.json              # live TabPFN-4 metrics (wall-clock-free)
│   ├── timing.json               # live wall-clock timings + API usage
│   ├── metrics_offline_demo.json # deterministic surrogate offline check
│   ├── pareto_thinking_tradeoff.png / .html
│   ├── regime_thinking_delta.png / .html
│   └── demo_video.mp4            # recorded demo video: 134.8 s, 1920×1080, H.264/AAC voice-over
└── VIDEO_SCRIPT.md
```

Checklist:

- [x] Genuine live TabPFN-4 API run (`meta.live_tabpfn_used: true`, `v4_default`)
- [x] Thinking mode uses `group_col="context"`, `group_time_col="row_order"`,
      `thinking_metric="log_loss"`; no `fit_with_cache`, `sample_weight` or `time_col`
- [x] Validation-only gate and effort selection; test never used for tuning
- [x] Live ablation Native-NaN 26 vs Active-13 vs Imputed `keep_empty_features=True`
- [x] Cluster-bootstrap CIs over `(horizon_key, row_order)` blocks (1,000 replicates)
- [x] Wall-clock timings strictly in `results/timing.json`; metrics.json deterministic
- [x] Charts via `render_kc_chart(...)` as `results/*.png` + `.html`, embedded above
- [x] `VIDEO_SCRIPT.md` consistent with live `results/metrics.json` and `timing.json`
- [x] Offline demo check keeps live metrics/charts untouched
- [x] Demo video recorded from `VIDEO_SCRIPT.md` (`results/demo_video.mp4`: 134.8 s, 1920×1080, H.264/AAC voice-over) and reproducible via `src/record_demo_video.py` (no credentials/API calls)
- [x] 23 tests pass; security scan `OK — 0 findings`; no credentials or absolute paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — ~2-minute-15-second demo script at natural
narration pace with the exact live numbers from `results/metrics.json` and
`results/timing.json`.

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 134.8 s
(under the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 6.7 MB. Scene starts: ≈0:00 title, 0:11 dataset, 0:29 method,
0:43 chart 1 (Pareto), 1:03 chart 2 (horizon delta), 1:26 gate, 1:40 timing +
ablation, 2:02 failure modes + closing card. The eight scenes follow the script
voice-over and use only the committed live metrics, timing and KC Terminal Card
charts. Generated by [`src/record_demo_video.py`](src/record_demo_video.py)
(shared local neural Kokoro voice `af_heart` from
[`../shared/tts_voice.py`](../shared/tts_voice.py), speed 1.1, pronunciation
normalization; shared timeline/encoding helpers from `../shared/demo_video.py`;
optional `hex transcribe` check when `hex` is on PATH, `--no-hex-check` skips
it; `--speed`, `--voice`, `--model-dir` and `--work-dir` override defaults or
keep the deck, frames, clips, timeline and transcript for inspection).

## Demo video on YouTube

**Watch:** [Door 08 — TabPFN-4 Thinking](https://youtu.be/mO7JtNkIuOE) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
