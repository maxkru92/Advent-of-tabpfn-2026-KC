# Door 03b — MDQO Gate-7 Derivatives Desk Monitor

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 03b of 8 · Status: **Ready · Verified (Live TabPFN-4)** · Deadline: **2026-12-24**

| | |
| --- | --- |
| **Status** | Ready · Verified — second Track B "In the Wild" submission for Door 03 (live TabPFN-4 run on repository-defined splits, offline-demo path preserved) |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-24 (24 December 2026) |
| **Dataset** | [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) (primary) · [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) (supporting fail-closed PIT/native-NaN contract check) |
| **Task** | Track B "In the Wild" — fail-closed MDQO Gate-7 veto engine with P1..P6 regime state-machine and live desk monitor simulation |
| **Primary metrics** | Brier, Brier Skill Score (BSS), ROC-AUC, PR-AUC, Log-Loss, ECE; Pass Rate, Trade Rate, Selective Win-Rate, Max Drawdown; Gate-7 PASS% |

## Objective

"MDQO Gate-7 Derivatives Desk Monitor" is the second **Track B — "In the Wild"**
submission for Door 03. It is a clean, open-source reference implementation of the
MDQO v3.0 Gate-7 Veto & Uncertainty Contract and the Schmitt-trigger hysteresis
regime state-machine (P1..P6) with dynamic `size_cap` control. The module is
standalone: it validates its inputs with a fail-closed data gate before every run,
computes live TabPFN-4 (`v4_default`) probabilities and normalized binary entropy
`U`, applies Gate 7, runs the priority regime state-machine, and simulates four
control modes on the repository-defined chronological test split (one fit on train, then a
sequential state-machine pass over the test bars; no rolling refits).

**Track B / Autofit interface:** this is the allowed own TabPFN-4 pipeline
(Autofit is recommended by the Door 03 brief, not required). The workflow is
CLI-triggered with `src/run_desk_monitor.py --live` and
`src/plot_mdqo_gate7.py`; no Claude Code session or manual IDE step is needed.
The auditable run report is `results/metrics.json` together with
`results/live_cache.npz` and `results/timing.json` (no separate session-report file). **Reuse disclosure:** this second entry reuses the same raw TabPFN-4 probabilities as Door 03 round R1 (identical split/model: ROC-AUC 0.6773, PR-AUC 0.4195, Brier 0.1679, BSS +0.0773) behind the Gate-7 veto; it is not an independent model run. No Prior Labs Autofit, Autofit steering or weakness PR/issue is involved.

**Execution mode honesty:** the committed numbers below are **live TabPFN-4
results** produced by the hosted `tabpfn-client` API (`tabpfn-client 0.11.6`,
`model_path="v4_default"`, `random_state=42`) on the repository-defined chronological 70/15/15 splits
(`meta.execution_mode = "live"`, `meta.live_tabpfn_used = true`). Authentication
is loaded from the gitignored repo-root `.env` (`TABPFN_TOKEN` or
`TABPFN_API_KEY`) via `python-dotenv` and passed with `set_access_token`; no
credential is logged or committed. The live run uses one hosted fit on the
training split and one combined validation/test predict call. The
`--offline-demo` path remains available as a seeded sklearn surrogate
(`meta.execution_mode = "offline_demo"`, `meta.engine_tabpfn = "tabpfn4_offline_surrogate"`)
for fast offline checks (< 15 s); it always writes its outputs to
`results/metrics_offline_demo.json`, `results/timing_offline_demo.json` and
`results/live_cache_offline_demo.npz`, so it never overwrites the live artifacts. Offline numbers differ from live (offline full-test ROC-AUC 0.6391, PR-AUC 0.3883, Brier 0.1801, BSS +0.0105 vs live 0.6773 / 0.4195 / 0.1679 / +0.0773). API time/credits for the live run were not recorded; `timing.json` holds only local mode timings (total 2.89 ms).
`--live` fails closed with exit code 2 when no real backend or credential is
available; the data gate fails closed with exit code 3 and writes no results.

**Architecture reference:** `MDQO_v3_Complete` was read read-only as an
architectural reference. No broker client (no tastytrade, no LSE client), no
`.env` key, no internal IP and no local path was copied into this module.

## Dataset

### Primary — Door 15 volatility-regime panel (`door15_rel_vol_regime.parquet`)

| Property | Value |
| --- | --- |
| Rows | 4,164 hourly ES observations |
| Features | 21 numeric PIT features (ES OHLCV + VIX / VIX9D / VIX3M term structure) |
| Target | `target = 1` if realized volatility of the next 4 hourly log returns > 1.25 × trailing 24-bar RV |
| Positive rate | 0.254 overall (train 0.254 · validation 0.269 · test 0.239) |
| Provenance | Internal local-cache export (`local_cache` in `shared/datasets/MANIFEST.json`) — **not a public dataset**; repository-defined chronological 70/15/15 split, not an organiser/official split |
| Time range | 2024-04-26 → 2026-09-18 (UTC) |
| Split (repository-defined) | train 2,915 · validation 625 · test 624 (chronological by timestamp) |
| Natural missingness | `vix_chg_24h` ≈ 21.9% NaN; small gaps in `ret_24h`, `rv_72h`, `volume_z_120`, `vix_chg_1h`, `vix_z_120` |

### Supporting — Door 08 PIT context benchmark (`door08_tabpfn4_thinking.parquet`)

Used as a **fail-closed contract check** (not as prediction features):

1. **Schema and split contract:** 4,344 rows, 26 numeric features, repository-defined
   chronological split 3,042 / 654 / 648, 9 contexts with contiguous `row_order`
   and chronological split blocks per context.
2. **Native-NaN contract:** twelve option-surface features are 100 % missing
   across Door 08 (`net_gex_norm`, `spot_flip_dist_pct`, `call_wall_dist_pct`,
   `put_wall_dist_pct`, `fragility`, `atm_spread_bps`, `atm_iv`, `iv_minus_rv`,
   `skew_25d`, `ssvi_residual`, `net_vanna`, `net_charm`); `us10y` is ≈ 98 %
   missing overall. Any drift fails the run before a model call.

Provenance, schemas and checksums for both datasets live in
[`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

## Benchmark arms & protocol

### Five deterministic layers (A–E)

- **Layer A — TabPFN-4 adapter (`TabPFN4Adapter`).** Hosted `tabpfn-client`
  `TabPFNClassifier(model_path="v4_default", random_state=42)` on native-NaN PIT
  features. One fit on train, one combined predict on validation + test.
  Predictions are cached under `results/cache/` with a content hash that covers
  mode, seed, model path, feature order and every input array. `--offline-demo`
  uses a seeded `HistGradientBoostingClassifier` surrogate with the same
  interface and is always labelled offline.
- **Layer B — Gate-7 fail-closed veto & uncertainty contract.** For each live
  probability `P_win`, compute normalized binary entropy
  `U = -[P_win·log2(P_win) + (1-P_win)·log2(1-P_win)] / log2(2) ∈ [0, 1]`.
  Gate 7 returns `PASS` (`size_cap = 1.0`) **iff** `P_win ≥ 0.58` **and**
  `U ≤ 0.25`; otherwise `VETO` with `size_cap = 0.0`. Invalid or non-finite
  probabilities fail closed as `NO_TRADE` (`size_cap = 0.0`). Because
  `U(0.58) = 0.980`, the entropy constraint implies `P_win ≥ 0.9583` on the
  positive side.
- **Layer C — Regime state-machine (P1..P6) with Schmitt-trigger hysteresis.**
  Deterministic priority **P1 > P2 > P3 > P4 > P5 > P6**:
  - **P1 REGIME_LOCKED (0%)** — hard lock on data failure, drawdown breach or
    singularity lock. The state machine supports this flag; the live simulation
    passes `hard_lock=False` because the data gate passed and the shared dataset
    has no drawdown-breach or singularity-lock feed (see limitations).
  - **P2 REGIME_MACRO_ALARM (50%)** — enters at `U > 0.35` or explicit macro
    alarm; Schmitt hysteresis holds while `U ≥ 0.30`.
  - **P3 REGIME_FLIP_TRANSITION (50%)** — `P_win` centerline crossing at 0.50
    with a 0.02 deadband; holds inside the deadband.
  - **P4 REGIME_ACCEL_NEG (0%)** — negative RV acceleration proxy
    (`rv_4h < rv_24h`).
  - **P5 REGIME_FLOW_PRESSURE (50%)** — flow-pressure proxy
    (`|volume_z_120| ≥ 2.5`).
  - **P6 REGIME_GAMMA_CORRIDOR (100%)** — default dealer-gamma corridor.
- **Layer D — Desk monitor simulation.** Compares four control modes on the
  repository-defined 624-row test split. One fit on train, one combined validation/test
  predict, then a sequential state-machine pass over the test bars (no rolling
  refits). Selected-row metrics use only traded bars
  (`effective_cap > 0`), where
  `effective_cap = min(regime_size_cap, gate7_size_cap)`; full-test ranking
  metrics use all 624 rows. Max drawdown uses the unitless 1%-scaled proxy
  return `0.01 × (P_win − 0.5) × (2·target − 1) × effective_cap`.
- **Layer E — Deterministic metrics & telemetry.** Strict JSON metrics
  (`allow_nan=False`), separate wall-clock timing JSON, and a flat non-pickled
  NPZ cache with probabilities, entropy, verdicts, regime states and size caps.
  No wall-clock timestamp is written into `metrics.json`.

### Four control modes

| # | Control mode | Gate / exposure rule |
| --- | --- | --- |
| 1 | **Unfiltered Raw Signals (No Gate 7)** | 100% exposure; no TabPFN veto, no regime cap |
| 2 | **Point-Estimate Filter Only (P ≥ 0.58, no U)** | `P_win ≥ 0.58` only; ignores entropy `U` and regime caps |
| 3 | **GBDT direct-classifier gate (HistGradientBoosting; legacy mode label "Meta-Labeling" in artifacts)** | direct median-imputed HistGradientBoosting classifier on the same binary target (benchmark gate; mode label retained); `P ≥ 0.58` |
| 4 | **MDQO Gate-7 TabPFN-4 Live (P ≥ 0.58 & U ≤ 0.25 + P1..P6)** | Gate-7 PASS and regime cap; effective cap `= min(regime, Gate-7)` |

The GBDT arm keeps the required mode label but is a direct classifier benchmark
gate, not a two-stage meta-label model.

**Data gate (fail-closed, before every run):** exact schema and dtypes, binary
target without NaN, repository-defined split labels and counts, monotonic unique UTC
timestamps within the declared as-of bound, chronological split blocks,
NaN-drift ≤ 0.015 absolute vs `shared/datasets/MANIFEST.json`, Door 08
`row_order` chronology and native-NaN contract. Any violation exits with code 3
and writes no results.

**PIT discipline:** all features use only information available at or before
each timestamp, `NaN` values are preserved for TabPFN-4, the model is fit on
`train` only, thresholds are fixed ex ante, and the test split is evaluated once
after predictions are fixed. Regime proxies use only current and trailing
Door 15 features.

## Setup

Run from the repository root:

```bash
# Python >= 3.10 is required by tabpfn-client>=0.11.2
uv venv --python 3.12 .venv && source .venv/bin/activate
pip install -r requirements.txt                       # includes tabpfn-client, python-dotenv, playwright
pip install -e ./door-03b-mdqo-gate7-monitor          # adds scikit-learn>=1.3 + door package
# Put TABPFN_TOKEN (or TABPFN_API_KEY) in the gitignored repo-root .env (see .env.example)
```

PNG chart export uses Playwright (`playwright install chromium` is optional when
Google Chrome is installed). Rebuild shared assets only after changes:

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py --all      # zero-leakage gate -> OK — 0 findings
```

## Reproduce

```bash
# 0) Live TabPFN-4 run (needs TABPFN_TOKEN in gitignored repo-root .env;
#    one hosted fit + one combined validation/test predict call)
python3 door-03b-mdqo-gate7-monitor/src/run_desk_monitor.py --live
#    -> results/metrics.json, results/timing.json, results/live_cache.npz (live_tabpfn_used: true)

# 1) Offline-demo verification (~2 s, < 15 s budget; always writes the _offline_demo suffix)
#    -> results/metrics_offline_demo.json + timing_offline_demo.json + live_cache_offline_demo.npz
python3 door-03b-mdqo-gate7-monitor/src/run_desk_monitor.py --offline-demo

# 2) KC Terminal Card charts from results/metrics.json (2× Retina PNG + interactive HTML)
python3 door-03b-mdqo-gate7-monitor/src/plot_mdqo_gate7.py
#    -> results/gate7_veto_and_uncertainty.png (1400x820) + .html
#    -> results/regime_state_size_cap.png (1400x820) + .html

# 3) Re-record the demo video from committed live metrics + charts (local neural
#    Kokoro voice af_heart, speed 1.1; ffmpeg/ffprobe, Playwright Chrome/Chromium;
#    optional `hex transcribe` check when hex is on PATH; no API calls)
python3 door-03b-mdqo-gate7-monitor/src/record_demo_video.py
#    -> results/demo_video.mp4 (167.0 s at natural narration pace; reruns may vary slightly with voice timing)

# 4) Tests + security gate
python3 -m pytest door-03b-mdqo-gate7-monitor/tests -q
python3 shared/security_scan.py --all
```

## Results — LIVE hosted TabPFN-4 run

Execution mode: `live` · `live_tabpfn_used: true` · `tabpfn-client 0.11.6` ·
`model_path="v4_default"` · seed 42 · repository-defined chronological 70/15/15 split
2,915 / 625 / 624 · one hosted fit + one combined validation/test predict call.
BSS and selected-row metrics use the training prevalence climatology
(0.253842); test prevalence is 0.238782 (149 / 624 positives). Unfiltered,
Point-Estimate and MDQO Gate-7 share the same raw TabPFN-4 probabilities and
therefore the same full-test ranking metrics; GBDT uses its own model.

### Full-test model metrics and gate activity (repository-defined chronological test split, n = 624)

| Control Mode | Full-test ROC-AUC | Full-test PR-AUC | Full-test Brier | Full-test BSS | Full-test Log-Loss | Full-test ECE | Pass Rate | Trade Rate | Avg Cap | Max DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unfiltered Raw Signals (No Gate 7)** | 0.6773 | 0.4195 | 0.1679 | +0.0773 | 0.5130 | 0.0389 | 100.0% | 100.0% | 100.0% | −2.63% |
| **Point-Estimate Filter Only (P ≥ 0.58, no U)** | 0.6773 | 0.4195 | 0.1679 | +0.0773 | 0.5130 | 0.0389 | 1.28% | 1.28% | 1.28% | −0.11% |
| **GBDT direct-classifier gate (HistGradientBoosting; legacy mode label "Meta-Labeling" in artifacts)** | 0.6405 | 0.3931 | 0.1798 | +0.0123 | 0.5725 | 0.0901 | 4.49% | 4.49% | 4.49% | −0.88% |
| **MDQO Gate-7 TabPFN-4 Live (P ≥ 0.58 & U ≤ 0.25 + P1..P6)** | 0.6773 | 0.4195 | 0.1679 | +0.0773 | 0.5130 | 0.0389 | 0.00% | 0.00% | 0.00% | 0.00% |

### Selected-row metrics (traded bars, effective cap > 0)

| Control Mode | Selected n | Positives | Sel. Win-Rate | Sel. Brier | Sel. BSS | Sel. Log-Loss | Sel. ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unfiltered Raw Signals (No Gate 7)** | 624 | 149 | 23.9% | 0.1679 | +0.0773 | 0.5130 | 0.0389 |
| **Point-Estimate Filter Only (P ≥ 0.58, no U)** | 8 | 7 | 87.5% | 0.1351 | +0.7271 | 0.4460 | 0.1949 |
| **GBDT direct-classifier gate (HistGradientBoosting; legacy mode label "Meta-Labeling" in artifacts)** | 28 | 18 | 64.3% | 0.2262 | +0.4061 | 0.6396 | 0.1411 |
| **MDQO Gate-7 TabPFN-4 Live (P ≥ 0.58 & U ≤ 0.25 + P1..P6)** | 0 | 0 | — | — | — | — | — |

### Regime state distribution (MDQO Gate-7, test split, n = 624)

| Regime State | Count | % | Size Cap |
| --- | ---: | ---: | ---: |
| P1_REGIME_LOCKED | 0 | 0.0% | 0% |
| P2_REGIME_MACRO_ALARM | 584 | 93.6% | 50% |
| P3_REGIME_FLIP_TRANSITION | 0 | 0.0% | 50% |
| P4_REGIME_ACCEL_NEG | 30 | 4.8% | 0% |
| P5_REGIME_FLOW_PRESSURE | 0 | 0.0% | 50% |
| P6_REGIME_GAMMA_CORRIDOR | 10 | 1.6% | 100% |

Key findings:

- **Live TabPFN-4 raw ranking:** full-test ROC-AUC **0.6773**, PR-AUC **0.4195**,
  Brier **0.1679**, BSS **+0.0773**, Log-Loss **0.5130**, ECE **0.0389**. The
  GBDT baseline is weaker on every full-test metric (BSS **+0.0123**).
- **Strict Gate-7 vetoes all 624 test bars — a mathematically forced null, not evidence about execution quality:** `U ≤ 0.25` requires `P ≥ 0.9583` while observed max `P = 0.8454`, so 0/624 could ever pass on this split. 8 bars satisfy `P_win ≥ 0.58`
  (maximum `P_win = 0.8454`), and 13 bars satisfy `U ≤ 0.25` only on the
  low-probability side (`P_win ≤ 0.0402`). No bar satisfies both conditions:
  `U ≤ 0.25` on the positive side requires `P_win ≥ 0.9583`, which the live model
  never reaches on this split. Gate-7 is behaving exactly as specified —
  fail-closed.
- **Point-Estimate shows what ignoring uncertainty would do.** It passes 8 bars
  (1.28%) with 7 / 8 positives (87.5% win-rate), selected Brier 0.1351 and
  selected ECE 0.1949. The sample is far too small to claim edge; Gate-7 refuses
  those trades because `U` is high.
- **Regime machine under live telemetry:** P2 macro alarm covers 584 bars
  (93.6%) at a 50% regime cap; P4 accel-neg covers 30 bars (4.8%) at 0%; P6
  corridor covers 10 bars (1.6%) at 100%. P1 hard lock is not triggered: the
  data gate passed and the simulation passes `hard_lock=False` because the shared
  dataset has no drawdown-breach or singularity-lock feed; P3 and P5 are not
  reached under the priority order and current proxies. Effective `size_cap`
  is 0% on every bar because Gate-7 veto overrides the regime cap.
- **Latest test signal (2026-09-18 16:00 UTC, ES):** `P_win = 0.4328`,
  `U = 0.9869`, Gate-7 = `VETO`, regime = `P2_REGIME_MACRO_ALARM`
  (regime cap 50%), effective `size_cap = 0.0` → **NO TRADE**. This is a research
  signal, not investment advice.
- **Outcome honesty:** no mode is presented as a profitable strategy. The
  benchmark measures whether the risk-control contract behaves correctly; with
  the strict `U ≤ 0.25` ceiling, the correct outcome on this test split is zero
  trades. The offline-demo surrogate also produces zero Gate-7 passes.

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — `render_kc_chart(...)` wraps the option in a KC Terminal Card (header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus interactive HTML (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/PASS, `#ff0055` baseline loss/VETO, `#d4af37` thresholds/effective cap), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

### Chart 1 — Gate-7 Veto & Uncertainty: PASS / VETO share and full-test BSS

![Door 03b — Gate-7 Veto & Uncertainty](results/gate7_veto_and_uncertainty.png)

Interactive version: [`results/gate7_veto_and_uncertainty.html`](results/gate7_veto_and_uncertainty.html)
(open in a browser for the KC tooltip). The chart reads `results/metrics.json`
and is rendered by [`src/plot_mdqo_gate7.py`](src/plot_mdqo_gate7.py) via
`render_kc_chart(...)`: stacked bars show PASS share (`#00ffbb`) and VETO share
(`#ff0055`) on the left axis; the cyan line shows full-test BSS (`#00e5ff`) on
the right axis across Unfiltered, Point-Estimate, GBDT Meta and MDQO Gate-7.
Title: `Door 03b · Gate-7 Veto & Uncertainty (Live)` (43 chars) · subtitle 72
chars. Outcome: **1400×820 px** 2× Retina PNG + standalone HTML.

### Chart 2 — Regime State & Size Cap: telemetry and P1..P6 zones

![Door 03b — Regime State & Size Cap](results/regime_state_size_cap.png)

Interactive version: [`results/regime_state_size_cap.html`](results/regime_state_size_cap.html)
(open in a browser for the KC tooltip). The chart reads `results/metrics.json`
and `results/live_cache.npz`, rendered by
[`src/plot_mdqo_gate7.py`](src/plot_mdqo_gate7.py) via `render_kc_chart(...)`.
Chart 2 fails closed if the telemetry cache is missing or unreadable:
cyan line = `P_win`, red dashed = entropy `U`, violet dashed step = regime
`size_cap`, gold solid step = effective `size_cap` (right axis); shaded zones =
P1/P4 red (0%), P2/P3/P5 amber (50%), P6 green (100%); gold dashed markLines =
Gate-7 P-floor 0.58 and U-ceiling 0.25. Title:
`Door 03b · Regime State & Size Cap (Live)` (41 chars) · subtitle 79 chars.
Outcome: **1400×820 px** 2× Retina PNG + standalone HTML.

**Chart outputs:** `results/*.png` (2× Retina PNG, embedded above) + `results/*.html` (interactive). **Data files:** `results/metrics.json` · `results/timing.json` · `results/live_cache.npz` (live) · `results/metrics_offline_demo.json` · `results/timing_offline_demo.json` · `results/live_cache_offline_demo.npz` (offline-demo check).

## Decision rule

1. **Data gate (fail-closed, before every run):** schema, dtypes, binary target,
   repository-defined split labels and counts, monotonic unique UTC timestamps, PIT as-of
   bound, chronological split blocks, NaN drift ≤ 0.015 vs `MANIFEST.json`, and
   Door 08 `row_order` / native-NaN contract. Any violation exits with code 3 and
   writes no results.
2. **Gate-7 veto (fail-closed, per prediction):** `PASS` only if
   `P_win ≥ 0.58` **and** normalized entropy `U ≤ 0.25`; otherwise `VETO` with
   `size_cap = 0.0`. Invalid or non-finite probability → `NO_TRADE` with
   `size_cap = 0.0`. No trade is executed on a veto.
3. **Regime state-machine (P1..P6 priority):** P1 hard lock (data failure,
   drawdown breach, singularity lock) → 0%; P2 macro alarm (`U > 0.35` or macro
   alarm, hysteretic hold at `U ≥ 0.30`) → 50%; P3 flip transition (centerline
   crossing with 0.02 deadband) → 50%; P4 negative RV acceleration proxy → 0%;
   P5 flow-pressure proxy → 50%; P6 default gamma corridor → 100%. In the live
   simulation `hard_lock=False` because the data gate passed and no
   drawdown/singularity feed exists.
4. **Effective exposure:** `effective_cap = min(regime_size_cap, gate7_size_cap)`;
   a Gate-7 veto overrides any regime cap to 0%. Only a Gate-7 PASS inside P2,
   P3, P5 or P6 can produce non-zero exposure.
5. **Metrics:** selected-row metrics are computed only on traded bars
   (`effective_cap > 0`), with BSS against the training prevalence climatology;
   full-test metrics are computed on all 624 test rows. Max drawdown uses the
   documented 1%-scaled unitless proxy return; no costs or slippage are modelled.
6. **Latest test signal:** 2026-09-18 16:00 UTC, `P_win = 0.4328`,
   `U = 0.9869`, `VETO`, `P2_REGIME_MACRO_ALARM`, effective `size_cap = 0.0` →
   **NO TRADE**. This is a research signal, not investment advice.

## Failure modes & limitations

- **Strict entropy ceiling produces zero trades.** `U ≤ 0.25` on the positive
  side requires `P_win ≥ 0.9583`; the live model's maximum test probability is
  0.8454. This is the intended fail-closed behavior, not a bug. If the desk wants
  non-zero exposure, the uncertainty threshold must be recalibrated and
  validated on a separate sample, never tuned on this test split.
- **Small selective sample.** Point-Estimate passes only 8 bars (7 positives,
  87.5% win-rate); selected ECE is 0.1949 and confidence intervals are wide.
  The GBDT baseline passes 28 bars (64.3% win-rate) with selected ECE 0.1411.
  The GBDT arm is a direct classifier benchmark gate, not a two-stage meta-label
  model. Neither is statistically decisive, and neither provides an independent epistemic-uncertainty signal: `U` is a deterministic transform of `P` (normalized binary entropy), adding no information beyond the probability itself.
- **Proxy regime features.** P4 uses `rv_4h < rv_24h` and P5 uses
  `|volume_z_120| ≥ 2.5`; real dealer-gamma, order-flow imbalance and
  singularity-residual feeds are not present in the shared dataset. P3 and P5
  never trigger on this test split under the priority order and proxies, and P1
  hard lock is only exercised by unit tests because the data gate passes and no
  live drawdown/singularity telemetry is present.
- **No execution or trading claim.** There is no broker client, order router or
  position ledger in this module. The desk monitor is a research benchmark on
  624 test rows; Max DD is a unitless 1%-scaled proxy, and transaction costs,
  slippage, funding and market impact are not modelled.
- **Live API dependency.** The committed metrics come from the hosted
  `tabpfn-client` API (`0.11.6`, `model_path="v4_default"`) on 2026-12-17 using
  one fit and one combined predict call. Live outputs can change if the hosted
  model or client is updated; the committed artifacts are the reproducible
  snapshot of this run. `--live` fails closed with exit code 2 without a
  credential/backend; pytest uses mocks and never calls the API.
- **Offline-demo surrogate.** `--offline-demo` uses seeded
  `HistGradientBoostingClassifier` on native-NaN features. Its numbers (full-test
  BSS +0.0105, ROC-AUC 0.6391, MDQO 0 passes) are labelled separately and never
  overwrite live artifacts.
- **Data-gate tolerance.** NaN drift tolerance is 0.015 absolute against the
  fixed `MANIFEST.json`; a legitimate dataset refresh with different missingness
  fails closed until the manifest is refreshed.
- **Research output.** All numbers are research results on the repository-defined shared-
  dataset split, not investment advice.

## Submission layout

```text
door-03b-mdqo-gate7-monitor/
├── README.md                        # objective, dataset, protocol, results, charts, decision rule, limitations
├── pyproject.toml                   # Apache-2.0 door package metadata (TabPFN-4 client + sklearn stack)
├── VIDEO_SCRIPT.md                  # ~2:46 demo script (natural narration pace) with exact live numbers
├── src/
│   ├── __init__.py
│   ├── mdqo_gate7_engine.py         # data gate, Layers A–E, Gate-7, P1..P6 state-machine, metrics, cache
│   ├── run_desk_monitor.py          # CLI: --live / --offline-demo chronological desk simulation
│   ├── plot_mdqo_gate7.py           # KC Terminal Cards via shared render_kc_chart(...)
│   └── record_demo_video.py         # reproducible demo video recorder (shared Kokoro voice + demo_video pipeline)
├── tests/
│   ├── conftest.py
│   ├── test_mdqo_gate7.py           # 45 tests (data gate, entropy, veto, hysteresis, priority, live fail-closed, charts)
│   └── test_record_demo_video.py    # 6 tests (metrics guard, script scenes, deck HTML, CLI, constants)
├── data/.gitkeep                    # local scratch only — raw data is never committed
└── results/
    ├── metrics.json                 # live TabPFN-4 results (live_tabpfn_used: true)
    ├── timing.json                  # wall-clock mode timings (live)
    ├── live_cache.npz               # flat telemetry: probabilities, entropy, verdicts, regimes, caps
    ├── metrics_offline_demo.json    # offline-demo check (live metrics preserved)
    ├── timing_offline_demo.json
    ├── live_cache_offline_demo.npz
    ├── gate7_veto_and_uncertainty.png   # 1400×820 2x Retina KC Terminal Card (live)
    ├── gate7_veto_and_uncertainty.html
    ├── regime_state_size_cap.png        # 1400×820 2x Retina KC Terminal Card (live)
    ├── regime_state_size_cap.html
    ├── demo_video.mp4               # recorded demo video: 167.0 s, 1920×1080, H.264/AAC voice-over
    └── cache/                       # content-addressed validation/test prediction cache
```

## Checklist

- [x] Fail-closed data gate (schema, split counts, NaN drift, PIT timestamps, Door 08 native-NaN contract) tested
- [x] Layer A: TabPFN-4 live adapter with `set_access_token`, one fit + combined val/test predict, content-addressed cache
- [x] Layer B: Gate-7 fail-closed veto (`P ≥ 0.58` AND `U ≤ 0.25`, normalized binary entropy) with `NO_TRADE` on invalid input
- [x] Layer C: P1..P6 regime state-machine with Schmitt-trigger hysteresis, deterministic priority and 0% / 50% / 100% caps
- [x] Layer D: Desk Monitor simulation — 4 control modes on repository-defined chronological test split (624 rows), selected vs full-test metrics
- [x] Layer E: deterministic strict-JSON metrics, separate timing JSON, flat non-pickled NPZ telemetry cache
- [x] Brier, BSS, ROC-AUC, PR-AUC, Log-Loss, ECE, Pass Rate, Trade Rate, Selective Win-Rate, Max DD reported
- [x] Live TabPFN-4 run completed (`tabpfn-client 0.11.6`, `model_path="v4_default"`, `live_tabpfn_used: true`)
- [x] Dual-mode `--offline-demo` (~2 s, seeded, preserves live) and `--live` (fails closed exit code 2 without credential/backend, mocked tests)
- [x] Chart 1 rendered with `render_kc_chart(...)` → `gate7_veto_and_uncertainty.png` (1400×820) + `.html`, title 43 / subtitle 72 chars
- [x] Chart 2 rendered with `render_kc_chart(...)` → `regime_state_size_cap.png` (1400×820) + `.html`, title 41 / subtitle 79 chars
- [x] `pytest` 51 passed; `python3 shared/security_scan.py --all` prints `OK — 0 findings`
- [x] Track B CLI workflow documented (own TabPFN-4 pipeline; no Claude Code or manual IDE step required)
- [x] `VIDEO_SCRIPT.md` finalized with exact live numbers from `results/metrics.json`
- [x] Demo video recorded from `VIDEO_SCRIPT.md` (`results/demo_video.mp4`: 167.0 s, 1920×1080, H.264/AAC voice-over)
- [x] Demo video reproducible via `src/record_demo_video.py` from committed live metrics, telemetry cache and charts (shared Kokoro voice `af_heart`, speed 1.1, pronunciation normalization; optional `hex transcribe` check; no credentials/API calls)
- [x] Zero-touch guardrail respected: existing doors unchanged; no broker code, no credentials, no internal IPs or local paths copied

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — ~2:46 demo script at natural narration
pace (hook, data gate, Gate-7 veto, P1..P6 regime machine, desk monitor,
charts, limitations) with the exact numbers from `results/metrics.json`.

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 167.0 s
(under the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 9.1 MB. Scene starts: ≈0:00 title, 0:13 dataset & layers, 0:35 engine,
1:08 chart 1, 1:53 chart 2, 2:28 limitations. Six narrated scenes follow the script text and use only
the committed live metrics, telemetry cache and KC Terminal Card charts.
Generated by [`src/record_demo_video.py`](src/record_demo_video.py) (shared
local neural Kokoro voice `af_heart` from `../shared/tts_voice.py`, speed 1.1;
shared timeline/encoding helpers in `../shared/demo_video.py`; `--speed`,
`--voice`, `--model-dir`, `--out` and `--work-dir` override defaults or keep the
deck, frames, clips, timeline and transcript for inspection). Narration passes
through pronunciation normalization before synthesis, and when `hex` is on PATH
the generator runs an optional `hex transcribe` check (`--no-hex-check` skips
it).

**Status note:** Track B submission is complete and verified in **live TabPFN-4**
mode on the repository-defined chronological 70/15/15 splits; the offline-demo path remains available and is
preserved as separate labeled artifacts.

## Demo video on YouTube

**Watch:** [Door 03b — MDQO Gate-7 Desk Monitor](https://youtu.be/QwemrldNSiw) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
