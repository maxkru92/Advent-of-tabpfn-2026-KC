# Door 03 — Impress the Grandmaster

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 03 of 8 · Status: **Ready · Verified (Live TabPFN-4)** · Deadline: **2026-12-24**

| | |
| --- | --- |
| **Status** | Ready · Verified — Track B "In the Wild" submission complete (live TabPFN-4 run on repository-defined splits, offline-demo path preserved) |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-24 (24 December 2026) |
| **Dataset** | [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) (primary) · [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) (supporting NaN-contract check) |
| **Task** | Track B "In the Wild" — fail-closed own modelling loop ("autofit" = our loop label, not Prior Labs Autofit) with OOS deployment gate and audit-ready pre-market briefing |
| **Primary metrics** | ROC-AUC, PR-AUC, Brier score, Brier Skill Score (BSS), Log-Loss, ECE; validation deployment gate on Brier + PR-AUC |

## Objective

"Impress the Grandmaster" is the open-format door. This submission is
**Track B — "In the Wild"**: a production-style modelling loop that validates
its inputs before every run, improves a volatility-expansion classifier over
five documented rounds of our own pipeline loop (labelled "autofit" in code/file names; **not Prior Labs Autofit** — the brief recommends Autofit but explicitly allows an own TabPFN pipeline, and no Prior Labs Autofit import, package, plugin or MCP session was used; consequently there was no Autofit steering and no Autofit weakness PR/issue), releases a model only when an out-of-sample
deployment gate passes, and emits an auditable institutional pre-market
briefing.

**Execution mode honesty:** the committed numbers below are **live TabPFN-4
results** produced by the hosted `tabpfn-client` API (`tabpfn-client 0.11.6`,
`model_path="v4_default"`, `random_state=42`) on the repository-defined chronological 70/15/15 splits
(`meta.execution_mode = "live"`, `meta.live_tabpfn_used = true`). Authentication
is loaded from the gitignored repo-root `.env` (`TABPFN_TOKEN` or
`TABPFN_API_KEY`) via `python-dotenv`; no credential is logged or committed. The
`--offline-demo` path remains available as a seeded sklearn surrogate
(`TabPFN-4 · offline demo`) for fast offline checks (< 15 s); when live
`results/metrics.json` is present, the offline run writes its outputs to
`results/metrics_offline_demo.json` and `results/autofit_session_report_offline_demo.json`
without overwriting the live artifacts. Offline numbers differ from live (offline champion R3: ROC-AUC 0.6621, PR-AUC 0.4186, Brier 0.1687, BSS +0.0732 vs live R4 0.6815 / 0.4295 / 0.1668 / +0.0832) and are not comparable as TabPFN-4 results. `--live` fails closed with exit code 2
when no real backend or credential is available.

## Datasets

### Primary — Door 15 volatility-regime panel (`door15_rel_vol_regime.parquet`)

| Property | Value |
| --- | --- |
| Rows | 4,164 hourly ES observations |
| Features | 21 numeric PIT features (ES OHLCV + VIX / VIX9D / VIX3M term structure) |
| Target | `target = 1` if realized volatility of the next 4 hourly log returns > 1.25 × trailing 24-bar RV |
| Positive rate | 0.254 overall (train 0.254 · validation 0.269 · test 0.239) |
| Provenance | Internal local-cache export (`local_cache` in `shared/datasets/MANIFEST.json`, internal hourly volatility & futures archive) — **not a public dataset**; splits are repository-defined chronological 70/15/15, not organiser/official splits |
| Time range | 2024-04-26 → 2026-09-18 (UTC) |
| Split (repository-defined) | train 2,915 · validation 625 · test 624 (chronological by timestamp) |
| Natural missingness | `vix_chg_24h` ≈ 21.9% NaN; small gaps in `ret_24h`, `rv_72h`, `volume_z_120`, `vix_chg_1h`, `vix_z_120` |

### Supporting — Door 08 PIT context benchmark (`door08_tabpfn4_thinking.parquet`)

Used in two concrete ways (no target peeking on Door 15):

1. **Fail-closed data gate:** the gate validates the Door 08 schema, context
   `row_order` chronology and its native-NaN contract before every run. Twelve
   option-surface features are 100 % missing across Door 08 (`net_gex_norm`,
   `spot_flip_dist_pct`, `call_wall_dist_pct`, `put_wall_dist_pct`, `fragility`,
   `atm_spread_bps`, `atm_iv`, `iv_minus_rv`, `skew_25d`, `ssvi_residual`,
   `net_vanna`, `net_charm`; `us10y` is ≈ 98 % missing overall and all-missing in
   the training split). Any drift fails the run.
2. **Supporting NaN-policy ablation:** native-NaN TabPFN-4 (live in the
   committed run; seeded HGB surrogate in `--offline-demo`) vs median
   imputation + missing indicators on Door 08 (4,344 rows, 26 features, repository-defined
   split 3,042 / 654 / 648), recorded under
   `supporting_benchmarks.door08_nan_ablation` in `results/metrics.json`.

Provenance, schemas and checksums for both datasets live in
[`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

## Setup

Run from the repository root:

```bash
# Python >= 3.10 is required by tabpfn-client>=0.11.2
uv venv --python 3.12 .venv && source .venv/bin/activate
pip install -r requirements.txt                       # includes tabpfn-client, lightgbm, python-dotenv, playwright
pip install -e ./door-03-impress-grandmaster          # adds scikit-learn>=1.3 + door package
# Put TABPFN_TOKEN (or TABPFN_API_KEY) in the gitignored repo-root .env (see .env.example)
```

PNG chart export uses Playwright (`playwright install chromium` is optional when
Google Chrome is installed). Rebuild shared assets only after changes:

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

## Reproduce

```bash
# 0) Live TabPFN-4 run (needs TABPFN_TOKEN in gitignored repo-root .env; API credits/runtime not recorded in metrics.json)
python3 door-03-impress-grandmaster/src/autofit_pipeline.py --live
#    -> results/metrics.json, results/autofit_session_report.json (live_tabpfn_used: true)

# 1) Offline-demo verification (~2 s, < 15 s budget; preserves live metrics.json
#    and writes results/metrics_offline_demo.json + autofit_session_report_offline_demo.json)
python3 door-03-impress-grandmaster/src/autofit_pipeline.py --offline-demo

# 2) KC Terminal Card chart from results/metrics.json (2x Retina PNG + interactive HTML)
python3 door-03-impress-grandmaster/src/plot_autofit.py
#    -> results/autofit_progression.png (1400x820) + .html

# 3) Auditable pre-market briefing (dry-run: no network, no tokens)
python3 door-03-impress-grandmaster/src/telegram_dispatcher.py --dry-run

# 4) Re-record the demo video from committed live metrics + chart (local neural
#    Kokoro voice af_heart, speed 1.1; ffmpeg/ffprobe, Playwright Chrome/Chromium;
#    optional `hex transcribe` check when `hex` is on PATH):
python3 door-03-impress-grandmaster/src/record_demo_video.py
#    optional: keep deck.html, scene PNGs/WAVs, voice_track.wav, timeline.json and transcript.txt outside the repo
python3 door-03-impress-grandmaster/src/record_demo_video.py --work-dir /tmp/door03-video-work

# 5) Tests + security gate
python3 -m pytest door-03-impress-grandmaster/tests -q
python3 shared/security_scan.py --all
```

## Results — live TabPFN-4 (`tabpfn-client` hosted API, `model_path="v4_default"`)

Execution mode: `live` · `live_tabpfn_used: true` · `tabpfn-client 0.11.6` ·
`model_path="v4_default"` · seed 42 · repository-defined chronological 70/15/15 split
2,915 / 625 / 624. BSS is measured against the training prevalence climatology
(`BSS = 1 − Brier_model / Brier_climatology`). The loop adapts the locked-split
and ensemble principle to a single chronological time-series split
(2,915 / 625 / 624) instead of multi-fold cross-validation, to avoid
cross-fold leakage. The deployment gate uses **validation** only; test metrics
are reported after the champion is fixed. API credits and wall-clock runtime for the committed run were **not recorded** in `metrics.json` (no call log/timing field); earlier 60,000-credit / ≈13 s figures are unverifiable and withdrawn. R4 reuses R1–R3 predictions.

| Round | Change | Val Brier | Val PR-AUC | Val BSS | Gate (vs champion) | Test ROC-AUC | Test PR-AUC | Test Brier | Test BSS |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **R0** | Naive logistic regression (21 raw features) | 0.1791 | 0.4326 | +0.0897 | Seed champion | 0.6780 | 0.4444 | 0.1661 | +0.0876 |
| **R1** | TabPFN-4 raw features (native NaN) | 0.1759 | 0.4558 | +0.1060 | **PASS** vs R0 (ΔBrier −0.0032, ΔPR-AUC +0.0232) | 0.6773 | 0.4195 | 0.1679 | +0.0773 |
| **R2** | + 5 domain features (`slope_3m_9d`, `vrp_z`, `ts_curvature`, `vix_butterfly`, `rv_accel_4_24`), train-only median imputation | 0.1769 | 0.4503 | +0.1007 | FAIL vs R1 (ΔBrier +0.0010, ΔPR-AUC −0.0055) → keep R1 | 0.6841 | 0.4267 | 0.1671 | +0.0818 |
| **R3** | Native-NaN preservation on same 26 features | 0.1760 | 0.4570 | +0.1053 | FAIL vs R1 (ΔBrier +0.0001, ΔPR-AUC +0.0011) → keep R1 | 0.6871 | 0.4275 | 0.1666 | +0.0844 |
| **R4** | Caruana greedy forward ensemble (20 iterations with replacement on validation predictions) over R1/R2/R3 TabPFN-4 variants + LightGBM + logistic | 0.1756 | 0.4599 | +0.1075 | **PASS** vs R1 (ΔBrier −0.0003, ΔPR-AUC +0.0041) → **CHAMPION** | 0.6815 | 0.4295 | 0.1668 | +0.0832 |

**Champion: R4 — Caruana Greedy Ensemble** (validation Brier 0.1756,
PR-AUC 0.4599). Full champion snapshot:

| Split | n | ROC-AUC | PR-AUC | Brier | Brier climatology | BSS | Log-Loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 625 | 0.7222 | 0.4599 | 0.1756 | 0.1968 | +0.1075 | 0.5205 | 0.0637 |
| test | 624 | 0.6815 | 0.4295 | 0.1668 | 0.1820 | +0.0832 | 0.5107 | 0.0404 |

**R4 ensemble ledger (Caruana greedy forward selection, 20 iterations with
replacement, validation Brier objective):**

| Member | Selection count | Weight | Validation Brier |
| --- | ---: | ---: | ---: |
| `tabpfn4_raw_native` (R1) | 13 | 0.65 | 0.175910 |
| `tabpfn4_domain_native` (R3) | 1 | 0.05 | 0.176047 |
| `lightgbm_domain_native` | 2 | 0.10 | 0.183387 |
| `logistic_domain_imputed` | 4 | 0.20 | 0.178142 |
| `tabpfn4_domain_imputed` (R2) | 0 | 0.00 | 0.176949 |
| `logistic_raw` (R0) | 0 | 0.00 | 0.179117 |

The full 20-step selection trace is saved in `results/autofit_session_report.json`
(and `results/metrics.json`) under `ensemble_selection` / `rounds[4]`.

Key findings:

- **Own-loop progression:** R1 passes the strict dual-metric gate over R0
  (validation Brier ↓ and PR-AUC ↑); R2 and R3 fail against R1; R4 (Caruana
  greedy ensemble) passes against R1 and becomes champion with validation BSS
  **+0.1075** and test BSS **+0.0832**. Honest caveat: R0 has a slightly higher
  test BSS (+0.0876) and lower test Brier (0.1661 vs 0.1668) than R4 — the
  validation gate was decided on 625 rows, so test differences of this size are
  within noise and R0 remains a strong baseline.
- **Caruana greedy ensemble:** 20 iterations with replacement on held-out
  validation predictions allocate 65 % to R1 raw native-NaN TabPFN-4, 20 % to
  engineered logistic regression, 10 % to LightGBM and 5 % to R3 domain-native
  TabPFN-4. R4 adds no extra TabPFN API calls (it reuses R1–R3 predictions).
- **Native-NaN ablation (R2 imputed vs R3 native):** on identical 26 engineered
  features, native NaN improves validation Brier by −0.000902 and validation
  PR-AUC by +0.006636; test Brier −0.000471 and test PR-AUC +0.000748. Native
  NaN wins both validation metrics in this live run, but R3 still fails the gate
  against R1 (ΔBrier +0.000137, ΔPR-AUC +0.001138).
- **Door 08 supporting NaN check (live TabPFN-4):** native NaN beats median
  imputation + indicators on validation (Brier 0.2861 vs 0.2939, PR-AUC 0.6432
  vs 0.6398); on test the order flips (Brier 0.3228 vs 0.3140, PR-AUC 0.2306 vs
  0.2386). Both have negative BSS because Door 08 shifts strongly from train
  prevalence 0.546 to test 0.284; this check is used only for the NaN policy
  comparison and reported honestly as mixed.
- **Runtime & cost:** not recorded — `metrics.json` contains no call log, credit count or timing field, so no runtime/cost figure is claimed for the live run;
  offline-demo verification completes in ≈ 2 s (< 15 s budget). Metrics are
  deterministic given the model seed and saved artifacts; wall-clock timings
  vary slightly between runs.

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — `render_kc_chart(...)` wraps the option in a KC Terminal Card (header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus interactive HTML (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

### Own-loop ("autofit") progression — validation & test BSS + ROC-AUC across R0–R4

![Door 03 autofit progression](results/autofit_progression.png)

Interactive version: [`results/autofit_progression.html`](results/autofit_progression.html)
(open in a browser for the KC tooltip). The chart reads `results/metrics.json`
and is rendered by [`src/plot_autofit.py`](src/plot_autofit.py) via
`render_kc_chart(...)`: paired bars show validation (`#00e5ff`) and test
(`#00ffbb`) Brier Skill Score on the left axis; lines show validation (`#8b5cf6`)
and test (`#3b82f6`) ROC-AUC on the right axis; the gold dashed markLine is the
deployment-gate floor at R0 validation BSS (`0.090`). The committed chart is
rendered from the **live** `results/metrics.json` and is titled
`Door 03 · Autofit Progression (Live TabPFN-4)`. Outcome: **1400×820 px**
2× Retina PNG + standalone HTML.

**Chart outputs:** `results/*.png` (2× Retina PNG, embedded above) + `results/*.html` (interactive). **Data files:** `results/metrics.json` · `results/autofit_session_report.json` (live) · `results/metrics_offline_demo.json` · `results/autofit_session_report_offline_demo.json` (offline-demo check).

## Decision rule

1. **Data gate (fail-closed, before every run):** exact schema and dtypes,
   binary target without NaN, repository-defined split labels, monotonic unique UTC
   timestamps within the declared as-of bound, chronological split blocks, NaN
   drift ≤ 0.015 absolute vs `shared/datasets/MANIFEST.json`, and the Door 08
   native-NaN contract. Any violation exits with code 3 and writes no results.
2. **Deployment gate (OOS, validation only):** a round replaces the champion
   only if **validation Brier is strictly lower AND validation PR-AUC is
   strictly higher** than the champion's. R0 seeds the champion. Champion after
   five rounds: **R4 — Caruana Greedy Ensemble**.
3. **Signal threshold:** the champion's probability threshold maximises F1 on
   validation (selected on validation only, never on test): **0.1881**.
   Latest test-split row (2026-09-18 16:00 UTC, ES):
   probability **0.4166** ≥ 0.1881 → **ELEVATED VOL EXPANSION RISK**.
   Top validation drivers (|Spearman ρ|): `iv_rv_ratio` (+0.3085), `vrp_z`
   (+0.3085), `rv_24h` (−0.2487), `vix_chg_24h` (+0.1916), `rv_4h` (−0.1198).
   This is a research signal, not investment advice.

### Pre-market briefing (dry-run)

`python3 door-03-impress-grandmaster/src/telegram_dispatcher.py --dry-run`
prints a deterministic briefing (**dry-run print only — no alert is dispatched**; real sending requires `--send` plus `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` and was never executed for this submission). Committed sample:

```text
[DRY-RUN] KRUPP CAPITAL · INSTITUTIONAL PRE-MARKET BRIEFING
Door 03 — Impress the Grandmaster · Track B "In the Wild"
================================================================
As of (UTC): 2026-09-18T16:00:00+00:00 | Symbol: ES
Execution mode: live | Live TabPFN-4 used: yes
Champion: R4 — Caruana Greedy Ensemble

VOLATILITY-EXPANSION REGIME SIGNAL
  Probability (next-4h RV expansion): 0.4166
  Decision threshold (validation F1-max): 0.1881
  Regime call: ELEVATED VOL EXPANSION RISK

TOP FEATURE DRIVERS (validation Spearman rho, |rho| descending)
  1. iv_rv_ratio        rho=+0.3085  latest=198.7982
  2. vrp_z              rho=+0.3085  latest=1.3620
  3. rv_24h             rho=-0.2487  latest=0.000775
  4. vix_chg_24h        rho=+0.1916  latest=-0.220000
  5. rv_4h              rho=-0.1198  latest=0.000895

MODEL SNAPSHOT (official test split, champion round)
  ROC-AUC 0.6815 | PR-AUC 0.4295 | Brier 0.1668 | BSS +0.0832 | Log-Loss 0.5107 | ECE 0.0404
Provenance: shared/datasets/door15_rel_vol_regime.parquet · 4,164 rows · official chronological 70/15/15 (train/validation/test)
Engine note: Live TabPFN-4 results from the hosted tabpfn-client API (model_path='v4_default') on the official shared dataset split; not offline surrogate results.
Disclaimer: Live TabPFN-4 research output on the official shared dataset split; not investment advice.
----------------------------------------------------------------
Audit SHA-256: 4c1ae39a1153496229ed891972b1042af89d1158664add34af2ec48d83046044
[DRY-RUN] No network call was made and no message was dispatched. Use --send with environment-configured bot credentials to dispatch.
```

- The audit hash is `SHA-256` over the canonical JSON payload (sorted keys,
  compact separators, excluding the hash field itself); it changes if any
  briefing field changes.
- `--json` prints the canonical payload; `--out FILE` writes the briefing text.
- Live dispatch requires **both** `--send` and the environment variables
  `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`; missing credentials exit with
  code 2 and send nothing. Tokens are never printed, logged or committed.
- No wall-clock timestamps are written to results, briefings or charts.

## Failure modes & limitations

- **Live API dependency and quota.** Committed metrics come from the hosted
  TabPFN-4 API through `tabpfn-client 0.11.6` (`model_path="v4_default"`) on
  2026-12-16 (credits/runtime not recorded). `--live` fails closed with exit
  code 2 without a credential/backend; pytest uses mocked live backends and
  never calls the API. Live outputs can change if the hosted model or client is
  updated; the committed artifacts are the reproducible snapshot of this run.
  `--offline-demo` (seeded sklearn surrogate) is preserved and writes separate
  `*_offline_demo.json` artifacts when live metrics exist.
- **Small evaluation splits and noisy gate.** Validation has 625 rows (168
  positives) and test 624 rows (149 positives); differences between rounds are
  small (e.g. R4 vs R1 validation Brier −0.000285) and confidence intervals are
  wide. Honest caveat: R0 has a slightly higher test BSS (+0.0876) and slightly
  lower test Brier (0.1661 vs 0.1668) than champion R4 (+0.0832 test BSS), yet
  R4 wins the strict validation gate. The AND-gate is conservative by design;
  a single-metric or repeated-CV gate could behave differently.
- **Selective ensemble uses validation twice.** The Caruana greedy selection
  (20 iterations with replacement) fits its weights on the same 625-row
  validation split used by the deployment gate, so validation numbers for R4
  are optimistic for the selection step; the test split is untouched until
  final evaluation. With only 625 validation rows, greedy weights can overfit
  the selection split — the ensemble's test BSS (+0.0832) is **above** R1's test
  BSS (+0.0773) but below R0's (+0.0876); R0 logistic also beats R4 on test PR-AUC (0.4444 vs 0.4295). No confidence intervals/bootstrap were computed, so none of these gaps is shown to exceed noise.
- **Prevalence shift.** Validation prevalence is 0.269 and test 0.239 (train
  0.254); Door 08 shifts even more strongly (train 0.546 → test 0.284), which
  is why the supporting live Door 08 check shows negative BSS and flips order
  between validation and test (native NaN better on validation, imputed better
  on test Brier/PR-AUC).
- **Simple PIT feature engineering.** Domain features (5) use only the current
  row plus train-fitted VRP z-score statistics: `slope_3m_9d`, `ts_curvature`,
  `vix_butterfly = vix − 0.5·(vix9d + vix3m)`, `rv_accel_4_24 = rv_4h / rv_24h`
  (denominator guarded to positive values) and `vrp_z`. No long-window rolling
  joins or cross-asset features were added. `vix_chg_24h` has ~22 %
  missingness; it is preserved as NaN for native-NaN models and imputed from
  train medians only for the imputed arms.
- **Gate threshold & data-gate tolerance.** NaN drift tolerance is 0.015
  absolute against the fixed `MANIFEST.json` reference; a legitimate dataset
  refresh with different missingness would fail closed until the manifest is
  refreshed. The 0.1881 signal threshold is a validation-F1 heuristic, not a
  cost-aware trading threshold.
- **Briefing is research output.** The latest-row snapshot and regime call are
  illustrative, not investment advice; live Telegram delivery itself is not
  exercised in this environment (dry-run and mocked transport only).

## Submission layout

```text
door-03-impress-grandmaster/
├── README.md                        # brief, setup, results, charts, decision rule, limitations
├── pyproject.toml                   # door package metadata (tabpfn-client, lightgbm, python-dotenv)
├── src/
│   ├── __init__.py
│   ├── autofit_pipeline.py          # CLI + 5-round orchestration (--offline-demo / --live); re-exports all helpers
│   ├── data_gate.py                 # fail-closed schema, NaN-drift, PIT and native-NaN data gate
│   ├── metrics_stats.py             # metrics, calibration, deployment gate, threshold, drivers, Caruana ensemble
│   ├── live_client.py               # prediction/supporting-benchmark helpers + atomic JSON output layer
│   ├── model_adapter.py             # live tabpfn-client v4_default adapter + deterministic offline surrogate
│   ├── plot_autofit.py              # KC Terminal Card via shared render_kc_chart(...)
│   ├── telegram_dispatcher.py       # deterministic dry-run briefing + optional --send
│   └── record_demo_video.py         # reproducible demo video recorder (shared Kokoro voice af_heart speed 1.1, Playwright + ffmpeg)
├── tests/
│   ├── conftest.py
│   ├── test_autofit.py              # 21 tests (gate, metrics, greedy ensemble, pipeline, live mock, briefing, chart)
│   └── test_record_demo_video.py    # 6 tests (metrics validation, script sync, deck HTML, CLI)
├── data/.gitkeep                    # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json                 # live TabPFN-4 results (live_tabpfn_used: true)
│   ├── autofit_session_report.json  # live 5-round ledger + ensemble selection trace
│   ├── metrics_offline_demo.json    # offline-demo check (live metrics preserved)
│   ├── autofit_session_report_offline_demo.json
│   ├── autofit_progression.png      # 1400×820 2x Retina KC Terminal Card (live)
│   ├── autofit_progression.html     # interactive KC tooltip rgba(6,12,17,0.95)
│   ├── demo_video.mp4               # recorded demo video: 137.7 s, 1920×1080, H.264/AAC voice-over
└── VIDEO_SCRIPT.md                  # ~2.3-minute natural-pace demo script with exact live numbers
```

## Checklist

- [x] Fail-closed data gate (schema, NaN drift, PIT timestamps, Door 08 native-NaN contract) tested
- [x] 5 documented own-loop rounds ("autofit" label only, not Prior Labs Autofit) R0–R4 saved in `results/autofit_session_report.json`
- [x] OOS deployment gate on validation Brier AND PR-AUC; champion recorded per round (R4 — Caruana Greedy Ensemble)
- [x] ROC-AUC, PR-AUC, Brier, BSS, Log-Loss, ECE reported; climatology + logistic + LightGBM baselines included
- [x] Caruana greedy forward ensemble selection (20 iterations, with replacement, validation Brier) saved in ledger/metrics
- [x] Live TabPFN-4 run completed (`tabpfn-client 0.11.6`, `model_path="v4_default"`, `live_tabpfn_used: true`; credits not recorded)
- [x] Dual-mode `--offline-demo` (≈ 2 s, seeded, preserves live metrics) and `--live` (fails closed without credential/backend, mocked tests)
- [x] Chart rendered with `render_kc_chart(...)` → `results/autofit_progression.png` (1400×820) + `.html`, live provenance, embedded above
- [x] Dry-run pre-market briefing deterministic with live SHA-256 audit hash and no network/tokens
- [x] `pytest` 27 passed (from repo root and door folder); `python3 shared/security_scan.py --all` prints `OK — 0 findings`
- [x] `VIDEO_SCRIPT.md` finalized with exact live numbers from `results/metrics.json`
- [x] Demo video recorded from `VIDEO_SCRIPT.md` (`results/demo_video.mp4`: 137.7 s, 1920×1080, H.264/AAC voice-over)
- [x] Demo video reproducible via `src/record_demo_video.py` from committed live metrics and chart (no credentials/API calls; shared Kokoro voice af_heart speed 1.1; optional `hex transcribe` check)
- [x] Live TabPFN-4 numbers — committed artifacts replaced with the real live run before the deadline

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — ~2.3-minute demo script at natural
narration pace (hook, data gate, own-loop rounds, gate outcome, briefing,
limitations) with the exact numbers from `results/metrics.json`.

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 137.7 s
(under the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 7.0 MB. Scene starts: ≈0:00 title, 0:09 dataset, 0:21 own-loop
rounds, 0:46 chart, 1:41 dry-run briefing, 2:03 limitations. Generated by
[`src/record_demo_video.py`](src/record_demo_video.py) (local neural Kokoro
voice `af_heart` from `../shared/tts_voice.py`, speed 1.1, pronunciation
normalization before synthesis, shared timeline/encoding helpers from
`../shared/demo_video.py`; `--speed`, `--voice`, `--model-dir` and
`--work-dir` override defaults or keep the deck, frames, clips, timeline and
transcript for inspection). When `hex` is on PATH the generator runs an
optional `hex transcribe` check on the final video (`--no-hex-check` skips it).

**Status note:** Track B submission is complete and verified in **live
TabPFN-4** mode on the repository-defined chronological 70/15/15 splits; the offline-demo path remains available
and is preserved as separate artifacts.

## Demo video on YouTube

**Watch:** [Door 03 — Impress the Grandmaster](https://youtu.be/3rJvHIIGmT0) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
