# Door 03 — Impress the Grandmaster

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 03 of 8 · Status: **Ready · Verified (offline demo)** · Deadline: **2026-12-24**

| | |
| --- | --- |
| **Status** | Ready · Verified — Track B "In the Wild" submission complete (offline-demo benchmark verified; live path implemented) |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2026-12-24 (24 December 2026) |
| **Dataset** | [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) (primary) · [`shared/datasets/door08_tabpfn4_thinking.parquet`](../shared/datasets/door08_tabpfn4_thinking.parquet) (supporting NaN-contract check) |
| **Task** | Track B "In the Wild" — fail-closed autofit modelling loop with OOS deployment gate and audit-ready pre-market briefing |
| **Primary metrics** | ROC-AUC, PR-AUC, Brier score, Brier Skill Score (BSS), Log-Loss, ECE; validation deployment gate on Brier + PR-AUC |

## Objective

"Impress the Grandmaster" is the open-format door. This submission is
**Track B — "In the Wild"**: a production-style modelling loop that validates
its inputs before every run, improves a volatility-expansion classifier over
five documented autofit rounds, releases a model only when an out-of-sample
deployment gate passes, and emits an auditable institutional pre-market
briefing.

**Execution mode honesty:** the committed numbers below are **offline-demo
results** produced by the seeded sklearn surrogate labelled
`TabPFN-4 · offline demo` (`engine: tabpfn4_offline_surrogate`) on the official
splits. They are **not** live TabPFN-4 API results. The `--live` path is
implemented in [`src/model_adapter.py`](src/model_adapter.py) (uses local
`tabpfn` or `tabpfn_client` with `TABPFN_API_KEY` and fails loudly if no real
backend exists) and is unit-tested with a mocked backend; run
`python3 door-03-impress-grandmaster/src/autofit_pipeline.py --live` with a real
backend to replace the offline numbers.

## Datasets

### Primary — Door 15 volatility-regime panel (`door15_rel_vol_regime.parquet`)

| Property | Value |
| --- | --- |
| Rows | 4,164 hourly ES observations |
| Features | 21 numeric PIT features (ES OHLCV + VIX / VIX9D / VIX3M term structure) |
| Target | `target = 1` if realized volatility of the next 4 hourly log returns > 1.25 × trailing 24-bar RV |
| Positive rate | 0.254 overall (train 0.254 · validation 0.269 · test 0.239) |
| Time range | 2024-04-26 → 2026-09-18 (UTC) |
| Official split | train 2,915 · validation 625 · test 624 (chronological by timestamp) |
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
2. **Supporting NaN-policy ablation:** native-NaN HGB surrogate vs median
   imputation + missing indicators on Door 08 (4,344 rows, 26 features, official
   split 3,042 / 654 / 648), recorded under
   `supporting_benchmarks.door08_nan_ablation` in `results/metrics.json`.

Provenance, schemas and checksums for both datasets live in
[`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

## Setup

Run from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -r requirements.txt                       # numpy, pandas, pyarrow, playwright
pip install -e ./door-03-impress-grandmaster          # adds scikit-learn>=1.3 + door package
pip install tabpfn                                    # optional: only for --live (official TabPFN-4 instructions)
```

PNG chart export uses Playwright (`playwright install chromium` is optional when
Google Chrome is installed). Rebuild shared assets only after changes:

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

## Reproduce

```bash
# 1) Fail-closed data gate + 5-round autofit loop (offline demo, ~3 s, < 15 s budget)
python3 door-03-impress-grandmaster/src/autofit_pipeline.py --offline-demo
#    -> results/metrics.json, results/autofit_session_report.json

# 2) Deterministic KC Terminal Card chart (2x Retina PNG + interactive HTML)
python3 door-03-impress-grandmaster/src/plot_autofit.py
#    -> results/autofit_progression.png (1400x820) + .html

# 3) Auditable pre-market briefing (dry-run: no network, no tokens)
python3 door-03-impress-grandmaster/src/telegram_dispatcher.py --dry-run

# 4) Tests + security gate
python3 -m pytest door-03-impress-grandmaster/tests -q
python3 shared/security_scan.py

# Live path (requires a real TabPFN-4 backend; exits 2 if unavailable, never fakes results)
python3 door-03-impress-grandmaster/src/autofit_pipeline.py --live
```

## Results — offline demo (`TabPFN-4 · offline demo` surrogate)

Execution mode: `offline-demo` · `live_tabpfn_used: false` · seed 42 · official
chronological split 2,915 / 625 / 624. BSS is measured against the training
prevalence climatology (`BSS = 1 − Brier_model / Brier_climatology`). The
deployment gate uses **validation** only; test metrics are reported after the
champion is fixed.

| Round | Change | Val Brier | Val PR-AUC | Val BSS | Gate (vs champion) | Test ROC-AUC | Test PR-AUC | Test Brier | Test BSS |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **R0** | Naive logistic regression (21 raw features) | 0.1791 | 0.4326 | +0.0897 | Seed champion | 0.6780 | 0.4444 | 0.1661 | +0.0876 |
| **R1** | TabPFN-4 raw features (native NaN) | 0.1761 | 0.4729 | +0.1051 | **PASS** vs R0 (ΔBrier −0.0030, ΔPR-AUC +0.0402) | 0.6655 | 0.4175 | 0.1681 | +0.0763 |
| **R2** | + domain features (`slope_3m_9d`, `vrp_z`, `ts_curvature`), train-only median imputation | 0.1755 | 0.4858 | +0.1080 | **PASS** vs R1 (ΔBrier −0.0006, ΔPR-AUC +0.0130) → **CHAMPION** | 0.6641 | 0.4115 | 0.1691 | +0.0710 |
| **R3** | Native-NaN preservation on same 24 features | 0.1753 | 0.4786 | +0.1090 | FAIL vs R2 (ΔBrier −0.0002, ΔPR-AUC −0.0072) → keep R2 | 0.6702 | 0.4245 | 0.1679 | +0.0774 |
| **R4** | Calibrated ensemble (50/50 TabPFN-4 path + logistic, Platt on train OOF) | 0.1758 | 0.4627 | +0.1064 | FAIL vs R2 (ΔBrier +0.0003, ΔPR-AUC −0.0231) → keep R2 | 0.6814 | 0.4496 | 0.1657 | +0.0896 |

**Champion: R2 — Domain Feature Engineering** (validation Brier 0.1755,
PR-AUC 0.4858). Full champion snapshot:

| Split | n | ROC-AUC | PR-AUC | Brier | Brier climatology | BSS | Log-Loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 625 | 0.7074 | 0.4858 | 0.1755 | 0.1968 | +0.1080 | 0.5278 | 0.0591 |
| test | 624 | 0.6641 | 0.4115 | 0.1691 | 0.1820 | +0.0710 | 0.5185 | 0.0435 |

Key findings:

- **Autofit progression:** R1 and R2 pass the strict dual-metric gate over R0
  (validation Brier ↓ and PR-AUC ↑); R3 improves validation Brier slightly but
  loses validation PR-AUC, so the gate blocks it; R4 has the **best test BSS
  (+0.0896) and test PR-AUC (0.4496)** but fails the validation gate on PR-AUC
  and is not promoted. This is the gate working as specified — and an honest
  warning that 625 validation rows make promotion decisions noisy.
- **Native-NaN ablation (R2 imputed vs R3 native):** on identical 24 engineered
  features, native NaN improves validation Brier by −0.000191 and test Brier by
  −0.001153 (+0.0130 test PR-AUC) but lowers validation PR-AUC by −0.007216.
  Result: mixed — native NaN is not a free win on this small table.
- **Door 08 supporting NaN check:** native NaN beats median imputation +
  indicators on validation (Brier 0.2672 vs 0.2716, PR-AUC 0.6551 vs 0.6536) and
  test (Brier 0.2885 vs 0.2918), but both have negative BSS because Door 08 has
  a large train→test prevalence shift (0.546 → 0.284); this check is used only
  for the NaN policy comparison.
- **Runtime:** offline demo end-to-end (gate + 5 rounds + OOF calibration +
  Door 08 check + JSON write) completes in ≈ 2.3 s locally (budget < 15 s).
  Runtime is a single-run measurement; model metrics are deterministic (seeded).

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — `render_kc_chart(...)` wraps the option in a KC Terminal Card (header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus interactive HTML (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

### Autofit progression — validation & test BSS + ROC-AUC across R0–R4

![Door 03 autofit progression](results/autofit_progression.png)

Interactive version: [`results/autofit_progression.html`](results/autofit_progression.html)
(open in a browser for the KC tooltip). The chart reads `results/metrics.json`
and is rendered by [`src/plot_autofit.py`](src/plot_autofit.py) via
`render_kc_chart(...)`: paired bars show validation (`#00e5ff`) and test
(`#00ffbb`) Brier Skill Score on the left axis; lines show validation (`#8b5cf6`)
and test (`#3b82f6`) ROC-AUC on the right axis; the gold dashed markLine is the
deployment-gate floor at R0 validation BSS (`0.090`). Outcome: **1400×820 px**
2× Retina PNG + standalone HTML.

**Chart outputs:** `results/*.png` (2× Retina PNG, embedded above) + `results/*.html` (interactive). **Data files:** `results/metrics.json` · `results/autofit_session_report.json`.

## Decision rule

1. **Data gate (fail-closed, before every run):** exact schema and dtypes,
   binary target without NaN, official split labels, monotonic unique UTC
   timestamps within the declared as-of bound, chronological split blocks, NaN
   drift ≤ 0.015 absolute vs `shared/datasets/MANIFEST.json`, and the Door 08
   native-NaN contract. Any violation exits with code 3 and writes no results.
2. **Deployment gate (OOS, validation only):** a round replaces the champion
   only if **validation Brier is strictly lower AND validation PR-AUC is
   strictly higher** than the champion's. R0 seeds the champion. Champion after
   five rounds: **R2 — Domain Feature Engineering**.
3. **Signal threshold:** the champion's probability threshold maximises F1 on
   validation (selected on validation only, never on test): **0.2647**.
   Latest test-split row (2026-09-18 16:00 UTC, ES):
   probability **0.3350** ≥ 0.2647 → **ELEVATED VOL EXPANSION RISK**.
   Top validation drivers (|Spearman ρ|): `iv_rv_ratio` (+0.3085), `vrp_z`
   (+0.3085), `rv_24h` (−0.2487), `vix_chg_24h` (+0.1916), `rv_4h` (−0.1198).
   This is a research signal, not investment advice.

### Pre-market briefing (dry-run)

`python3 door-03-impress-grandmaster/src/telegram_dispatcher.py --dry-run`
prints a deterministic briefing (no network, no tokens). Committed sample:

```text
[DRY-RUN] KRUPP CAPITAL · INSTITUTIONAL PRE-MARKET BRIEFING
Door 03 — Impress the Grandmaster · Track B "In the Wild"
================================================================
As of (UTC): 2026-09-18T16:00:00+00:00 | Symbol: ES
Execution mode: offline-demo | Live TabPFN-4 used: no
Champion: R2 — Domain Feature Engineering

VOLATILITY-EXPANSION REGIME SIGNAL
  Probability (next-4h RV expansion): 0.3350
  Decision threshold (validation F1-max): 0.2647
  Regime call: ELEVATED VOL EXPANSION RISK

TOP FEATURE DRIVERS (validation Spearman rho, |rho| descending)
  1. iv_rv_ratio        rho=+0.3085  latest=198.7982
  2. vrp_z              rho=+0.3085  latest=1.3620
  3. rv_24h             rho=-0.2487  latest=0.000775
  4. vix_chg_24h        rho=+0.1916  latest=-0.220000
  5. rv_4h              rho=-0.1198  latest=0.000895

MODEL SNAPSHOT (official test split, champion round)
  ROC-AUC 0.6641 | PR-AUC 0.4115 | Brier 0.1691 | BSS +0.0710 | Log-Loss 0.5185 | ECE 0.0435
Provenance: shared/datasets/door15_rel_vol_regime.parquet · 4,164 rows · official chronological 70/15/15 (train/validation/test)
Engine note: Offline-demo results use the seeded sklearn surrogate labelled 'TabPFN-4 · offline demo', not the live TabPFN-4 API. Run --live with tabpfn / tabpfn-client to evaluate the real model.
Disclaimer: Offline-demo research output on the official shared dataset split; not investment advice.
----------------------------------------------------------------
Audit SHA-256: 0bf4faedbf334de1e3c13560546169e67b22a0e51d02064cab411cde130dd0bd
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

- **Offline surrogate, not live TabPFN-4.** All committed metrics come from the
  sklearn HistGradientBoosting surrogate (`TabPFN-4 · offline demo`). Live
  `--live` execution depends on an installed `tabpfn` / `tabpfn_client`
  backend, which is not available in this environment; the live branch is
  covered only by mocked unit tests here.
- **Small evaluation splits.** Validation has 625 rows (168 positives) and test
  624 rows (149 positives); differences between rounds are small (e.g. R1→R2
  validation Brier −0.0006) and confidence intervals are wide. Test BSS is
  noisy: R4 has the best test BSS (0.0896) yet the strict validation gate keeps
  R2 (test BSS 0.0710). The AND-gate is conservative by design; a single-metric
  or repeated-CV gate could behave differently.
- **Prevalence shift.** Validation prevalence is 0.269 and test 0.239 (train
  0.254); Door 08 shifts even more strongly (train 0.546 → test 0.284), which
  is why the supporting Door 08 check shows negative BSS despite using the same
  pipeline.
- **Simple PIT feature engineering.** Domain features use only the current row
  plus train-fitted VRP z-score statistics; no long-window rolling joins or
  cross-asset features were added. `vix_chg_24h` has ~22 % missingness and is
  handled natively by the surrogate; median imputation is fitted on train only.
- **Gate threshold & data-gate tolerance.** NaN drift tolerance is 0.015
  absolute against the fixed `MANIFEST.json` reference; a legitimate dataset
  refresh with different missingness would fail closed until the manifest is
  refreshed. The 0.2647 signal threshold is a validation-F1 heuristic, not a
  cost-aware trading threshold.
- **Briefing is research output.** The latest-row snapshot and regime call are
  illustrative, not investment advice; live Telegram delivery itself is not
  exercised in this environment (dry-run and mocked transport only).

## Submission layout

```text
door-03-impress-grandmaster/
├── README.md                        # brief, setup, results, charts, decision rule, limitations
├── pyproject.toml                   # door package metadata (adds scikit-learn)
├── src/
│   ├── __init__.py
│   ├── autofit_pipeline.py          # fail-closed data gate + 5-round loop + OOS gate (--offline-demo / --live)
│   ├── model_adapter.py             # live TabPFN-4 adapter + deterministic offline surrogate
│   ├── plot_autofit.py              # KC Terminal Card via shared render_kc_chart(...)
│   └── telegram_dispatcher.py       # deterministic dry-run briefing + optional --send
├── tests/
│   ├── conftest.py
│   └── test_autofit.py              # 15 tests (gate, metrics, pipeline, live mock, briefing, chart)
├── data/.gitkeep                    # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json
│   ├── autofit_session_report.json
│   ├── autofit_progression.png      # 1400×820 2x Retina KC Terminal Card
│   └── autofit_progression.html     # interactive KC tooltip rgba(6,12,17,0.95)
└── VIDEO_SCRIPT.md                  # 100-second demo script with exact numbers
```

## Checklist

- [x] Fail-closed data gate (schema, NaN drift, PIT timestamps, Door 08 native-NaN contract) tested
- [x] 5 documented autofit rounds R0–R4 saved in `results/autofit_session_report.json`
- [x] OOS deployment gate on validation Brier AND PR-AUC; champion recorded per round (R2)
- [x] ROC-AUC, PR-AUC, Brier, BSS, Log-Loss, ECE reported; climatology + logistic + HGB baselines included
- [x] Dual-mode `--offline-demo` (≈ 2.3 s, seeded; runtime measurement varies slightly) and `--live` (fails loudly without backend, mocked test)
- [x] Chart rendered with `render_kc_chart(...)` → `results/autofit_progression.png` (1400×820) + `.html`, embedded above
- [x] Dry-run pre-market briefing deterministic with SHA-256 audit hash and no network/tokens
- [x] `pytest` 15 passed (from repo root and door folder); `python3 shared/security_scan.py` prints `OK — 0 findings`
- [x] `VIDEO_SCRIPT.md` finalized with exact numbers from `results/metrics.json`
- [ ] Live TabPFN-4 numbers — replace offline demo by running `--live` with a real backend before the deadline

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 100-second demo script (hook, data gate,
autofit rounds, gate outcome, briefing, limitations) with the exact numbers
from `results/metrics.json`.

**Status note:** Track B submission is complete and verified in offline-demo
mode; live TabPFN-4 execution remains optional until a backend is available.
