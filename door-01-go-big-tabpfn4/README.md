# Door 01 — Go Big with TabPFN-4

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 01 of 8 · Status: **Ready · Verified (Live TabPFN-4)** · Deadline: **2026-12-22**

| | |
| --- | --- |
| **Status** | Ready · Verified — live TabPFN-4 API run complete (`live_tabpfn_used: true`); offline-demo path retained |
| **Track** | Track 3 — "Get the most out of it" (context-scaling study) |
| **Opens** | Open now |
| **Deadline** | 2026-12-22 (22 December 2026) |
| **Dataset** | [`shared/datasets/door01_go_big.parquet`](../shared/datasets/door01_go_big.parquet) |
| **Task** | Binary classification — next 15-bar direction of ES; embargoed context-scaling curve |
| **Primary metrics** | ROC-AUC, PR-AUC, Brier, Brier Skill Score, Log-Loss, ECE, inference latency |

## Objective

**Track 3 — "Get the most out of it":** how accuracy, calibration and runtime
change as the TabPFN-4 in-context window grows. Honest brief-gap note: the
dataset is 107,969 rows from an internal cache export (not a public dataset,
and below the brief's "at least a few hundred thousand rows"), the largest
context actually run is 74,579 rows (0.75% of the 10M-row context, never
>= 100k), and there is no TabPFN-3.5 baseline arm. This is a context-scaling
study within the data available, not a 10M-row demonstration.

Push TabPFN-4 on a large, noisy, realistic financial table: 107,969 rows of
point-in-time ES intraday market states with 20 features and a strict
chronological split. Door 01 measures whether TabPFN-4 scales with a growing
in-context window without leaking future information — and compares full-context
scaling against a recency-weighted arm, overlapping-bar-safe uncertainty, and
selective prediction.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 107,969 (RTH bars with a valid forward label) |
| Features | 20 numeric |
| Size | 13.154 MB (Parquet, zstd) |
| Positive rate | 0.497 |
| Time range | 2025-11-03 → 2026-12-04 (UTC) |
| Splits | train 74,969 · validation 16,200 · test 16,800 (chronological by session) |

Feature groups (strictly backward-looking at time `t`):

- **Returns & trend:** `ret_1m`, `ret_5m`, `ret_15m`, `ret_30m`, `ret_60m`, `sma_gap_15`, `sma_gap_60`
- **Volatility & range:** `rv_5m`, `rv_15m`, `rv_60m`, `range_pct`, `close_loc`
- **Liquidity:** `log_volume`, `volume_z_60`
- **Cross-asset context:** `vix_level`, `vix_chg_15m`, `vix_chg_60m`, `spx_basis_pct`
- **Clock:** `minute_et`, `dow`

**Target:** `target = 1` if the ES close 15 bars ahead is greater than the
current close, else `0`. Label caveat: the 15-bar forward close is computed
per session date before the RTH filter is applied, so rows in the last
15 RTH minutes carry post-RTH labels (2,910 train / 630 validation / 660 test
rows, 3.93% of test) instead of being dropped. All reported metrics include
those rows; no clean-RTH rerun was done before the deadline.

Missing values are preserved as `NaN` (no imputation for TabPFN-4; the logistic
baseline uses a fit-on-train-only median imputer). Provenance, missingness and
checksums are documented in [`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

## Method

**Execution modes (`src/benchmark_scaling.py`):**

- **`--live` (committed results):** real TabPFN-4 inference through
  `tabpfn-client >= 0.11.2` with `TabPFNClassifier(model_path="v4_default",
  random_state=20261216)`. Authentication loads the repo-root `.env` via
  `python-dotenv` and reads `TABPFN_TOKEN` (fallback `TABPFN_API_KEY`), then
  calls `tabpfn_client.set_access_token(...)`; credentials are never logged.
  Missing client/credential exits with code 2; there is no silent fallback.
  Every API call is priced first with `tabpfn_client.estimate_cost` (free).
  Live probabilities and per-call timing are cached in
  `results/live_cache.npz` / `results/live_cache_meta.json`, so a rerun from the
  committed cache makes **0 new API calls** (delete the two cache files to
  force a fresh live API run). This live run used **11 calls, 207,033 estimated
  credits** (cap 250,000). Documented API time is **71.131 s** (sum of
  fit + predict seconds over the 11 calls in `results/live_cache_meta.json`);
  local baselines and post-processing are not included in that figure.
  Note: `--live` requires a credential even when reusing the committed
  cache (the client is built before the cache is read); a fresh run without
  cache costs an estimated 207,033 credits.
- **`--offline-demo` (default CLI mode, seeded, ~7–8 s; committed results use `--live`):** CPU-only benchmark on the
  real repo-defined splits with an explicitly labelled sklearn
  `HistGradientBoostingClassifier` surrogate for the TabPFN-4 arm plus the
  same HistGB and Logistic Regression baselines. If a live `results/metrics.json`
  already exists, the offline check writes `results/metrics_offline_demo.json`
  instead of overwriting live results or charts.

**Embargoed context scaling:**

1. The repo-defined chronological 70/15/15 session `split` column is used
   unchanged: train = 74,969 rows, validation = 16,200, test = 16,800.
   Validation was used for exactly one selection: the recency half-life
   (4 live calls — unweighted plus half-lives 10/30/90 sessions, chosen by
   validation Brier). Test was evaluated once and never used for selection;
   model hyperparameters are otherwise fixed.
2. **Temporal embargo:** the final train session before validation
   (2026-08-06, 390 rows) and any train row within 15 minutes (= the 15-bar
   label horizon) before the first validation timestamp are removed →
   **74,579 eligible train rows**.
3. Context sizes `2k, 5k, 10k, 25k, 50k, full` use the **k most recent eligible
   train rows in chronological order** (no shuffle); "full" is the 74,579
   eligible rows. Each TabPFN-4 fit is tested once on all 16,800 test rows.
4. **High-volatility / gamma-stress regime proxy (fit on eligible train only):**
   top quartile of a train-standardised composite z-score of `vix_level`,
   `rv_60m` and `range_pct` (missing VIX median-imputed from train); threshold
   `1.396` score units. Applied unchanged to test, where **5,608 of 16,800 rows
   (33.4%)** fall in the high-vol stress slice. This is a feature proxy, not a
   raw dealer-gamma feed.
5. **Recency-weighted arm (killer feature):** on the full 74,579-row eligible
   context, sample weights use exponential session-age decay
   `w_i ∝ 0.5 ** (age_sessions_i / half_life_sessions)` normalised to mean 1,
   where `age_sessions` counts NY sessions after the row's session (0 = most
   recent eligible session). Half-life candidates `{10, 30, 90}` sessions were
   compared on **validation Brier only** against an unweighted full-context
   baseline; the lowest validation Brier is selected (90 sessions).
6. **Session-cluster bootstrap:** 1,000 nonparametric replicates over the
   **44 test sessions** (America/New_York date derived from `ts_utc`),
   identical draws across models for paired deltas, percentile 95% CIs for
   ROC-AUC, PR-AUC, Brier and BSS. This accounts for the 14/15-bar target
   overlap.
7. **Disjoint `step=15` sensitivity check:** first bar of each NY session plus
   every 15th bar within the session → **1,120 test rows across 44 sessions**
   with non-overlapping 15-bar labels; re-evaluates ranking, calibration and
   Brier.
8. **Selective prediction:** keep rows with `|p - 0.5| >= tau` for
   `tau ∈ {0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30}`; report
   coverage, directional accuracy (`1[p > 0.5]`), Brier and ECE on retained
   rows.
9. **Metrics:** ROC-AUC, PR-AUC, Brier, Brier Skill Score (vs the context's
   climatology prevalence), Log-Loss, ECE (10 quantile bins) and latency.
   In live mode `inference_latency_ms.p50/p99` is the wall-clock of the single
   full-test API predict call (includes network); repeated single-row probes
   were skipped to avoid extra quota.

## Results

> **Live TabPFN-4 mode** (`execution_mode: "live"`, `meta.live_tabpfn_used:
> true`, `tabpfn_arm_id: "tabpfn4_live"`, backend
> `tabpfn_client:v4_default`). All numbers below come from the held-out
> chronological test
> split (16,800 rows) and are stored in [`results/metrics.json`](results/metrics.json).
> Offline-demo surrogate numbers are kept separately in
> [`results/metrics_offline_demo.json`](results/metrics_offline_demo.json) for
> mode verification and are not mixed with live results.

### Full embargoed context (74,579 eligible train rows) — held-out chronological test split (repo-defined 70/15/15 session split)

| Arm | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 · live API (`v4_default`)** | **0.5294** | **0.5013** | **0.2501** | **+0.0000** | **0.6933** | 0.0242 | 4,738 (full test predict) |
| HistGradientBoosting baseline | 0.5045 | 0.4933 | 0.2530 | -0.0115 | 0.6992 | 0.0466 | local CPU |
| Logistic Regression baseline | 0.5053 | 0.4894 | 0.2509 | -0.0034 | 0.6950 | **0.0241** | local CPU |

Live TabPFN-4 has the best ROC-AUC, PR-AUC, Brier and Log-Loss among the three
arms on the full context. Logistic Regression is marginally better on ECE
(0.0241 vs 0.0242, a 0.0001 difference); overall BSS is essentially zero
(+0.000016), so this is a calibration / scaling benchmark with weak
directional signal — not a claim of tradable edge.

### Embargoed context scaling — live TabPFN-4 (`--live`, 6 fits + test predict)

| Context | Rows | ROC-AUC | PR-AUC | Brier | BSS | ECE | High-vol PR-AUC | High-vol Brier | High-vol BSS | High-vol ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 2,000 | 0.4979 | 0.4899 | 0.2810 | -0.0734 | 0.1496 | 0.4848 | 0.2725 | -0.0870 | 0.1306 |
| 5k | 5,000 | 0.5041 | 0.4923 | 0.2551 | -0.0160 | 0.0560 | 0.4788 | 0.2555 | -0.0214 | 0.0707 |
| 10k (classic limit) | 10,000 | 0.5060 | 0.4960 | 0.2544 | -0.0173 | 0.0585 | 0.4707 | 0.2573 | -0.0310 | 0.0945 |
| 25k | 25,000 | 0.5019 | 0.4838 | 0.2531 | -0.0112 | 0.0410 | 0.4741 | 0.2570 | -0.0221 | 0.0732 |
| 50k | 50,000 | 0.5101 | 0.4925 | 0.2527 | -0.0100 | 0.0438 | 0.4738 | 0.2584 | -0.0337 | 0.0743 |
| **full** | **74,579** | **0.5294** | **0.5013** | **0.2501** | **+0.0000** | **0.0242** | **0.4755** | **0.2525** | **-0.0109** | **0.0464** |

Live scaling lifts overall PR-AUC from 0.4960 (10k) to 0.5013 (full), Brier
from 0.2544 to 0.2501, BSS from -0.0173 to +0.0000 and ECE from 0.0585 to
0.0242. The curve is noisy between 10k and 50k (25k PR-AUC 0.4838 dips below
10k), and the high-volatility gain is much smaller than in the offline
surrogate: high-vol PR-AUC rises 0.4707 → 0.4755 (+0.0048) and high-vol ECE
falls 0.0945 → 0.0464, but HistGradientBoosting still has higher high-vol
ranking (PR-AUC 0.4967, ROC-AUC 0.5076) while TabPFN-4 is better calibrated
in that slice (high-vol Brier 0.2525 vs 0.2551; BSS -0.0109 vs -0.0211; ECE
0.0464 vs 0.0662).

### Session-cluster bootstrap (1,000 replicates over 44 test sessions)

| Series | ROC-AUC [95% CI] | PR-AUC [95% CI] | Brier [95% CI] | BSS [95% CI] |
| --- | --- | --- | --- | --- |
| TabPFN-4 live · 10k | 0.5060 [0.4746, 0.5370] | 0.4960 [0.4531, 0.5393] | 0.2544 [0.2506, 0.2581] | -0.0173 [-0.0319, -0.0025] |
| **TabPFN-4 live · full** | **0.5294 [0.5035, 0.5558]** | **0.5013 [0.4639, 0.5370]** | **0.2501 [0.2483, 0.2520]** | **+0.0000 [-0.0074, +0.0069]** |
| HistGradientBoosting · full | 0.5045 [0.4823, 0.5281] | 0.4933 [0.4593, 0.5261] | 0.2530 [0.2504, 0.2559] | -0.0115 [-0.0231, -0.0011] |
| Logistic Regression · full | 0.5053 [0.4811, 0.5272] | 0.4894 [0.4510, 0.5244] | 0.2509 [0.2497, 0.2523] | -0.0034 [-0.0087, +0.0014] |
| TabPFN-4 live + recency · full | 0.5292 [0.5029, 0.5564] | 0.5013 [0.4627, 0.5398] | 0.2502 [0.2482, 0.2524] | -0.0006 [-0.0089, +0.0073] |

Paired bootstrap deltas (same resampled sessions):

- **full − 10k (TabPFN-4 live):** BSS **+0.0173** [0.0025, 0.0312] and Brier
  **-0.00435** [-0.00782, -0.00064] are clearly positive (CIs exclude 0);
  PR-AUC +0.00524 [-0.02871, +0.03774] and ROC-AUC +0.02337 [-0.01608,
  +0.06519] have CIs that include 0 due to wide session-level uncertainty.
- **TabPFN-4 full − HistGradientBoosting full:** Brier **-0.00289** [-0.00528,
  -0.00061] and BSS **+0.01156** [+0.00243, +0.02110] favour TabPFN-4;
  PR-AUC +0.00795 [-0.01467, +0.03042] and ROC-AUC +0.02493 [-0.00094,
  +0.04985] include 0.
- **recency full − unweighted full:** PR-AUC -0.00003 [-0.00440, +0.00429],
  Brier +0.00016 [-0.00020, +0.00054], BSS -0.00066 [-0.00215, +0.00081] —
  all CIs include 0; the recency arm is statistically indistinguishable from
  unweighted full context.

### Killer feature — recency-weighted full-context arm (validation-selected)

Validation selection (Brier only; test untouched):

| Candidate arm on full 74,579 rows | Half-life (sessions) | Validation Brier | Validation PR-AUC | Validation ECE | Selected |
| --- | ---: | ---: | ---: | ---: | --- |
| Unweighted full (reference) | — | 0.249361 | 0.49725 | 0.02440 | — |
| Recency-weighted | 10 | 0.250618 | 0.48926 | 0.03103 | no |
| Recency-weighted | 30 | 0.249565 | 0.49907 | 0.02361 | no |
| Recency-weighted | **90** | **0.249320** | 0.49890 | **0.02318** | **yes** |

Test results for the selected 90-session half-life arm (weights: 195 train
sessions, min 0.4314, max 1.9222, mean 1, effective sample size 63,179.2 of
74,579 rows):

| Arm | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 live · full (unweighted) | **0.5294** | **0.5013** | **0.2501** | **+0.0000** | **0.6933** | 0.0242 |
| TabPFN-4 live · full + recency (HL 90) | 0.5292 | 0.5013 | 0.2502 | -0.0006 | 0.6937 | **0.0234** |
| Δ (recency − unweighted) | -0.00017 | -0.00003 | +0.00016 | -0.00066 | +0.00036 | -0.00075 |

In the high-volatility slice the recency arm gives PR-AUC 0.4754, BSS -0.0116,
Brier 0.2527 and ECE **0.0425** vs unweighted full 0.4755 / -0.0109 / 0.2525 /
0.0464 (ECE improvement -0.0039). Relative to 10k truncation the recency arm
improves PR-AUC +0.0052, Brier -0.0042, BSS +0.0167 and ECE -0.0350, but
unweighted full context already achieves that. **Honest result:** recency
weighting was selected on a tiny validation Brier edge (0.000041) that did not
transfer to test Brier/PR-AUC/BSS; it is not promoted under the Brier gate.

### Disjoint `step=15` sensitivity check (1,120 rows, 44 sessions)

| Context · arm | ROC-AUC | PR-AUC | Brier | BSS | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10k · TabPFN-4 live | 0.5188 | 0.4898 | 0.2542 | -0.0164 | 0.0539 |
| **full · TabPFN-4 live** | **0.5293** | **0.5079** | **0.2496** | **+0.0021** | 0.0386 |
| full · HistGradientBoosting | 0.4916 | 0.4816 | 0.2536 | -0.0139 | 0.0633 |
| full · Logistic Regression | 0.4956 | 0.4814 | 0.2513 | -0.0048 | 0.0412 |
| full · TabPFN-4 live + recency | 0.5268 | 0.5061 | 0.2501 | -0.0001 | **0.0380** |

The disjoint rows reproduce the full-test direction: full-context TabPFN-4
has higher PR-AUC/BSS and lower Brier than 10k and both baselines. With only
1,120 rows the differences are noisy and ECE is higher on every arm.

### Selective prediction (|p − 0.5| ≥ τ)

| τ | Full: coverage | Full: dir. acc. | Full: Brier | Full: ECE | 10k: coverage | 10k: dir. acc. | 10k: Brier | 10k: ECE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100.0% | 52.13% | 0.2501 | 0.0242 | 100.0% | 49.99% | 0.2544 | 0.0585 |
| 0.02 | 54.29% | **52.99%** | 0.2502 | 0.0386 | 76.32% | 49.92% | 0.2557 | 0.0704 |
| 0.05 | 15.74% | 51.46% | 0.2546 | 0.0806 | 43.77% | 49.18% | 0.2593 | 0.0905 |
| 0.10 | 1.80% | 52.32% | 0.2605 | 0.1298 | 10.40% | 52.35% | 0.2639 | 0.1118 |
| 0.20 | 0.06% (n=10) | 60.00% | 0.2627 | 0.4507 | 0.82% | 53.28% | 0.3097 | 0.2455 |

Full curves for all arms and thresholds are in `results/metrics.json`. The
confidence filter is **not** a monotonic accuracy booster: at τ=0.02 full
accuracy rises from 52.13% to 52.99% while Brier/ECE worsen, at τ=0.05 accuracy
drops to 51.46%, and high-τ cells are tiny and unstable (n=10 at τ=0.20 with
ECE 0.45).

### Charts

![Live TabPFN-4 context scaling — PR-AUC and BSS vs context size](results/scaling_auc_vs_rows.png)

[Interactive HTML: scaling_auc_vs_rows.html](results/scaling_auc_vs_rows.html)

![Live TabPFN-4 high-vol tail calibration — reliability diagram, 10k vs full context](results/tail_calibration_reliability.png)

[Interactive HTML: tail_calibration_reliability.html](results/tail_calibration_reliability.html)

### Runtime & hardware (live API, per context)

Single measured call per context (cold context upload, includes network);
predict is one full-test batch of 16,800 rows, so the ms figure is batch
wall-clock, not per-row serving latency. Source:
`results/live_cache_meta.json` / `metrics.json` `live_api.calls`.

| Context | Rows | Fit (s) | Predict (s) | Full-test batch predict (ms) | Est. credits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2k | 2,000 | 0.982 | 1.801 | 1,801 | 12,000 |
| 5k | 5,000 | 0.958 | 1.842 | 1,842 | 12,000 |
| 10k | 10,000 | 2.127 | 2.284 | 2,284 | 12,000 |
| 25k | 25,000 | 2.535 | 2.581 | 2,581 | 12,000 |
| 50k | 50,000 | 3.559 | 4.782 | 4,782 | 15,825 |
| full | 74,579 | 3.966 | 4.738 | 4,738 | 24,020 |

Plus 5 recency calls (4 validation + 1 test): 11 API calls total,
207,033 estimated credits, 71.131 s documented API fit + predict time.
Hardware: TabPFN-4 ran on the hosted API (`tabpfn-client`,
`model_path=v4_default`); provider hardware is not disclosed. Local
baselines (HistGradientBoosting, Logistic Regression) ran on a local CPU;
exact CPU/RAM/OS were not recorded in the artifacts.

## Decision rule

- **Serve the full embargoed context (74,579 rows) with unweighted live
  TabPFN-4.** It has the best overall PR-AUC/Brier/Log-Loss/ROC-AUC, and its
  Brier/BSS gains over 10k have paired session-bootstrap CIs excluding zero.
- **Do not promote the recency-weighted arm under the Brier gate.** The
  validation Brier gain (0.000041) did not replicate on test (Brier +0.00016,
  PR-AUC -0.00003, every paired CI spans 0). It may be worth revisiting only
  if high-vol ECE (0.0425 vs 0.0464) is the sole objective.
- **Reject 10k–50k contexts for high-vol stress usage** without recalibration:
  full context has the lowest high-vol ECE (0.0464) and Brier (0.2525) of the
  TabPFN-4 contexts; high-vol ranking gain over 10k is small, and HistGB still
  ranks the slice better (PR-AUC 0.4967) with worse calibration.
- **Do not deploy a confidence filter / selective strategy from this test
  window:** accuracy does not increase monotonically with τ and high-τ
  estimates are based on very few rows.
- **No trading claim:** full-context BSS is +0.000016 (95% CI -0.0074 to
  +0.0069), so the model must not be promoted on this benchmark alone.

## Failure modes & limitations

- **Weak signal:** full-context live ROC-AUC is 0.529 (CI 0.504–0.556) and
  BSS is ~0; the direction target is noisy and calibration-focused.
- **High-vol ranking caveat:** in the high-vol slice HistGradientBoosting has
  higher PR-AUC/ROC-AUC (0.4967/0.5076 vs live TabPFN-4 0.4755/0.5010), while
  live TabPFN-4 has clearly better Brier/BSS/ECE. Do not describe TabPFN-4 as
  best on every high-vol ranking metric.
- **Recency weighting is neutral on test:** selected half-life 90 sessions
  (effective sample size 63,179 of 74,579); validation gain was 0.000041
  Brier and test Brier/PR/BSS deltas were null within paired bootstrap CIs.
- **Selective prediction failed to show a monotonic edge:** accuracy is flat
  or worse beyond τ=0.02 and thin high-τ bins (n=10 at τ=0.20) are unreliable.
- **Single test window & overlapping labels:** test is 44 sessions
  (2026-10-06 → 2026-12-04); consecutive 15-bar labels overlap 14/15 bars.
  Cluster bootstrap (1,000 replicates) and the disjoint step=15 check (1,120
  rows) mitigate but do not remove regime uncertainty.
- **High-vol proxy, not dealer gamma:** VIX level, 60m realised vol and RTH
  range are a feature proxy; missing VIX is median-imputed from train.
- **Live latency is a single full-test API wall-clock** (4,738 ms including
  download/upload and network for full context), not per-row inference; p50=p99
  because repeat probes were skipped to protect API quota. Local baseline
  latencies are not directly comparable.
- **Cold-context uploads:** the measured live latencies include cold context
  uploads on every call. In production serving, these transfer costs can be
  removed by using `fit_mode="fit_with_cache"` (not used in this benchmark).
- **Live API dependency & quota:** `--live` needs `tabpfn-client>=0.11.2`
  (Python >= 3.10) and a hosted credential; this run used 207,033 estimated
  credits across 11 calls. Committed predictions are cached in
  `results/live_cache.npz`; delete cache files to force a fresh live API run.
- **Offline surrogate is not live TabPFN-4:** `results/metrics_offline_demo.json`
  is retained only for mode checking and must not be quoted as live numbers.
  `--offline-demo` needs no token but yields different numbers (full-context
  ROC-AUC 0.517087 offline vs 0.529406 live); `--live` needs a credential
  even with the committed cache, and a fresh cache-free run costs an
  estimated 207,033 credits.
- **No test-set tuning:** hyperparameters fixed; validation used only for
  recency half-life selection; test evaluated once.

## Protocol

1. Use only the repo-defined `split` column. Never train or tune on `validation` + `test` together.
2. No look-ahead: features at row `t` use data at or before `t` only. Do not add future bars, labels or derived leakage.
3. Handle missing values with TabPFN-4's native NaN support or a fit-on-train-only pipeline.
4. Report ROC-AUC, PR-AUC, log loss, Brier, Brier Skill Score, ECE and reliability; include naive and strong baselines on the same split.
5. Render charts with `render_kc_chart(...)` from [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md); commit 2× Retina PNGs plus interactive HTML under `results/`.

## Setup

Run from the repository root (`.venv` on Python 3.12 / uv):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# requirements include: numpy, pandas, pyarrow, scikit-learn, lightgbm,
# python-dotenv, tabpfn-client>=0.11.2, tabpfn-rel>=0.0.6, playwright, pillow, pytest
# Re-recording the demo video uses the shared neural voice helper
# shared/tts_voice.py (kokoro-onnx, voice af_heart, speed 1.1), ffmpeg/ffprobe
# and Playwright Chrome/Chromium; the Kokoro model files download once (~350 MB)
# and are SHA-256 verified. No API calls and no credentials are needed.

# Create .env (ignored by git) with your own hosted TabPFN-4 credentials:
#   TABPFN_TOKEN=your_token_here
#   TABPFN_API_KEY=your_token_here
#   TABPFN_MODEL_PATH=v4_default

.venv/bin/python shared/security_scan.py --all   # OK — 0 findings (.env is skipped)
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into [`src/`](src/__init__.py).

## Reproduce

From the repository root:

```bash
# Live TabPFN-4 run (uses .env credential; reuses results/live_cache.npz if present):
.venv/bin/python door-01-go-big-tabpfn4/src/benchmark_scaling.py --live
.venv/bin/python door-01-go-big-tabpfn4/src/plot_scaling.py          # live charts from results/metrics.json

# Offline-demo check (seeded sklearn surrogate, ~7 s; preserves live metrics.json):
.venv/bin/python door-01-go-big-tabpfn4/src/benchmark_scaling.py --offline-demo
# -> writes results/metrics_offline_demo.json when results/metrics.json is live

# Re-record the demo video from committed live metrics + charts (local neural
# Kokoro voice af_heart, speed 1.1; ffmpeg/ffprobe, Playwright Chrome/Chromium):
.venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py
# optional: keep deck.html, scene PNGs/WAVs, voice_track.wav and timeline.json outside the repo:
.venv/bin/python door-01-go-big-tabpfn4/src/record_demo_video.py --work-dir /tmp/door01-video-work

# Tests (24 tests, no real API calls) + security gate:
.venv/bin/python -m pytest door-01-go-big-tabpfn4/tests -q
.venv/bin/python shared/security_scan.py --all
```

`src/record_demo_video.py` fails closed if `results/metrics.json` is not the
committed live TabPFN-4 run, if headline numbers or narration drift from
`VIDEO_SCRIPT.md`, or if required tools are missing; it also refuses narration
above the 240-second hard cap. Output is written to a temporary sibling and
replaces `results/demo_video.mp4` only after a successful encode and ffprobe
check. Use `--speed`, `--voice`, `--model-dir`, `--out` and `--work-dir` to
override defaults. Voice synthesis and the recording pipeline live in the shared
helpers [`../shared/tts_voice.py`](../shared/tts_voice.py) and
[`../shared/demo_video.py`](../shared/demo_video.py), used by all seven verified
doors' `record_demo_video.py` scripts; only the deck HTML and scene narration
stay door-specific.

To force a fresh live API run, delete `results/live_cache.npz` and
`results/live_cache_meta.json` before `--live` (estimated 207,033 credits).

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a 2× Retina PNG (1400×820 px) plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

Charts committed in `results/` (all 1400×820 px, 2× Retina, deterministic given `results/metrics.json`; titles carry the **live TabPFN-4** label):

| File | Content |
| --- | --- |
| `results/scaling_auc_vs_rows.png` / `.html` | Dual-axis PR-AUC (left) & BSS (right) vs context size, live TabPFN-4 cyan vs HistGB baseline red, gold dashed 10k subsample markLine; takeaway also states the recency-weighting result |
| `results/tail_calibration_reliability.png` / `.html` | Reliability diagram in the high-vol stress slice: live full context cyan vs 10k subsample red vs perfect calibration gold |

## Submission layout

```text
door-01-go-big-tabpfn4/
├── README.md              # brief, method, live + offline results, decision rule, limitations
├── pyproject.toml         # door package metadata (includes tabpfn-client live extra)
├── src/
│   ├── __init__.py
│   ├── benchmark_scaling.py   # CLI + orchestration (--live / --offline-demo); re-exports all helpers
│   ├── live_client.py         # live tabpfn-client auth/runner, prediction cache, model-arm factories
│   ├── metrics_stats.py       # metrics, calibration, bootstrap, step-15, selective, recency, latency
│   ├── dataset_prep.py        # dataset loading, embargo, context sampling, regime proxy
│   ├── plot_scaling.py        # KC Terminal ECharts from results/metrics.json
│   └── record_demo_video.py   # reproducible demo video recorder (shared Kokoro voice af_heart speed 1.1, Playwright + ffmpeg)
├── tests/
│   ├── conftest.py
│   └── test_scaling.py    # 24 tests: embargo, metrics, recency, bootstrap, live mock/auth, CLI, charts, video script
├── data/.gitkeep          # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json       # LIVE TabPFN-4 run: per-context metrics, recency, bootstrap, step-15, selective
│   ├── metrics_offline_demo.json  # offline-demo check (seeded surrogate, not live)
│   ├── live_cache.npz     # cached live test/validation probabilities (no secrets)
│   ├── live_cache_meta.json       # per-call fit/predict timing + estimated credits (no secrets)
│   ├── scaling_auc_vs_rows.png / .html
│   ├── tail_calibration_reliability.png / .html
│   ├── demo_video.mp4      # recorded demo video: 178.4 s, 1920×1080, H.264/AAC voice-over
│   └── .gitkeep
└── VIDEO_SCRIPT.md        # ~3-minute demo script with exact live numbers
```

Checklist before opening a pull request:

- [x] Reproducible code in `src/` with fixed seeds and documented runtime
- [x] Metrics only from the repo-defined `split`; validation used only for recency half-life; test evaluated once
- [x] Baselines (HistGradientBoosting + Logistic Regression) and proper scoring rules (Brier, BSS, log loss, ECE) reported
- [x] Live TabPFN-4 API run completed (`live_tabpfn_used: true`, 11 calls, 207,033 estimated credits)
- [x] Session-cluster bootstrap (1,000 reps, 44 sessions), disjoint step=15 check, selective prediction, recency-weighting arm
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [x] `VIDEO_SCRIPT.md` finalized and consistent with live `results/metrics.json`
- [x] Demo video recorded from `VIDEO_SCRIPT.md` (`results/demo_video.mp4`: 178.4 s, 1920×1080, H.264/AAC voice-over)
- [x] Demo video reproducible via `src/record_demo_video.py` from committed live metrics and charts (no credentials/API calls)
- [x] `python3 shared/security_scan.py --all` prints `OK — 0 findings`
- [x] No raw caches, credentials, tokens or absolute local paths committed (`.env` ignored)

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — ~3-minute demo script at natural
narration pace (hook, dataset, embargo, live scaling chart, tail calibration,
bootstrap/recency honesty, decision rule) with the exact live numbers from
`results/metrics.json`.

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 178.4 s
(under the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 9.0 MB. Scene starts: ≈0:00 title, 0:10 dataset, 0:32 method,
1:05 chart 1, 1:58 chart 2, 2:45 decision rule. The six scenes follow the script voice-over and use only
the committed live metrics and KC Terminal Card charts. Generated by
[`src/record_demo_video.py`](src/record_demo_video.py) (shared local neural
Kokoro voice `af_heart` from [`../shared/tts_voice.py`](../shared/tts_voice.py),
speed 1.1, shared timeline/encoding helpers from `../shared/demo_video.py`;
`--speed`, `--voice`, `--model-dir` and `--work-dir` override defaults or keep
the deck, frames, clips, timeline and transcript for inspection). Narration
passes through pronunciation normalization before synthesis (e.g. `PR-AUC` →
`P R A U C`, `ROC-AUC` → `R O C A U C`, `HistGB` → `Hist G B`, `TabPFN` →
`Tab P F N`, `Brier` → `Bryer`, `recency` → `reesency`), and when `hex` is on
PATH the generator runs an optional `hex transcribe` check on the final video
(`--no-hex-check` skips it).

**Status note:** Submission ready and verified in **live TabPFN-4** mode
(24 tests passing, security scan 0 findings for this door, charts 1400×820 px).
The offline-demo path remains reproducible in ~7 s and writes
`results/metrics_offline_demo.json` without clobbering live artifacts.

## Demo video on YouTube

**Watch:** [Door 01 — Go Big with TabPFN-4](https://youtu.be/5ZQ0v_eOAts) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
