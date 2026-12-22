# Door 01 — Go Big with TabPFN-4 (Binance Vision rebuild)

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 01 of 8 · Status: **INTERIM · live cache partial (7/8) · PENDING: BTC 1M (v3.5) · BASELINES ONLY: BTC 500k, BTC 1M, ETH 1M · charged-no-cache: 2 · live_tabpfn_used=false** · Deadline: **2026-12-22 23:59 CET**

| Property | Value |
| --- | --- |
| Dataset | Binance Vision Spot monthly 1m klines, BTCUSDT + ETHUSDT, 2024-01 → 2026-11 (`results/data_manifest.json`; public URLs in `run.sh`) |
| Licence | Binance Vision data: CC BY-NC-SA 4.0; attribution: Binance Vision; derived artefacts keep CC BY-NC-SA 4.0; no Binance endorsement or logo; non-commercial |
| Task | Binary classification: `y = 1[close(t+15) > close(t)]` on the symbol's continuous 1-minute grid |
| Features | 24 point-in-time features (ret/rv/range windows, close_loc, log volume/quote/trades, volume_z_60, taker ratios/imbalance, tod/dow sin/cos); no retail indicators (no RSI/SMA) |
| Splits | Chronological 70/15/15 per symbol: train 1,073,410 · validation 230,004 · test 230,021; 15-bar embargo at both boundaries; 120-bar warm-up purge; 15-bar tail purge |
| Live setup | Hosted `tabpfn-client`; TabPFN-4 `v4_default`, `n_estimators=4`; TabPFN-3.5 `v3.5_default` at 1M if offered; 7 of 8 rung probability sets cached in `results/live_cache.npz`; a cache-only rerun makes 0 new TabPFN API calls because the 1 pending fit(s) are not attempted, not because all probabilities are cached (cache status: partial, 7/8 keys). Charged but not cached: BTCUSDT/v3.5/1M (1,492,413 credits, ProcessKilledBeforeCacheWrite); BTCUSDT/v3.5/250k (234,141 credits, DetachedProcessExitedBeforeCacheWrite;HTTP429OnRetry) |
| BTCUSDT rows | 1,533,435 post-embargo analysed rows (1,533,465 after warm-up/tail removal and before embargo; 1,533,600 raw downloaded, 0 duplicates removed, 0 missing minutes, 35 SHA-256-verified monthly zips, 23 in microsecond format) |
| ETHUSDT rows | 1,533,435 post-embargo analysed rows (1,533,465 after warm-up/tail removal and before embargo; 1,533,600 raw downloaded, 0 duplicates removed, 0 missing minutes, 35 SHA-256-verified monthly zips, 23 in microsecond format) |
| Hardware | Apple M3 Max · 14 cores · 36.0 GB RAM · Python 3.12.12 |

> **Binance Vision attribution:** Data source: Binance Vision Spot monthly klines (`data.binance.vision`), licence CC BY-NC-SA 4.0. No endorsement by Binance. Derived artefacts carry the same licence and are non-commercial. Public URLs, SHA-256 hashes, row counts, gap report and licence are in [`results/data_manifest.json`](results/data_manifest.json).

## What we built

- **Data pipeline** (`src/binance_data.py`, `src/features.py`): downloads 35 monthly zips per symbol (2024-01 → 2026-11) plus their `.CHECKSUM` sidecars, verifies SHA-256, converts 2025+ microsecond timestamps to milliseconds, deduplicates on `open_time`, reports minute gaps, and builds the 24 point-in-time features on a continuous 1-minute UTC grid. Raw zips and processed parquet stay local; the public URLs and hashes are committed in `results/data_manifest.json`.
- **Strict protocol**: warm-up (first 120 bars) and tail (last 15 bars) purge, then chronological 70/15/15 split and a 15-bar embargo at both split boundaries (`train→validation` and `validation→test`). No test-set tuning. Boundary checks are stored per symbol in `metrics.json` (`leakage_checks`).
- **Context ladder**: BTCUSDT 10k / 50k / 100k / 250k / 500k / 1M / full; ETHUSDT 100k / 1M / full. Each rung is the most recent eligible train rows in chronological order (no shuffle). TabPFN-4 uses `model_path="v4_default"` and `n_estimators=4`; TabPFN-3.5 `v3.5_default` at 1M is included when `list_available_models` offers it.
- **Credit guard** (`src/credit_guard.py`): preflight calls `get_api_usage`, `list_available_models` and `estimate_cost` for every planned fit before any live fit; the run aborts loudly when the full-context quote or total quote exceeds the safe cap or remaining balance; it reserves before each call, reconciles against the actual usage delta after it, counts retries, and never truncates rows or changes `n_estimators`.
- **Metrics** (`src/metrics.py`): accuracy, ROC-AUC, PR-AUC, Brier, BSS, log-loss, ECE10, runtime fit/predict, hardware, credits per rung; 1,000-replicate paired UTC-day block bootstrap; disjoint step=15 test subset.
- **Baselines** (`src/baselines.py`): HistGradientBoosting, Logistic Regression (median imputer + scaler) and climatology (context positive rate) on every rung. NaN values stay NaN (no imputation for trees/TabPFN).
- **Archive**: the old ES-based Door 01 results, charts, code and docs are archived unchanged under [`archive/es-2026-12/`](archive/es-2026-12/README.md). The old parquet was not moved and remains at `shared/datasets/door01_go_big.parquet`; the rebuild does not use it.

## Features (24, point-in-time)

`ret_1m`, `ret_5m`, `ret_15m`, `ret_30m`, `ret_60m`, `ret_120m`, `rv_5m`, `rv_15m`, `rv_60m`, `range_pct`, `range_15m`, `close_loc`, `log_volume`, `log_quote_volume`, `log_trades`, `volume_z_60`, `taker_buy_ratio`, `taker_buy_ratio_15m`, `taker_imbalance`, `taker_imbalance_15m`, `tod_sin`, `tod_cos`, `dow_sin`, `dow_cos`

## Results — BTCUSDT

### TabPFN-4 context ladder (repo-defined chronological test split, 230,021 rows)

| Context | Train rows | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Fit s | Predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 10,000 | 0.5168 | 0.5294 | 0.5178 | 0.2552 | -0.0177 | 0.7048 | 0.0601 | 1.4219 | 17.7928 |
| 50k | 50,000 | 0.5152 | 0.5229 | 0.5107 | 0.2537 | -0.0139 | 0.7012 | 0.0489 | 2.4137 | 19.7570 |
| 100k | 100,000 | 0.5163 | 0.5245 | 0.5113 | 0.2510 | -0.0040 | 0.6954 | 0.0322 | 4.4157 | 21.7128 |
| 250k | 250,000 | 0.5173 | 0.5300 | 0.5177 | 0.2497 | +0.0010 | 0.6926 | 0.0194 | 12.1702 | 37.0888 |
| 500k | 500,000 | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** |
| 1M | 1,000,000 | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** |
| full | 1,073,410 | 0.5206 | 0.5314 | 0.5226 | 0.2492 | +0.0033 | 0.6916 | 0.0096 | 32.5407 | 131.1848 |

### Full-context arm comparison (BTCUSDT)

| Arm | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Credits (est / actual) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 (v4_default, 4 estimators)** | 0.5206 | 0.5314 | 0.5226 | 0.2492 | +0.0033 | 0.6916 | 0.0096 | 2,984,826 / 2,984,826 |
| HistGradientBoosting | 0.5217 | 0.5303 | 0.5191 | 0.2494 | +0.0027 | 0.6919 | 0.0091 | 0 / 0 |
| Logistic Regression | 0.5127 | 0.5210 | 0.5123 | 0.2497 | +0.0012 | 0.6926 | 0.0108 | 0 / 0 |
| Climatology | 0.4930 | n/a | n/a | 0.2500 | +0.0000 | 0.6932 | 0.0088 | 0 / 0 |

> **PENDING live fits:** BTC 1M (v3.5). **PENDING** rows have no cached live prediction yet; the baselines below are complete and not affected.

> **Declared baselines-only live arms:** BTC 500k, BTC 1M, ETH 1M (see the declared scope section below). **BASELINES ONLY** rows show the baselines for that rung instead of a live fit.

**Scaling in one line:** BTCUSDT goes from PR-AUC 0.5178 and BSS -0.0177 at 10,000 rows to PR-AUC 0.5226 and BSS +0.0033 at full context (1,073,410 rows).

### Baseline ladders (BTCUSDT)

**HistGradientBoosting**

| Context | Train rows | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Fit s | Predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 10,000 | 0.5164 | 0.5233 | 0.5120 | 0.2821 | -0.1249 | 0.7801 | 0.1473 | 1.0978 | 0.0781 |
| 50k | 50,000 | 0.5134 | 0.5209 | 0.5086 | 0.2585 | -0.0332 | 0.7122 | 0.0738 | 1.1262 | 0.0587 |
| 100k | 100,000 | 0.5152 | 0.5218 | 0.5105 | 0.2530 | -0.0120 | 0.6996 | 0.0440 | 1.1473 | 0.0543 |
| 250k | 250,000 | 0.5180 | 0.5253 | 0.5156 | 0.2502 | -0.0010 | 0.6937 | 0.0211 | 1.3966 | 0.0537 |
| 500k | 500,000 | 0.5184 | 0.5247 | 0.5150 | 0.2498 | +0.0009 | 0.6927 | 0.0126 | 1.6763 | 0.0573 |
| 1M | 1,000,000 | 0.5226 | 0.5319 | 0.5217 | 0.2492 | +0.0033 | 0.6915 | 0.0081 | 2.1879 | 0.0591 |
| full | 1,073,410 | 0.5217 | 0.5303 | 0.5191 | 0.2494 | +0.0027 | 0.6919 | 0.0091 | 2.3787 | 0.0619 |

**Logistic Regression**

| Context | Train rows | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Fit s | Predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 10,000 | 0.5100 | 0.5205 | 0.5098 | 0.2611 | -0.0412 | 0.7233 | 0.0760 | 0.0267 | 0.0306 |
| 50k | 50,000 | 0.5130 | 0.5202 | 0.5079 | 0.2508 | -0.0023 | 0.6948 | 0.0231 | 0.1164 | 0.0269 |
| 100k | 100,000 | 0.5109 | 0.5157 | 0.5060 | 0.2501 | -0.0000 | 0.6933 | 0.0140 | 0.2325 | 0.0268 |
| 250k | 250,000 | 0.5131 | 0.5186 | 0.5093 | 0.2498 | +0.0006 | 0.6928 | 0.0110 | 0.6196 | 0.0275 |
| 500k | 500,000 | 0.5140 | 0.5202 | 0.5106 | 0.2497 | +0.0011 | 0.6926 | 0.0086 | 1.3599 | 0.0275 |
| 1M | 1,000,000 | 0.5131 | 0.5212 | 0.5123 | 0.2497 | +0.0012 | 0.6926 | 0.0102 | 2.8196 | 0.0281 |
| full | 1,073,410 | 0.5127 | 0.5210 | 0.5123 | 0.2497 | +0.0012 | 0.6926 | 0.0108 | 2.9373 | 0.0275 |

## Results — ETHUSDT (reduced ladder)

**TabPFN-4 (v4_default, 4 estimators)**

| Context | Train rows | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Fit s | Predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100k | 100,000 | 0.5196 | 0.5273 | 0.5176 | 0.2530 | -0.0117 | 0.6997 | 0.0467 | 4.5466 | 27.4850 |
| 1M | 1,000,000 | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** | **BASELINES ONLY** |
| full | 1,073,410 | 0.5278 | 0.5410 | 0.5314 | 0.2488 | +0.0049 | 0.6908 | 0.0114 | 27.4419 | 128.1010 |

**HistGradientBoosting (baseline, all rungs complete)**

| Context | Train rows | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Fit s | Predict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100k | 100,000 | 0.5202 | 0.5289 | 0.5205 | 0.2522 | -0.0087 | 0.6979 | 0.0427 | 1.6328 | 0.0516 |
| 1M | 1,000,000 | 0.5259 | 0.5355 | 0.5251 | 0.2491 | +0.0037 | 0.6914 | 0.0096 | 2.5244 | 0.0766 |
| full | 1,073,410 | 0.5258 | 0.5362 | 0.5266 | 0.2491 | +0.0038 | 0.6914 | 0.0111 | 2.1524 | 0.0600 |

**Full-context arm comparison (ETHUSDT)**

| Arm | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 | Credits (est / actual) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 (v4_default, 4 estimators)** | 0.5278 | 0.5410 | 0.5314 | 0.2488 | +0.0049 | 0.6908 | 0.0114 | 2,984,826 / 2,984,826 |
| HistGradientBoosting | 0.5258 | 0.5362 | 0.5266 | 0.2491 | +0.0038 | 0.6914 | 0.0111 | 0 / 0 |
| Logistic Regression | 0.5205 | 0.5343 | 0.5245 | 0.2494 | +0.0027 | 0.6919 | 0.0140 | 0 / 0 |
| Climatology | 0.4956 | n/a | n/a | 0.2501 | +0.0000 | 0.6933 | 0.0089 | 0 / 0 |

## Paired UTC-day block bootstrap

Paired UTC-day block bootstrap: 1000 replicates over 160 UTC-day blocks (230,021 test rows), percentile 95% CI.

| Comparison | Metric | Delta | 95% CI low | 95% CI high |
| --- | --- | ---: | ---: | ---: |
| full_minus_10k_v4 | accuracy | +0.0039 | -0.0006 | +0.0086 |
| full_minus_10k_v4 | roc_auc | +0.0021 | -0.0029 | +0.0069 |
| full_minus_10k_v4 | pr_auc | +0.0048 | -0.0005 | +0.0105 |
| full_minus_10k_v4 | brier | -0.0060 | -0.0071 | -0.0049 |
| full_minus_10k_v4 | bss | +0.0210 | +0.0171 | +0.0248 |
| full_minus_10k_v4 | log_loss | -0.0133 | -0.0156 | -0.0109 |
| v4_minus_histgb_full | accuracy | -0.0010 | -0.0040 | +0.0019 |
| v4_minus_histgb_full | roc_auc | +0.0011 | -0.0028 | +0.0047 |
| v4_minus_histgb_full | pr_auc | +0.0036 | -0.0003 | +0.0072 |
| v4_minus_histgb_full | brier | -0.0002 | -0.0004 | +0.0001 |
| v4_minus_histgb_full | bss | +0.0006 | -0.0003 | +0.0015 |
| v4_minus_histgb_full | log_loss | -0.0003 | -0.0008 | +0.0002 |
| v4_minus_logreg_full | accuracy | +0.0080 | +0.0040 | +0.0117 |
| v4_minus_logreg_full | roc_auc | +0.0105 | +0.0056 | +0.0150 |
| v4_minus_logreg_full | pr_auc | +0.0104 | +0.0054 | +0.0155 |
| v4_minus_logreg_full | brier | -0.0005 | -0.0008 | -0.0003 |
| v4_minus_logreg_full | bss | +0.0021 | +0.0012 | +0.0031 |
| v4_minus_logreg_full | log_loss | -0.0011 | -0.0015 | -0.0006 |
| v4_minus_climatology_full | accuracy | +0.0276 | +0.0202 | +0.0350 |
| v4_minus_climatology_full | brier | -0.0008 | -0.0012 | -0.0004 |
| v4_minus_climatology_full | bss | +0.0033 | +0.0018 | +0.0048 |
| v4_minus_climatology_full | log_loss | -0.0016 | -0.0024 | -0.0009 |

## Disjoint step=15 check

| Symbol | Step (min) | Disjoint rows | Share of test |
| --- | ---: | ---: | ---: |
| BTCUSDT | 15 | 15,335 | 6.7% |
| ETHUSDT | 15 | 15,335 | 6.7% |

| Symbol | Context | Arm | Disjoint PR-AUC | Disjoint BSS | Disjoint Brier |
| --- | --- | --- | ---: | ---: | ---: |
| BTCUSDT | full | TabPFN-4 (v4_default, 4 estimators) | 0.5137 | +0.0022 | 0.2495 |
| BTCUSDT | full | HistGradientBoosting | 0.5156 | +0.0023 | 0.2495 |
| BTCUSDT | full | Logistic Regression | 0.5032 | +0.0004 | 0.2499 |
| ETHUSDT | full | TabPFN-4 (v4_default, 4 estimators) | 0.5258 | +0.0041 | 0.2491 |
| ETHUSDT | full | HistGradientBoosting | 0.5222 | +0.0029 | 0.2494 |
| ETHUSDT | full | Logistic Regression | 0.5205 | +0.0022 | 0.2496 |

## Pending live fits (PENDING until the cached live run completes)

| Key | Symbol | Context | Arm | Train rows | Test rows | Estimated cost | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| BTCUSDT__v3.5_default__n4__1M | BTCUSDT | 1M | TabPFN-3.5 (v3.5_default, 4 estimators) | 1,000,000 | 230,021 | 1,492,413 | **PENDING** |

Total estimated cost of pending live fits: 1,492,413 credits.

> **Charged but not cached:** `BTCUSDT/v3.5/1M` used 1,492,413 credits (status `charged_no_cache`, error `ProcessKilledBeforeCacheWrite`). No prediction cache exists for this fit. It is a declared PENDING live fit; the daily reset is after the deadline, so it stays **PENDING**. Daily spend on 2026-12-22 UTC is 4,938,790 of 5,000,000 credits.
> **Charged but not cached:** `BTCUSDT/v3.5/250k` used 234,141 credits (status `charged_no_cache`, error `DetachedProcessExitedBeforeCacheWrite;HTTP429OnRetry`). No prediction cache exists for this fit. It is an undeclared salvage attempt outside the declared 8-key live scope, has no cache, and is excluded from every metric; the daily reset is after the deadline, so it cannot be retried. Daily spend on 2026-12-22 UTC is 4,938,790 of 5,000,000 credits.

> **Local 1M attempt:** A local TabPFN-3.5 1M attempt (base weights, checkpoint SHA-256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`, `MAX_NUMBER_OF_SAMPLES=1,000,000`) was proven infeasible on this machine: MPS hit its ~19.7 GiB cap while building even one estimator's 1M cache, and CPU `fit_with_cache` with one estimator did not finish after ~29 minutes (RSS ~18.9 GB, heavy swap). No local 1M probabilities exist; BTCUSDT v3.5 1M stays **PENDING**.

## Declared baselines-only live arms

| Key | Symbol | Context | Arm | Train rows | Test rows | Quote not spent | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| BTCUSDT__v4_default__n4__500k | BTCUSDT | 500k | TabPFN-4 (v4_default, 4 estimators) | 500,000 | 230,021 | 1,064,132 | **BASELINES ONLY** |
| BTCUSDT__v4_default__n4__1M | BTCUSDT | 1M | TabPFN-4 (v4_default, 4 estimators) | 1,000,000 | 230,021 | 2,984,826 | **BASELINES ONLY** |
| ETHUSDT__v4_default__n4__1M | ETHUSDT | 1M | TabPFN-4 (v4_default, 4 estimators) | 1,000,000 | 230,021 | 2,984,826 | **BASELINES ONLY** |

Reason: Corrected Path B' (daily token limit 5,000,000; no Prior Labs increase). Declared live scope: ETHUSDT v4 full (2,984,826), ETHUSDT v4 100k (227,410) and BTCUSDT v3.5 1M (1,492,413) were quoted; ETH full and 100k are cached; BTCUSDT v3.5 1M was charged 1,492,413 credits but the host process was killed before the cache write (status charged_no_cache, ProcessKilledBeforeCacheWrite), so no live probabilities exist and the global 1M local-weights route was tested and proven infeasible (MPS OOM at the ~19.7 GiB cap; CPU fit_with_cache with one estimator did not finish after ~29 min). A separate guarded API v3.5 250k salvage attempt (quote 234,141 credits, within the remaining 295,351 daily credits; not part of the declared 8-key scope) was also charged 234,141 credits but the detached process exited before writing a cache and a direct retry hit HTTP 429 daily limit (trace ID dff687810455460eb12e6314aee0f26a; status charged_no_cache, error DetachedProcessExitedBeforeCacheWrite;HTTP429OnRetry); it has no cache and is excluded from every metric. Daily tokens used 4,938,790 of 5,000,000 on 2026-12-22 UTC (remaining 61,210; resets 2026-12-23 00:00 UTC, after the deadline), monthly used 16,484,219 of 25,000,000. Declared baselines-only: BTCUSDT v4 500k, BTCUSDT v4 1M (duplicates cached BTC v4 full top context) and ETHUSDT v4 1M.

## Live credit ledger

| Fit | Estimated cost | Actual used | Retries | Status |
| --- | ---: | ---: | ---: | --- |
| `BTCUSDT/v4/full` | 2,984,826 | 2,984,826 | 0 | ok |
| `BTCUSDT/v4/10k` | 124,877 | 124,877 | 0 | ok |
| `BTCUSDT/v4/50k` | 166,559 | 166,559 | 0 | ok |
| `BTCUSDT/v4/100k` | 227,410 | 227,410 | 0 | ok |
| `BTCUSDT/v4/250k` | 468,281 | 468,281 | 0 | ok |
| `BTCUSDT/v4/500k` | 1,064,132 | 0 | 2 | failed |
| `ETHUSDT/v4/full` | 2,984,826 | 2,984,826 | 0 | ok |
| `ETHUSDT/v4/100k` | 227,410 | 227,410 | 0 | ok |
| `BTCUSDT/v3.5/1M` | 1,492,413 | 1,492,413 | 0 | charged_no_cache |
| `BTCUSDT/v3.5/250k` | 234,141 | 234,141 | 0 | charged_no_cache |

Ledger totals: spent 8,910,743 credits, reserved 0 credits, cap 16,000,000, daily limit 5,000,000 (2026-12-22 UTC), spent today 4,938,790 credits.

## Preflight, balance and credit guard

| Guard field | Value |
| --- | ---: |
| API credits used | 11,545,429 |
| API credit limit | 25,000,000 |
| API credits remaining | 13,454,571 |
| Committed in this run (ledger) | 3,971,953 |
| Configured cap (cumulative run spend) | 16,000,000 |
| Safe cap (min of cap and remaining + committed) | 16,000,000 |
| Available to spend (min of cap − committed, remaining) | 12,028,047 |
| Total planned quote (full plan) | 15,710,386 |
| Remaining plan quote (uncached, not skipped) | 4,704,649 |
| Daily token limit (resets 00:00 UTC) | 5,000,000 |
| Full-context quote (max) | 2,984,826 |
| TabPFN-3.5 offered by list_available_models | yes |
| Planned live fits | 11 |

| Fit | Model | Train rows | Test rows | Estimators | Estimated cost | Pricing |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `BTCUSDT/v4/full` | v4_default | 1,073,410 | 230,021 | 4 | 2,984,826 | tabpfn_v4_2026_11 |
| `BTCUSDT/v4/10k` | v4_default | 10,000 | 230,021 | 4 | 124,877 | tabpfn_v4_2026_11 |
| `BTCUSDT/v4/50k` | v4_default | 50,000 | 230,021 | 4 | 166,559 | tabpfn_v4_2026_11 |
| `BTCUSDT/v4/100k` | v4_default | 100,000 | 230,021 | 4 | 227,410 | tabpfn_v4_2026_11 |
| `BTCUSDT/v4/250k` | v4_default | 250,000 | 230,021 | 4 | 468,281 | tabpfn_v4_2026_11 |
| `BTCUSDT/v4/500k` | v4_default | 500,000 | 230,021 | 4 | 1,064,132 | tabpfn_v4_2026_11 |
| `BTCUSDT/v4/1M` | v4_default | 1,000,000 | 230,021 | 4 | 2,984,826 | tabpfn_v4_2026_11 |
| `BTCUSDT/v3.5/1M` | v3.5_default | 1,000,000 | 230,021 | 4 | 1,492,413 | quota_v3 |
| `ETHUSDT/v4/full` | v4_default | 1,073,410 | 230,021 | 4 | 2,984,826 | tabpfn_v4_2026_11 |
| `ETHUSDT/v4/100k` | v4_default | 100,000 | 230,021 | 4 | 227,410 | tabpfn_v4_2026_11 |
| `ETHUSDT/v4/1M` | v4_default | 1,000,000 | 230,021 | 4 | 2,984,826 | tabpfn_v4_2026_11 |

The guard aborts loudly before any live fit when the full-context quote exceeds the configured cap or when the total planned quote exceeds the safe cap (the smaller of the configured cap and the remaining API balance). Reservations are taken before each call, reconciled against the actual usage delta after it, and retries are counted.

## Charts (KC Orderflow Terminal, Apache ECharts)

![BTCUSDT context ladder — PR-AUC and BSS vs context size](results/btc_ladder_pr_bss.png)

*Interactive version: [`results/btc_ladder_pr_bss.html`](results/btc_ladder_pr_bss.html) · generated from `results/metrics.json` via `src/plot_results.py`.*

![BTCUSDT full-context reliability diagram (ECE10 decile bins)](results/btc_full_reliability.png)

*Interactive version: [`results/btc_full_reliability.html`](results/btc_full_reliability.html) · generated from `results/metrics.json` via `src/plot_results.py`.*

![BTCUSDT paired UTC-day block bootstrap ΔBSS with 95% CI](results/btc_bootstrap_bss.png)

*Interactive version: [`results/btc_bootstrap_bss.html`](results/btc_bootstrap_bss.html) · generated from `results/metrics.json` via `src/plot_results.py`.*

![ETHUSDT reduced context ladder — PR-AUC and BSS](results/eth_ladder_pr_bss.png)

*Interactive version: [`results/eth_ladder_pr_bss.html`](results/eth_ladder_pr_bss.html) · generated from `results/metrics.json` via `src/plot_results.py`.*

## Optional LSE arm (ES / SPY, RTH label rule)

- **Status:** `skipped_no_key` — LSE_API_KEY (or LSE_KEY) not set; optional arm skipped. No LSE data is committed or published.
- **Credit:** Data: London Strategic Edge. Never pooled with the Binance arm and never called a public dataset.
- **Protocol:** `src/lse.py` fetches ES/SPY 1-minute candles with the user's own `LSE_API_KEY` (X-API-Key header, code-only, in memory); same 24 features; RTH rule: keep 09:30–15:59 America/New_York bars, drop the last 15 bars per session, no cross-session labels; no LSE rows, features, labels, predictions or caches are ever committed; only aggregate metrics/charts are written to `results/lse_results.json`.
- **Run without a key:** `run.sh` passes and marks the arm `skipped_no_key`.

## Reproduce

```bash
cd door-01-go-big-tabpfn4
./run.sh                      # one-command rerun from committed live caches (0 new TabPFN API calls; fresh clone downloads public Binance data once)
./run.sh --refresh            # force re-download + feature rebuild

# Step by step (from the repository root):
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --prepare    # download + SHA-256 verify + features
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --offline    # HistGB / LogReg / climatology
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --preflight  # free: usage + models + cost quotes
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --live       # guarded, cached live fits
.venv/bin/python door-01-go-big-tabpfn4/src/build_metrics.py --assemble   # rebuild metrics.json from caches
.venv/bin/python door-01-go-big-tabpfn4/src/plot_results.py               # KC ECharts charts
.venv/bin/python door-01-go-big-tabpfn4/src/make_readme.py                 # README + platform description
.venv/bin/python -m pytest door-01-go-big-tabpfn4/tests -q                 # tests (no live API calls)
```

Post-reset live completion plan (exact guarded commands): [`POST_RESET.md`](POST_RESET.md).

7 of 8 live rung probability sets are cached in `results/live_cache.npz` + `results/live_cache_meta.json`; a cache-only rerun makes 0 new TabPFN API calls because the 1 pending fit(s) are not attempted. On a fresh clone, `./run.sh` first downloads the public Binance Vision zips once to rebuild the gitignored feature parquet. LSE rows never touch disk.

## Video and platform description

- Video: [`results/demo_video.mp4`](results/demo_video.mp4) · script: [`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md)
- Platform short description: [`PLATFORM_DESCRIPTION.md`](PLATFORM_DESCRIPTION.md)

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
174.2 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 8.5 MB.
Scene starts: ≈0:00 title, 0:07 dataset, 0:43 method & credit guard, 1:24 BTC ladder chart, 1:48 calibration reliability, 2:05 bootstrap & ETH & LSE, 2:39 takeaway. Generated reproducibly by
[`src/record_demo_video.py`](src/record_demo_video.py): narration and deck numbers from
`results/metrics.json`, shared local neural Kokoro voice `af_heart` (speed 1.2) from
`../shared/tts_voice.py`, shared KC Terminal deck and ffmpeg pipeline from
`../shared/demo_video.py`, optional `hex transcribe` check when `hex` is on PATH; no API calls.

## Failure modes and limitations

- **No trading claim.** 15-minute direction on 1-minute crypto bars is close to a coin flip; BSS near zero is an honest result. The benchmark measures context scaling and calibration discipline, not a deployable edge.
- **Overlapping labels.** Consecutive 15-bar labels overlap 14/15 bars; the paired UTC-day block bootstrap and the disjoint step=15 subset address the dependence, but regime uncertainty remains over a single chronological test window.
- **Data licence.** Binance Vision data is CC BY-NC-SA 4.0: non-commercial use only, attribution required, derived artefacts share the same licence, no Binance endorsement or logo. Code in this repository is Apache-2.0.
- **LSE arm is optional and separate.** It needs the user's own key, is never pooled with Binance results, and no LSE rows are published; results are aggregate only.
- **Live API dependence.** Live TabPFN-4 and TabPFN-3.5 fits use the hosted Prior Labs API under a credit cap; the committed cache makes the reported numbers reproducible without new API calls.

## Demo video on YouTube

**Watch:** [Door 01 — Go Big with TabPFN-4: 1.5M Binance 1m Bars](https://youtu.be/obVS72r2ugo) · [Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video (174.17 s) is recorded from `VIDEO_SCRIPT.md` and the committed cached-live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
