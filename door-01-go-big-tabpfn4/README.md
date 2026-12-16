# Door 01 — Go Big with TabPFN-4

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 01 of 8 · Status: **Ready · Verified (offline demo)** · Deadline: **2026-12-22**

| | |
| --- | --- |
| **Status** | Ready · Verified — offline-demo benchmark complete; live TabPFN-4 path implemented (`--live`) |
| **Opens** | Open now |
| **Deadline** | 2026-12-22 (22 December 2026) |
| **Dataset** | [`shared/datasets/door01_go_big.parquet`](../shared/datasets/door01_go_big.parquet) |
| **Task** | Binary classification — next 15-bar direction of ES; embargoed context-scaling curve |
| **Primary metrics** | ROC-AUC, PR-AUC, Brier, Brier Skill Score, Log-Loss, ECE, inference latency |

## Objective

Push TabPFN-4 on a large, noisy, realistic financial table: 107,969 rows of
point-in-time ES intraday market states with 20 features and a strict
chronological split. Door 01 measures whether TabPFN-4 scales with a growing
in-context window without leaking future information — and how subsampling to
10k rows breaks calibration in high-volatility tail regimes.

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

**Target:** `target = 1` if the ES close 15 bars ahead within the same RTH
session is greater than the current close, else `0`.

Missing values are preserved as `NaN` (no imputation). Provenance, missingness
and checksums are documented in [`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

```python
import pandas as pd

df = pd.read_parquet("shared/datasets/door01_go_big.parquet")
features = [c for c in df.columns if c not in {"ts_utc", "symbol", "target", "split"}]
train, valid, test = (df[df["split"] == name] for name in ("train", "validation", "test"))
```

## Method

**Execution modes (`src/benchmark_scaling.py`):**

- `--offline-demo` (default): seeded, CPU-only benchmark on the real
  official splits (model metrics are deterministic; measured latency varies slightly). The TabPFN-4 arm is an explicitly labelled **offline
  surrogate** (scikit-learn `HistGradientBoostingClassifier` with NaN-native
  inputs and a calibration-oriented configuration). The baseline arms are a
  standard `HistGradientBoostingClassifier` and a median-imputed,
  standard-scaled `LogisticRegression`. All numbers in this README and in
  `results/metrics.json` are **offline-demo surrogate benchmarks — not live
  TabPFN-4 API results**.
- `--live`: real TabPFN-4 inference through the official `tabpfn` package
  (local) or `tabpfn_client` (needs `TABPFN_API_KEY` in the environment). If no
  backend is available the CLI exits with code 2 and a clear error; it never
  silently falls back to the surrogate. The live adapter is unit-tested with a
  mocked classifier.

**Embargoed context scaling:**

1. The official `split` column is used unchanged: train = 74,969 rows,
   validation = 16,200 (untouched), test = 16,800 evaluated once. No test-set
   tuning; hyperparameters are fixed.
2. **Temporal embargo:** the final train session before validation
   (2026-08-06, 390 rows) and any train row within 15 minutes (= the 15-bar
   label horizon) before the first validation timestamp (2026-08-07 13:30 UTC)
   are removed → **74,579 eligible train rows**.
3. Context sizes `2k, 5k, 10k, 25k, 50k, full` use the **k most recent eligible
   train rows in chronological order** (no shuffle), so the context never
   overlaps validation/test and the "full" context is the 74,579 eligible rows.
4. **High-volatility / gamma-stress regime proxy (fit on eligible train only):**
   top quartile of a train-standardised composite z-score of `vix_level`,
   `rv_60m` and `range_pct` (missing VIX median-imputed from train); threshold
   `1.396` score units. Applied unchanged to test, where **5,608 of 16,800 rows
   (33.4%)** fall in the high-vol stress slice. This is a feature proxy, not a
   raw dealer-gamma feed.
5. Metrics: ROC-AUC, PR-AUC, Brier, Brier Skill Score (vs the context's
   climatology prevalence), Log-Loss, ECE (10 quantile bins) and single-row
   inference latency (p50/p99 ms) plus 1,000-row batch latency.

## Results

> **Offline-demo mode** (`execution_mode: offline_demo`, `live_tabpfn_used:
> false`). All numbers come from `results/metrics.json`, computed on the
> official test split (16,800 rows) from the real dataset. `--live` replaces
> only the TabPFN-4 arm with real TabPFN-4 inference.

### Full embargoed context (74,579 eligible train rows) — official test split

| Arm | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE | Latency p50 / p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 · offline demo surrogate** | **0.5171** | **0.5010** | **0.2507** | **-0.0024** | **0.6945** | 0.0295 | 0.45 / 0.86 |
| HistGradientBoosting baseline | 0.5045 | 0.4933 | 0.2530 | -0.0115 | 0.6992 | 0.0466 | 0.41 / 0.67 |
| Logistic Regression baseline | 0.5053 | 0.4894 | 0.2509 | -0.0034 | 0.6950 | **0.0241** | 0.53 / 0.81 |

The offline surrogate has the best PR-AUC and ROC-AUC and the best Brier among
the gradient-boosted arms, while Logistic Regression is marginally better on
ECE. Overall BSS is close to zero for all arms: the 15-bar direction signal is
weak in this window, so these are calibration benchmarks, not a claim of
tradable edge.

### Embargoed context scaling (TabPFN-4 · offline demo surrogate)

| Context | Rows | PR-AUC | Brier | BSS | ECE | High-vol PR-AUC | High-vol Brier | High-vol BSS | High-vol ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 2,000 | 0.4805 | 0.3322 | -0.2690 | 0.2584 | 0.4671 | 0.3197 | -0.2752 | 0.2428 |
| 5k | 5,000 | 0.4839 | 0.2826 | -0.1253 | 0.1476 | 0.4695 | 0.2889 | -0.1549 | 0.1641 |
| 10k (classic limit) | 10,000 | 0.4864 | 0.2748 | -0.0989 | 0.1239 | 0.4636 | 0.2922 | -0.1711 | 0.1819 |
| 25k | 25,000 | 0.4781 | 0.2599 | -0.0384 | 0.0723 | 0.4617 | 0.2686 | -0.0684 | 0.1089 |
| 50k | 50,000 | 0.4978 | 0.2530 | -0.0112 | 0.0428 | 0.4771 | 0.2596 | -0.0388 | 0.0721 |
| **full** | **74,579** | **0.5010** | **0.2507** | **-0.0024** | **0.0295** | **0.5081** | **0.2507** | **-0.0036** | **0.0443** |

### Killer feature — high-volatility / gamma-stress tail slice (5,608 test rows)

| Arm | Context | PR-AUC | BSS | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| TabPFN-4 · offline demo surrogate | 10k | 0.4636 | -0.1711 | 0.2922 | 0.1819 |
| TabPFN-4 · offline demo surrogate | full | **0.5081** | **-0.0036** | **0.2507** | **0.0443** |
| HistGradientBoosting baseline | 10k → full | 0.4696 → 0.4967 | -0.2252 → -0.0211 | 0.3057 → 0.2551 | 0.2003 → 0.0662 |
| Logistic Regression baseline | 10k → full | 0.4580 → 0.4725 | -0.1111 → -0.0112 | 0.2772 → 0.2526 | 0.1214 → 0.0481 |

Subsampling from full context to 10k rows costs the offline surrogate **0.0445
PR-AUC**, **0.1674 BSS** and **0.1376 ECE** in the high-volatility stress slice,
while Brier rises from 0.2507 to 0.2922. In the normal regime the picture is
mixed for ranking: PR-AUC is 0.5025 at 10k vs 0.4961 at full, but calibration
still improves strongly (ECE 0.1005 → 0.0301, Brier 0.2661 → 0.2507). Rare
stress-regime rows are where small contexts hurt ranking and calibration most.

![Embargoed context scaling — PR-AUC and BSS vs context size](results/scaling_auc_vs_rows.png)

[Interactive HTML: scaling_auc_vs_rows.html](results/scaling_auc_vs_rows.html)

![High-vol tail calibration — reliability diagram, 10k vs full context](results/tail_calibration_reliability.png)

[Interactive HTML: tail_calibration_reliability.html](results/tail_calibration_reliability.html)

## Decision rule

- **Serve the full embargoed context (74,579 rows) for the TabPFN-4 path.**
  It is the only context that passes the tail gate: high-vol Brier ≤ 0.255,
  high-vol ECE ≤ 0.05 and high-vol PR-AUC ≥ 0.50.
- **Reject 10k–50k contexts for high-vol stress usage** without recalibration:
  high-vol ECE stays above 0.05 (0.0721 at 50k, 0.1819 at 10k) and high-vol
  BSS is negative at every smaller context.
- **Use 50k only as a compute-constrained fallback** and apply regime-specific
  recalibration before any tail decision; 25k and below are rejected.
- **No trading claim:** overall BSS at full context is -0.0024, so the model
  must not be promoted on this benchmark alone.

## Failure modes & limitations

- **Offline surrogate, not live TabPFN-4:** this environment has no `tabpfn` /
  `tabpfn_client` package and no API key, so the committed numbers use an
  explicit sklearn surrogate. Run `--live` for real TabPFN-4 inference.
- **Weak signal:** full-context ROC-AUC is ~0.517 and BSS is slightly negative
  (-0.0024); Logistic Regression has slightly lower ECE (0.0241 vs 0.0295) and
  nearly identical Brier (0.2509 vs 0.2507).
- **Single chronological test window** (2026-10-06 → 2026-12-04): regime mix
  differs from train (test high-vol share 33.4% vs ~25% train). Results may
  shift on another period.
- **Proxy regime definition:** VIX level, 60m realized vol and RTH range do not
  measure dealer gamma directly; missing VIX values are median-imputed from
  train before scoring.
- **Context window shape:** each context is the most recent contiguous eligible
  train window (no shuffling); other sampling schemes could change the curve.
- **Latency** is single-row CPU timing on the test sample; it varies slightly
  between runs and is not a benchmark of live API latency.
- **Live path** fails closed when the TabPFN packages/key are missing and is
  covered by mocked unit tests, but has not been executed against a live
  backend in this environment.

## Protocol

1. Use only the official `split` column. Never train or tune on `validation` + `test` together.
2. No look-ahead: features at row `t` use data at or before `t` only. Do not add future bars, labels or derived leakage.
3. Handle missing values with TabPFN-4's native NaN support or a fit-on-train-only pipeline.
4. Report ROC-AUC, PR-AUC, log loss, Brier, Brier Skill Score, ECE and reliability; include naive and strong baselines on the same split.
5. Render charts with `render_kc_chart(...)` from [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) following [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md); commit deterministic 2× Retina PNGs plus interactive HTML under `results/`.

## Setup

Run from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -r requirements.txt                       # numpy, pandas, pyarrow, playwright
pip install "scikit-learn>=1.3"                       # baselines + offline-demo surrogate
pip install playwright && playwright install chromium # optional: only for PNG chart export (Google Chrome is auto-detected)
pip install tabpfn                                    # optional live mode (or tabpfn-client + TABPFN_API_KEY in env)
```

Rebuild shared assets (already committed; only needed after changes):

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code goes into [`src/`](src/__init__.py).

## Reproduce

From the repository root:

```bash
python3 door-01-go-big-tabpfn4/src/benchmark_scaling.py --offline-demo   # ~4 s, writes results/metrics.json
python3 door-01-go-big-tabpfn4/src/plot_scaling.py                       # writes results/*.png + *.html
python3 -m pytest door-01-go-big-tabpfn4/tests -q                        # 14 tests
python3 shared/security_scan.py                                          # OK — 0 findings

# Real TabPFN-4 path (needs tabpfn or tabpfn_client + TABPFN_API_KEY for the client):
python3 door-01-go-big-tabpfn4/src/benchmark_scaling.py --live
python3 door-01-go-big-tabpfn4/src/plot_scaling.py
```

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(option, *, title, subtitle, takeaway, source, rows, metric, out_png, out_html, legend=None)`. It wraps the option in a KC Terminal Card (top header with `KRUPP CAPITAL · ADVENT OF TABPFN-4`, ECharts canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus an interactive HTML file (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html)

Charts committed in `results/` (all 1400×820 px, 2× Retina, deterministic given `results/metrics.json`):

| File | Content |
| --- | --- |
| `results/scaling_auc_vs_rows.png` / `.html` | Dual-axis PR-AUC (left) & BSS (right) vs context size, TabPFN-4 surrogate cyan vs HistGB baseline red, gold dashed 10k subsample markLine |
| `results/tail_calibration_reliability.png` / `.html` | Reliability diagram in the high-vol stress slice: full context cyan vs 10k subsample red vs perfect calibration gold |

## Submission layout

```text
door-01-go-big-tabpfn4/
├── README.md              # brief, method, results, decision rule, limitations
├── pyproject.toml         # door package metadata (includes scikit-learn)
├── src/
│   ├── __init__.py
│   ├── benchmark_scaling.py   # embargoed context-scaling benchmark (--offline-demo / --live)
│   └── plot_scaling.py        # KC Terminal ECharts from results/metrics.json
├── tests/
│   ├── conftest.py
│   └── test_scaling.py    # embargo, metrics, regime proxy, live mock, CLI, charts
├── data/.gitkeep          # local scratch only — raw data is never committed
├── results/
│   ├── metrics.json       # full per-arm/context metrics, tail analysis, reliability bins
│   ├── scaling_auc_vs_rows.png / .html
│   └── tail_calibration_reliability.png / .html
├── results/.gitkeep
└── VIDEO_SCRIPT.md        # 90-second demo script with exact numbers
```

Checklist before opening a pull request:

- [x] Reproducible code in `src/` with fixed seeds and documented runtime
- [x] Metrics only from the official `split`; validation untouched; test evaluated once
- [x] Baselines (HistGradientBoosting + Logistic Regression) and proper scoring rules (Brier, BSS, log loss, ECE) reported
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [x] `VIDEO_SCRIPT.md` finalized and consistent with `results/metrics.json`
- [x] `python3 shared/security_scan.py` prints `OK — 0 findings`
- [x] No raw caches, credentials, tokens or absolute local paths committed
- [ ] Live TabPFN-4 run with a real backend (requires `tabpfn` / `tabpfn_client` + API key)

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 90-second demo script (hook, dataset, embargo, scaling chart, tail calibration, takeaway) with the exact numbers from `results/metrics.json`.

**Status note:** Submission ready and verified in offline-demo mode (14 tests,
security scan 0 findings, charts 1400×820 px). Live TabPFN-4 path is
implemented behind `--live` and tested with a mocked backend; run it in an
environment with TabPFN-4 access to replace the surrogate numbers.
