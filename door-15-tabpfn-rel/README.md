# Door 15 — TabPFN REL

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 15 of 8 · Status: **Ready · Verified** · Deadline: **2027-01-05**

| | |
| --- | --- |
| **Status** | Ready · Verified — offline-demo benchmark complete; live TabPFN-Rel path implemented |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2027-01-05 (5 January 2027) |
| **Dataset** | [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) |
| **Task** | Relational tabular benchmark — next-4-hour volatility expansion from a 4-table star schema |
| **Primary metrics** | PR-AUC, ROC-AUC, Brier score, Brier Skill Score, log loss, ECE, glue LOC / setup complexity |

## Objective

**REL = reliability, and this submission tests relational structure too.** A
forecast is only useful when its confidence is trustworthy. This door turns the
shared hourly volatility-regime panel into a clean four-table relational schema
and compares a relational TabPFN-Rel arm (PK/FK auto-join, no manual feature
flattening) with a single-table baseline and a manual flattening + GBDT
baseline on the official chronological test split.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 4,164 hourly observations |
| Features | 21 numeric (ES OHLCV + VIX / VIX9D / VIX3M term structure) |
| Size | 0.548 MB (Parquet, zstd) |
| Positive rate | 0.254 (test: 0.239) |
| Time range | 2024-04-26 → 2026-09-18 (UTC) |
| Splits | train 2,915 · validation 625 · test 624 (chronological by timestamp) |
| Sessions | 601 session dates (`session_id = SYYYY-MM-DD`) |

Feature groups:

- **Return & realized volatility:** `ret_1h`, `ret_4h`, `ret_24h`, `rv_4h`, `rv_24h`, `rv_72h`, `range_pct`, `log_volume`, `volume_z_120`
- **Volatility surface:** `vix`, `vix9d`, `vix3m`, `vix_chg_1h`, `vix_chg_24h`, `vix_term_9d`, `vix_term_3m`, `vix_contango`, `vix_z_120`, `iv_rv_ratio`
- **Clock:** `hour_utc`, `dow`

**Target:** `target = 1` if the realized volatility of the next four hourly
log returns exceeds `1.25 ×` the trailing 24-bar realized volatility, else `0`.

Missing values stay `NaN` (for example `vix_chg_24h` on 910 rows near session
gaps); no imputation or zero-filling is applied. Provenance and checksums are in
[`shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json).

## Relational schema (4 tables)

`src/relational_schema.py` deterministically decomposes the shared dataset into
a star schema in [`data/relational/`](data/relational/) (Parquet, zstd, plus
[`schema.json`](data/relational/schema.json)):

```text
market_sessions (PK session_id, 601 rows)
      │ 1
      │ N
es_hourly_bars (PK session_id + ts_utc, 4,164 rows)  ← fact table
      │ 1:1 (on session_id + ts_utc)
      ├── vix_term_structure (PK session_id + ts_utc, 4,164 rows)
      └── gex_microstructure (PK session_id + ts_utc, 4,164 rows)
```

| Table | Rows | Primary key | Foreign key | Key columns |
| --- | ---: | --- | --- | --- |
| `market_sessions.parquet` | 601 | `session_id` | — | `session_date`, `weekday`, `n_hours`, `vix_open`, `vix_regime_code`, `vix_regime` |
| `es_hourly_bars.parquet` | 4,164 | `session_id`, `ts_utc` | `session_id → market_sessions` | returns, RV, range, volume z-score, `hour_utc`, `dow`, `target`, `split` |
| `vix_term_structure.parquet` | 4,164 | `session_id`, `ts_utc` | `session_id → market_sessions` | `vix`, `vix9d`, `vix3m`, changes, term structure, `vix_contango`, `vix_z_120`, `iv_rv_ratio`, `slope_3m_9d`, `inversion_flag`, `inversion_9d_flag` |
| `gex_microstructure.parquet` | 4,164 | `session_id`, `ts_utc` | `session_id → market_sessions` | `gamma_exposure_proxy`, `flip_distance_proxy`, `flow_imbalance_proxy` |

### GEX proxy disclosure (important)

The shared Door 15 dataset contains **no raw dealer-gamma or options-flow
fields**. `gex_microstructure` therefore holds clearly named **PIT proxy
columns** derived only from current-row features (never future data):

- `gamma_exposure_proxy = (vix_contango - 1.0) * 100.0 * (1.0 - clip(vix_z_120, -3, 3) / 6.0)`
- `flip_distance_proxy = (vix - vix9d) / vix`
- `flow_imbalance_proxy = tanh(ret_1h / (rv_24h + 1e-6)) * tanh(volume_z_120)`

Treat them as descriptive proxies, **not exchange-grade GEX data**.

## Benchmark arms & protocol

All arms use the official chronological split from the manifest: train on
`train` (2,915 rows), evaluate on `test` (624 rows). No test-set tuning, no
target leakage, NaN preserved for all models (HistGradientBoosting and TabPFN
handle missing values natively).

| Arm | Input | Model | Features |
| --- | --- | --- | ---: |
| **Single-Table** | `es_hourly_bars` only, no cross-table context | HistGradientBoosting | 11 |
| **Manual Flattening + GBDT** | manual Pandas merges on PK/FK + **18 handcrafted** PIT rolling/join features | HistGradientBoosting | 44 |
| **TabPFN-Rel** | generic schema-driven PK/FK auto-join of all 4 tables, zero manual features | TabPFN-Rel adapter (offline demo: seeded HistGradientBoosting surrogate) | 31 |

**Modes.** `--offline-demo` (default) is seeded, takes ~2 s (model outputs
are deterministic; measured milliseconds vary) and uses a scikit-learn
HistGradientBoosting surrogate for the TabPFN-Rel arm.
`--live` genuinely loads `tabpfn` / `tabpfn_client` (with `TABPFN_API_KEY`
from the environment) and exits non-zero if no live backend exists; it never
fakes live results.

**Metrics.** ROC-AUC, PR-AUC (average precision, volatility-expansion events),
Brier score, Brier Skill Score (BSS = 1 − Brier / Brier_climatology with train
prevalence 0.2539), log loss, ECE (10 equal-width bins). Complexity: **Lines
of Glue Code** (token-bearing physical lines of bespoke dataset-preparation
code; blank/comment lines excluded) plus setup steps, engineered feature count
and measured feature-engineering time. The reusable generic loader
(`111` lines) and schema builder (`254` lines) are reported separately and
excluded from arm glue LOC.

## Results — offline-demo mode

> **Mode notice:** these numbers are from the **offline-demo** run
> (`meta.execution_mode = "offline_demo"`, `live_tabpfn_used = false`): the
> TabPFN-Rel arm is a seeded sklearn HistGradientBoosting surrogate on the
> auto-joined relational frame, **not** a live TabPFN API/GPU call. Exact values
> are in [`results/metrics.json`](results/metrics.json).

Official test split (624 rows, 23.9% positive):

| Arm | Features | ROC-AUC | PR-AUC | Brier | BSS ↑ | Log loss | ECE ↓ | Glue LOC | Setup steps | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Climatology (train prevalence 0.2539) | — | — | — | 0.1820 | 0.0000 | 0.5503 | 0.0151 | — | — | — |
| Single-Table | 11 | 0.6693 | 0.3995 | 0.1699 | +0.0666 | 0.5180 | **0.0190** | 3 | 2 | 560.5 |
| Manual Flattening + GBDT | 44 | **0.6953** | **0.4174** | **0.1662** | **+0.0870** | **0.5101** | 0.0456 | 168 | 6 | 656.3 |
| TabPFN-Rel · offline demo | 31 | 0.6759 | 0.4082 | 0.1695 | +0.0686 | 0.5216 | 0.0395 | **7** | **2** | 741.6 |

Complexity details: manual flattening + GBDT needs 168 glue LOC, 18 engineered
features and 6 setup steps (feature-engineering time 11.6 ms measured); the
relational arm needs 7 glue LOC, 0 engineered features and 2 setup steps, plus
the shared generic loader. Total offline benchmark runtime: ~2.1 s (run in
~3.4 s wall including Python startup).

**Headline:** in offline-demo mode the manual flattening + GBDT baseline wins
on PR-AUC (0.4174 vs 0.4082) and BSS (+0.0870 vs +0.0686), while the relational
arm stays close with 7 vs 168 glue LOC and 31 auto-joined features. The
relational auto-join captures about half of the PR-AUC gain from single-table
to manual flattening (0.0087 of 0.0179) and 10% of the BSS gain (0.0020 of
0.0204) without handcrafted features.

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(...)`; it embeds the option in a KC Terminal Card (header, canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus interactive HTML (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, color semantics (`#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html) — rendered from this door's dataset.

### Relational comparison (`results/rel_vs_flattened_gbdt.png`)

![Door 15 relational benchmark — offline-demo mode](results/rel_vs_flattened_gbdt.png)

📊 Interactive version: [`results/rel_vs_flattened_gbdt.html`](results/rel_vs_flattened_gbdt.html)
(open in a browser for the KC tooltip `rgba(6,12,17,0.95)`).

The KC Terminal Card shows grouped **PR-AUC** and **Brier Skill Score** bars
per arm on the left axis (arm colours: muted Single-Table, blue Manual
Flattening + GBDT, cyan TabPFN-Rel), a violet **Lines of Glue Code** line on
the right axis, and a gold dashed **NO-SKILL BSS 0.00** threshold. Bottom
legend, takeaway and provenance (`door-15-tabpfn-rel/results/metrics.json ·
624 rows · PR-AUC · Brier Skill Score · glue LOC (offline-demo)`) are
mandatory parts of the card. The renderer reads the saved `results/metrics.json`,
so re-rendering the same metrics file gives byte-identical PNG/HTML.

`src/plot_rel_results.py` reads `results/metrics.json` and calls
`render_kc_chart(...)`; outputs are `results/rel_vs_flattened_gbdt.png`
(1400×820 px, 2× Retina) and `results/rel_vs_flattened_gbdt.html`.

## Decision rule

**Deploy the arm with the highest official-test PR-AUC; break ties by BSS then
lower ECE.** Under this pre-registered rule the current winner is
**Manual Flattening + GBDT** (PR-AUC 0.4174, BSS +0.0870). The
relational TabPFN-Rel arm is the complexity-efficient choice only if its
PR-AUC gap (−0.009) is acceptable against a 24× reduction in bespoke glue
code (7 vs 168 LOC); the single-table arm has the lowest ECE (0.0190) but the
lowest PR-AUC (0.3995), so it is kept only as a sanity baseline. The live-mode
path (`--live`) should be re-run before any production claim.

## Failure modes & limitations

- **Offline surrogate, not live TabPFN-4.** The reported TabPFN-Rel arm is a
  deterministic sklearn HistGradientBoosting surrogate on the auto-joined
  relational frame; no TabPFN API/GPU was called. Live numbers can differ
  materially and must be re-measured with `--live`.
- **GEX proxies only.** The shared dataset has no raw dealer gamma, flip level
  or options flow; `gex_microstructure` columns are documented PIT proxies and
  likely add less information than true exchange/OPRA GEX data.
- **Relational auto-join depth.** The generic loader handles declared
  star-schema PK/FK relationships (1:1 and many-to-one) with a strict row-count
  invariant. Deep multi-hop temporal joins with fan-out or as-of alignment
  (for example, joining intraday GEX snapshots at finer granularity) are not
  solved by this loader and need window alignment plus deduplication guards.
- **Relational arm did not win offline.** Manual feature engineering still
  beats the auto-join surrogate on PR-AUC/BSS here; manual GBDT also has worse
  calibration (ECE 0.0456 vs 0.0190 single-table and 0.0395 relational).
- **Small test slice.** 624 test rows with 23.9% positives; differences of a
  few thousandths in PR-AUC/BSS are within binomial noise.
- **Measured milliseconds vary.** `runtime_ms` and
  `feature_engineering_time_ms` are single-run measurements; they are excluded
  from determinism claims. Plotting reads the saved metrics file.
- **No train-fit scalers.** Tree models and TabPFN handle raw feature scales
  and NaN natively; no imputation was applied, so missingness handling is part
  of the model contract.
- **Live path is unit-tested with a mock only.** `--live` is exercised via
  injected adapter and fails cleanly without a backend; real TabPFN serving
  was not available in this environment.

## Reproduce

From the repository root:

```bash
# 1) Offline demo benchmark (default mode; seeded, ~2 s; model outputs deterministic, measured ms vary; rebuilds data/relational + results/metrics.json)
python3 door-15-tabpfn-rel/src/run_relational_benchmark.py --offline-demo

# 2) Render the KC Terminal Card from the saved metrics (1400x820 PNG + interactive HTML)
python3 door-15-tabpfn-rel/src/plot_rel_results.py

# 3) Tests (13 tests; also works from inside door-15-tabpfn-rel/ as `python3 -m pytest tests -q`)
python3 -m pytest door-15-tabpfn-rel/tests -q

# 4) Security gate
python3 shared/security_scan.py

# Live mode (requires the `tabpfn` package, or `tabpfn_client` plus TABPFN_API_KEY in the environment)
python3 door-15-tabpfn-rel/src/run_relational_benchmark.py --live
```

## Setup

Run from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -r requirements.txt                       # numpy, pandas, pyarrow, playwright
pip install scikit-learn                              # benchmark models (already in door pyproject)
pip install playwright && playwright install chromium # optional: only for PNG chart export (Google Chrome is auto-detected)
pip install tabpfn                                    # optional: official TabPFN-4 instructions for --live
```

Rebuild shared assets (already committed; only needed after changes):

```bash
python3 shared/extract_clean_datasets.py   # shared/datasets/*.parquet + MANIFEST.json
python3 shared/security_scan.py            # zero-leakage gate -> OK — 0 findings
```

Door-specific metadata lives in [`pyproject.toml`](pyproject.toml); code lives
in [`src/`](src/__init__.py). Derived relational tables are generated
deterministically into `data/relational/`.

## Submission layout

```text
door-15-tabpfn-rel/
├── README.md                     # brief, relational schema, results, decision rule, limitations
├── pyproject.toml                # door package metadata (numpy, pandas, pyarrow, scikit-learn)
├── src/
│   ├── __init__.py
│   ├── relational_schema.py      # 4-table star schema + schema.json + GEX proxy disclosure
│   ├── relational_loader.py      # generic PK/FK auto-join (TabPFN-Rel input path)
│   ├── manual_flattening.py      # Baseline B: manual merges + 18 handcrafted PIT features
│   ├── run_relational_benchmark.py  # --offline-demo / --live benchmark -> results/metrics.json
│   ├── plot_rel_results.py       # KC ECharts comparison chart (PNG + HTML)
│   └── glue_loc.py               # Lines-of-Glue-Code counter
├── data/
│   ├── .gitkeep
│   └── relational/               # market_sessions, es_hourly_bars, vix_term_structure, gex_microstructure + schema.json
├── results/
│   ├── .gitkeep
│   ├── metrics.json              # metrics, schema trace, complexity, decision rule, limitations
│   ├── rel_vs_flattened_gbdt.png # 2x Retina KC Terminal Card (1400x820)
│   └── rel_vs_flattened_gbdt.html
├── tests/
│   ├── conftest.py
│   └── test_relational.py        # 13 unit/CLI/chart tests
└── VIDEO_SCRIPT.md               # 90-second demo script with exact numbers
```

Checklist:

- [x] Reproducible code in `src/` with fixed seed (20261216) and documented runtime
- [x] Metrics only from the official `split` (train 2,915 / validation 625 / test 624)
- [x] Strong baselines (single-table, manual flattening + GBDT) and climatology reference
- [x] Brier, BSS, log loss, ECE and ROC-AUC/PR-AUC reported (offline-demo mode clearly labelled)
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [x] `VIDEO_SCRIPT.md` finalized with exact numbers from `results/metrics.json`
- [x] `python3 shared/security_scan.py` → own files add 0 findings
- [x] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — 90-second demo script with the exact
offline-demo numbers and a clear "offline-demo" on-screen label.

**Status note:** Submission ready and verified in offline-demo mode. The live
TabPFN-Rel path is implemented (`--live`) and unit-tested with a mock; run it
with a TabPFN backend to replace the surrogate numbers.
