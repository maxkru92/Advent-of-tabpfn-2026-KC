# Door 15 — TabPFN REL

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 15 of 8 · Status: **Ready · Verified (Live TabPFN-4)** · Deadline: **2027-01-05**

| | | |
| --- | --- | --- |
| **Status** | Ready · Verified (Live TabPFN-4) — hosted TabPFN-4 and TabPFN-Rel live runs complete |
| **Opens** | Open now (scaffold published) |
| **Deadline** | 2027-01-05 (5 January 2027) |
| **Dataset** | [`shared/datasets/door15_rel_vol_regime.parquet`](../shared/datasets/door15_rel_vol_regime.parquet) |
| **Track** | **Track 1 (Apply it)** — TabPFN-Rel on a relational schema, honest negative result (see below) |
| **Task** | Relational tabular benchmark — next-4-hour volatility expansion from a 4-table star schema, plus a leaky negative control |
| **Primary metrics** | PR-AUC, ROC-AUC, Brier score, Brier Skill Score, log loss, ECE, glue LOC / setup complexity |

## Objective

**Track 1 (Apply it).** This entry applies hosted TabPFN-Rel to a relational
schema and reports an honest negative result: TabPFN-Rel trails every clean
baseline arm. The schema is deliberately flat (1:1 bar-keyed child tables,
only `market_sessions` many-to-one), so it is not a genuinely relational
problem that is painful to flatten — relational added value is barely
possible by construction, and none was found.

**REL = relational TabPFN-Rel + reliability.** A forecast is only useful when
its confidence is trustworthy and the relational pipeline is leakage-safe. This
door decomposes the shared hourly volatility-regime panel into a clean
four-table relational schema and compares five arms on the official chronological
test split:

1. **Single-Table** (`es_hourly_bars` only, HistGradientBoosting);
2. **Manual Flattening + GBDT** (manual PK/FK merges + 18 handcrafted PIT rolling/join features);
3. **Manual PIT Flattening + TabPFN-4** (live hosted `tabpfn-client`, `model_path="v4_default"`);
4. **TabPFN-Rel** (live hosted `tabpfn-rel`, `TabPFNRel(model="client")` with
   `PredictiveContext` and an `at_timestamp` cutoff on the 4-table RPI schema);
5. **Leaky-Naive-SQL-Join (Red-Team Negative Control)** — grouped over
   `session_id` **without** a `ts_utc <= anchor_ts` temporal cap; demonstrates
   the future-leakage trap quantitatively and is excluded from the decision rule.

## Dataset

| Property | Value |
| --- | --- |
| Rows | 4,164 hourly observations |
| Features | 21 numeric (ES OHLCV + VIX / VIX9D / VIX3M term structure) |
| Size | 0.548 MB (Parquet, zstd) |
| Positive rate | 0.254 (test: 0.2388; 149 positives) |
| Time range | 2024-04-26 → 2026-09-18 (UTC) |
| Splits | train 2,915 · validation 625 · test 624 (chronological by timestamp); validation split is reserved and **unused** by every arm (no early stopping, no model selection) |
| Sessions | 601 session dates (`session_id = SYYYY-MM-DD`) |

Feature groups:

- **Return & realized volatility:** `ret_1h`, `ret_4h`, `ret_24h`, `rv_4h`, `rv_24h`, `rv_72h`, `range_pct`, `log_volume`, `volume_z_120`
- **Volatility surface:** `vix`, `vix9d`, `vix3m`, `vix_chg_1h`, `vix_chg_24h`, `vix_term_9d`, `vix_term_3m`, `vix_contango`, `vix_z_120`, `iv_rv_ratio`
- **Clock:** `hour_utc`, `dow`

**Target:** `target = 1` if the realized volatility of the next four hourly log
returns exceeds `1.25 ×` the trailing 24-bar realized volatility, else `0`.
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

### TabPFN-Rel RPI schema (`--live`)

The hosted TabPFN-Rel interface (`relarena-core` relational predictive interface)
requires single-column primary keys and naive-UTC timestamps. `src/live_backends.py`
re-expresses the same star schema deterministically for the live run without
changing the committed analytical tables:

- 7 physical tables: `bars` (entity, PK `bar_id`, time `ts_utc`, FK `session_id_int`),
  `market_sessions` (PIT-safe `weekday`, `vix_open`, `vix_regime_code`),
  `es_features` (11 bar features), `vix_term_structure` (13 VIX features),
  `gex_microstructure` (3 proxy features), `bar_labels` (target table, not linked
  into the feature graph) and `calendar_sentinel` (two unlinked timestamp rows used
  only to bound RelBench's train/test timestamp grid; dropped by the test cutoff).
- Each hourly bar is one entity; the three feature tables are 1:1 bar-keyed.
- **PIT anchor offset:** anchors sit **1 second after bar close** (`ts_utc + 1s`).
  RelBench DFS aggregates rows strictly `< anchor`, so this includes the bar's own
  close-time features without admitting the next bar (≥ 30 minutes later). The
  relevant `PredictiveContext` splits are train 2,915 / validation 625 / test 624
  entities; the frozen `at_timestamp` prediction cutoff is
  `2026-09-18 16:00:01` UTC and the identity maps the 624 official test bars.
  Note on `metrics.json`: `rpi.split_rows` (`train 2915 / val 625 / test 1`)
  counts rows of the internal `PredictiveContext` source tables
  (`ctx._source._tables[name].df` in `run_tabpfn_rel_live`), where the test
  table holds the single test anchor timestamp — it is a timestamp-grid
  artifact, **not** the number of scored entities. Scoring uses
  `PredictiveQuery(entities=test_bar_ids, at_timestamp="test_timestamp")`
  over all 624 test bars, matching `rows_test = 624` for every arm.
- Session features are limited to `weekday`, `vix_open` and `vix_regime_code`
  (known at session open); `n_hours` is excluded from the RPI feature graph.
  Caveat: the manual-flattening arms do include `n_hours`
  (`manual_flattening.py`), although the final session length is only known
  at session close — so the manual arms are not strictly point-in-time pure
  on that one column, while the TabPFN-Rel arm is. This favours the manual
  baselines by an unquantified amount; metrics are reported as run.

## Benchmark arms & protocol

All arms use the official chronological split from the manifest: train on
`train` (2,915 rows), evaluate on `test` (624 rows). No test-set tuning, no
target leakage, NaN preserved for all models (HistGradientBoosting and TabPFN
handle missing values natively).

| Arm | Input | Model | Features |
| --- | --- | --- | ---: |
| **Single-Table** | `es_hourly_bars` only, no cross-table context | HistGradientBoosting | 11 |
| **Manual Flattening + GBDT** | manual Pandas merges on PK/FK + **18 handcrafted** PIT rolling/join features | HistGradientBoosting | 44 |
| **Manual PIT + TabPFN-4** | same manual PIT flattened matrix | **Live** hosted `tabpfn-client` `TabPFNClassifier(model_path="v4_default")` | 44 |
| **TabPFN-Rel** | 4-table RPI star schema via `PredictiveContext` + `at_timestamp` cutoff | **Live** hosted `tabpfn-rel` `TabPFNRel(model="client")` (DFS depth 4, default config, 4 estimators) | 432 DFS-expanded (30 raw RPI inputs) |
| **Leaky-Naive-SQL-Join (TRAP)** | manual flattened matrix **plus** 62 future-leaky features: session-wide aggregates (`mean/max/min/std`) and next-bar `shift(-1)` values joined on `session_id` without a temporal cap | HistGradientBoosting | 106 |

**Modes.** `--live` is the committed path: it loads credentials from the
repository `.env` (or environment, which wins) via `python-dotenv`, authenticates
`tabpfn-client`, and calls both hosted TabPFN-4 and hosted TabPFN-Rel; missing
credentials fail closed with exit code 2 before any network call. `--offline-demo`
remains a deterministic seeded fallback (< 15 s; both TabPFN arms use
HistGradientBoosting surrogates and are explicitly labelled as surrogates). When
live results already exist in `results/metrics.json`, `--offline-demo` writes its
check to a sibling offline-demo metrics file (`metrics_offline_demo.json`, plus
matching timing/predictions files) so live artifacts are never overwritten.

**Metrics.** ROC-AUC, PR-AUC (average precision, volatility-expansion events),
Brier score, Brier Skill Score (BSS = 1 − Brier / Brier_climatology with train
prevalence 0.2539), log loss, ECE (10 equal-width bins). Complexity: **Lines of
Glue Code** (token-bearing physical lines of bespoke dataset-preparation code;
blank/comment lines excluded) plus setup steps, engineered feature count and
measured feature-engineering time. Honest live-path accounting (verified with
`src/glue_loc.py`): the live TabPFN-Rel path is
`build_tabpfn_rel_spec` (`173` lines) + `run_tabpfn_rel_live` (`62` lines) =
**235 hand-written lines**, which **exceeds** the 168 manual-flattening lines
(165 in `manual_flattening.py` + 3-line wrapper). The schema builder (`254`
lines) and generic loader (`111` lines) come on top and are reported
separately. The `7` LOC figure in `metrics.json` is only the offline
`prepare_relational_frame` auto-join path — it is not the live setup cost,
and no setup-simplicity advantage is claimed for the live Rel arm. Timing measurements live only in
[`results/timing.json`](results/timing.json); row-level test probabilities live
only in [`results/predictions_test.csv`](results/predictions_test.csv) (624 rows);
[`results/metrics.json`](results/metrics.json) is compact (no raw probability
arrays) and wall-clock-free.

## Results — LIVE hosted TabPFN-4 run

> **Mode notice:** the table below is from the **live** run
> (`meta.execution_mode = "live"`, `meta.live_tabpfn_used = true`). Both the
> Manual PIT + TabPFN-4 arm (`tabpfn_client`, `v4_default`) and the TabPFN-Rel
> arm (`tabpfn_rel`, `TabPFNRel(model="client")`) are genuine hosted API
> responses on the official splits. Exact values are in
> [`results/metrics.json`](results/metrics.json); timings are in
> [`results/timing.json`](results/timing.json).

Official test split (624 rows, 23.9% positive):

| Arm | Features | ROC-AUC | PR-AUC | Brier | BSS ↑ | Log loss | ECE ↓ | Glue LOC | Setup steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Climatology (train prevalence 0.2539) | — | — | — | 0.1820 | 0.0000 | 0.5503 | 0.0151 | — | — |
| Single-Table | 11 | 0.6693 | 0.3995 | 0.1699 | +0.0666 | 0.5180 | **0.0190** | 3 | 2 |
| Manual Flattening + GBDT | 44 | **0.6953** | 0.4174 | **0.1662** | **+0.0870** | **0.5101** | 0.0456 | 168 | 6 |
| **Manual PIT + TabPFN-4 · live** | 44 | 0.6827 | **0.4223** | 0.1672 | +0.0815 | 0.5127 | 0.0363 | 168 | 6 |
| TabPFN-Rel · live RPI (`tabpfn-rel` client) | 432 | 0.6613 | 0.3545 | 0.1796 | +0.0133 | 0.5429 | 0.0871 | 235 live (173 spec + 62 runner; +254 schema builder, +111 loader; 7 = offline path only) | 3 |
| Leaky-Naive-SQL-Join — **TRAP, excluded** | 106 | 0.8234 | 0.7043 | 0.1229 | +0.3246 | 0.4004 | 0.0479 | 221 | 7 |

**Headline (live):** **Manual PIT + TabPFN-4** has the highest clean PR-AUC
(**0.4223** vs 0.4174 for Manual Flattening + GBDT, +0.0049), while Manual
Flattening + GBDT keeps the best clean Brier/BSS (+0.0870 vs +0.0815) and
Single-Table has the best ECE (0.0190) and the second-lowest clean PR-AUC
(0.3995); the lowest clean PR-AUC is TabPFN-Rel's 0.3545.
TabPFN-Rel live is an honest negative result on this relational contract:
PR-AUC 0.3545, BSS +0.0133, ECE 0.0871 — below the single-table baseline
(PR-AUC 0.3995) and last among the clean arms on every metric. The hosted
default config (DFS depth 4, hard-pool context, 4 estimators) over 432
DFS-expanded features did not generalise well on 2,915 training bars with a
1:1 bar-keyed star schema. There is no setup-simplicity advantage either:
the live Rel path is 235 hand-written lines (173 spec + 62 runner) plus the
254-line schema builder and 111-line loader, vs 168 manual lines; the
often-quoted 7 LOC cover only the offline auto-join path.

**Leakage trap magnitude (negative control):** joining session-wide aggregates
and next-bar values on `session_id` without `ts_utc <= anchor_ts` inflates
ROC-AUC by **+0.1281** and PR-AUC by **+0.2869** vs Manual Flattening + GBDT
(Brier −0.0432, BSS +0.2376); vs live Manual PIT + TabPFN-4 it is +0.1407
ROC-AUC / +0.2820 PR-AUC, and vs live TabPFN-Rel +0.1621 / +0.3498. The arm is
marked `is_leaky_control: true`, excluded from the deployment decision rule, and
coloured red in the chart.

**Complexity, timing and determinism:** manual feature engineering measured
11.3 ms (`feature_engineering_ms` in `timing.json`); live arm runtimes in the
committed timing file are 587 ms (Single-Table), 556 ms (Manual GBDT), 4,057 ms
(Manual + TabPFN-4 API), 47,216 ms (TabPFN-Rel live: 25.3 s fit + 21.2 s predict)
and 754 ms (leaky control); total live wall time 53.4 s. These are single-run
measurements, not part of `metrics.json`. The offline-demo verification check
completes in ~6 s and writes separate `*_offline_demo.*` artifacts if live
results are already present.

## Charts

All charts in this door use the **Krupp Capital Orderflow Terminal** ECharts 5.6+ design — no Matplotlib/Seaborn.

- **Renderer:** [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py) — call `render_kc_chart(...)`; it embeds the option in a KC Terminal Card (header, canvas, mandatory bottom legend + takeaway + provenance) and exports a deterministic 2× Retina PNG plus interactive HTML (tooltip `rgba(6,12,17,0.95)`).
- **Binding spec:** [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md) — tokens, axis/tooltip styling, colour semantics (`#00e5ff` TabPFN-4, `#00ffbb` best/gains, `#ff0055` baseline/tail risk/trap, `#d4af37` thresholds/cumulative), legend and provenance rules.
- **Reference:** [`../shared/sample_kc_chart.png`](../shared/sample_kc_chart.png) · [`../shared/sample_kc_chart.html`](../shared/sample_kc_chart.html) — rendered from this door's dataset.

### Relational comparison (`results/rel_vs_flattened_gbdt.png`)

![Door 15 relational benchmark — live TabPFN-4 / TabPFN-Rel mode](results/rel_vs_flattened_gbdt.png)

📊 Interactive version: [`results/rel_vs_flattened_gbdt.html`](results/rel_vs_flattened_gbdt.html)
(open in a browser for the KC tooltip `rgba(6,12,17,0.95)`).

The KC Terminal Card shows grouped **PR-AUC** and **Brier Skill Score** bars
per arm on the left axis (arm colours: muted Single-Table, blue Manual
Flattening + GBDT, cyan Manual PIT + TabPFN-4, green TabPFN-Rel, red Leaky Join
TRAP), a violet **Lines of Glue Code** line on the right axis, and a gold dashed
**NO-SKILL BSS 0.00** threshold. Bottom legend (7 items), takeaway and provenance
(`door-15-tabpfn-rel/results/metrics.json · 624 rows · PR-AUC · Brier Skill
Score · glue LOC (live)`) are mandatory parts of the card. The renderer reads the
saved `results/metrics.json`, so re-rendering the same metrics file gives
byte-identical PNG/HTML.

`src/plot_rel_results.py` reads `results/metrics.json` and calls
`render_kc_chart(...)`; outputs are `results/rel_vs_flattened_gbdt.png`
(1400×820 px, 2× Retina) and `results/rel_vs_flattened_gbdt.html`.

## Decision rule

**Deploy the clean arm (leaky negative control excluded) with the highest
official-test PR-AUC; break ties by BSS then lower ECE.** Under this
pre-registered rule the live winner is **Manual PIT + TabPFN-4** (PR-AUC
**0.4223**, BSS +0.0815, ECE 0.0363). Manual Flattening + GBDT is a close second
on PR-AUC (0.4174) with slightly better BSS (+0.0870) and lower log loss
(0.5101); Single-Table keeps the lowest ECE (0.0190). TabPFN-Rel live is kept
as an honest failure-mode result for this bar-keyed 1:1 relational schema —
not as a setup-simplicity arm: its live path (235 lines + 254 schema builder
+ 111 loader) exceeds the 168 manual lines. Because the clean-arm PR-AUC spread (0.3545–0.4223 over 624
test rows) carries binomial noise, treat the TabPFN-4 vs GBDT gap (+0.0049) as
small and re-run before any production claim.

## Failure modes & limitations

- **TabPFN-Rel live underperformed (honest negative result).** Hosted
  `TabPFNRel(model="client")` with its default config on the 4-table bar-keyed
  RPI schema reached test PR-AUC 0.3545 / BSS +0.0133 / ECE 0.0871, below the
  manual GBDT and manual TabPFN-4 arms; it is not the winner on this slice.
- **RPI relational structure is deliberately flat.** Each hourly bar is an
  entity with 1:1 bar-keyed child tables; deep multi-hop temporal joins with
  rolling cross-bar history or fan-out are not represented. The 1-second anchor
  offset is required to include close-time bar features under RelBench's strict
  `< anchor` DFS cutoff, and session features are restricted to open-time
  metadata (`weekday`, `vix_open`, `vix_regime_code`).
- **Leaky negative control is not deployable.** The Leaky-Naive-SQL-Join arm
  deliberately violates PIT discipline (session-wide aggregates + next-bar
  features without a temporal cutoff); its +0.1281 ROC-AUC / +0.2869 PR-AUC
  illusion is the point of the control and it is excluded from the decision rule.
- **GEX proxies only.** The shared dataset has no raw dealer gamma, flip level
  or options flow; `gex_microstructure` columns are documented PIT proxies and
  likely add less information than true exchange/OPRA GEX data.
- **Small test slice.** 624 test rows with 23.9% positives (149 positives);
  differences of a few thousandths in PR-AUC/BSS are within binomial noise.
- **Live results depend on hosted service.** TabPFN-4 and TabPFN-Rel live
  numbers come from the hosted API (`tabpfn-client` v4_default; TabPFN-Rel
  client recipe with 4 estimators); service versions or quota changes can alter
  them. Offline-demo mode uses seeded sklearn surrogates and is clearly labelled.
- **Manual-arm `n_hours` caveat.** Manual arms include `n_hours` (final
  session length, known only at session close); the RPI/TabPFN-Rel arm
  excludes it. Manual baselines are therefore not strictly PIT-pure on that
  column; the effect size is unquantified and metrics stand as run.
- **Validation split unused.** The 625-row validation split is reserved but
  used by no arm (no early stopping, tuning or selection); all selection
  claims rest on the test split and the pre-registered decision rule.
- **API quota / cost.** The live run consumed hosted quota, but credits/cost
  were **not recorded** — no cost figure is reported for this door.
  Re-running `--live`
  requires a valid credential (`.env` or environment) and consumes quota again.
  `results/timing.json` records wall-clock timings separately so `metrics.json`
  stays deterministic and wall-clock-free.
- **No train-fit scalers.** Tree models and TabPFN handle raw feature scales and
  NaN natively; no imputation was applied, so missingness handling is part of
  the model contract.
- **Predictions live in a separate file.** `results/metrics.json` is compact and
  contains no raw probability arrays; row-level test probabilities (624 rows ×
  5 arms) are in `results/predictions_test.csv`.

## Reproduce

From the repository root (use the Python 3.12 `.venv`; requires Python >= 3.10):

```bash
# 0) Live auth: create ignored .env with TABPFN_TOKEN (or TABPFN_API_KEY)
#    and install dependencies (see Setup). Never commit .env.

# 1) Live hosted benchmark -> results/metrics.json + timing.json + predictions_test.csv
.venv/bin/python door-15-tabpfn-rel/src/run_relational_benchmark.py --live

# 2) Offline-demo check (seeded surrogates, ~6 s). If live metrics.json exists,
#    it writes results/metrics_offline_demo.json and leaves live artifacts untouched.
.venv/bin/python door-15-tabpfn-rel/src/run_relational_benchmark.py --offline-demo

# 3) Render the KC Terminal Card from the saved live metrics (1400x820 PNG + HTML)
.venv/bin/python door-15-tabpfn-rel/src/plot_rel_results.py

# 4) Re-record the demo video from live metrics, chart and VIDEO_SCRIPT.md
#    (shared Kokoro voice af_heart, speed 1.1, ffmpeg/ffprobe, Playwright Chrome/Chromium;
#    optional `hex transcribe` check when hex is on PATH; no API calls):
.venv/bin/python door-15-tabpfn-rel/src/record_demo_video.py
# optional: keep deck.html, frames, clips, timeline.json and transcript.txt outside the repo:
.venv/bin/python door-15-tabpfn-rel/src/record_demo_video.py --work-dir /tmp/door15-video-work

# 5) Tests (26 tests; no real API calls; mocked live adapters + RPI schema + video generator check)
.venv/bin/python -m pytest door-15-tabpfn-rel/tests -q

# 6) Security gate -> OK — 0 findings
.venv/bin/python shared/security_scan.py --all
```

## Setup

Run from the repository root (Python >= 3.10, e.g. 3.12):

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt                       # numpy, pandas, pyarrow, scikit-learn, lightgbm, playwright, pytest, python-dotenv, tabpfn-client, tabpfn-rel
# tabpfn-rel needs its API/DFS extras for the live relational path:
uv pip install "tabpfn-client>=0.11.2" "tabpfn-rel[api]>=0.0.6" "python-dotenv>=1.0.1"

# Charts: Playwright drives the ECharts export (Google Chrome is auto-detected;
# install Chromium once if needed: playwright install chromium)

# Live credentials (copy .env.example to .env; file is gitignored and skipped by
# security_scan.py --all). The key is never printed, logged or committed.
#   TABPFN_TOKEN=<your hosted key>
#   TABPFN_API_KEY=<your hosted key>
#   KC_LOG_LEVEL=INFO
```

`--live` reads `.env` via `python-dotenv` (environment variables win) and
authenticates `tabpfn-client`; missing credentials exit with code 2 and no
network call. `shared/security_scan.py --all` skips local `.env`, `.venv` and
chat-attachment folders so a local credential file does not trip the gate.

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
├── README.md                     # brief, relational schema, live results, decision rule, limitations
├── VIDEO_SCRIPT.md               # ~2-minute demo script at natural narration pace with exact live numbers
├── pyproject.toml                # door package metadata (incl. tabpfn-client / tabpfn-rel extras)
├── src/
│   ├── __init__.py
│   ├── relational_schema.py      # 4-table star schema + schema.json + GEX proxy disclosure
│   ├── relational_loader.py      # generic PK/FK auto-join (offline surrogate path)
│   ├── manual_flattening.py      # Baseline B: manual merges + 18 handcrafted PIT features
│   ├── leaky_join.py             # Red-team negative control: Leaky-Naive-SQL-Join
│   ├── live_backends.py          # live TabPFN-4 + TabPFN-Rel RPI schema/context backend, auth
│   ├── run_relational_benchmark.py  # --offline-demo / --live five-arm benchmark
│   ├── plot_rel_results.py       # KC ECharts five-arm comparison chart (PNG + HTML)
│   ├── glue_loc.py               # Lines-of-Glue-Code counter
│   └── record_demo_video.py      # reproducible demo video recorder (shared Kokoro voice af_heart speed 1.1, shared deck/ffmpeg pipeline)
├── data/
│   ├── .gitkeep
│   └── relational/               # market_sessions, es_hourly_bars, vix_term_structure, gex_microstructure + schema.json
├── results/
│   ├── .gitkeep
│   ├── metrics.json              # compact live metrics, schema trace, complexity, leaky trap, decision rule
│   ├── timing.json               # wall-clock timings (excluded from metrics.json)
│   ├── predictions_test.csv      # 624 test rows x 5 arm probabilities
│   ├── rel_vs_flattened_gbdt.png # 2x Retina KC Terminal Card (1400x820)
│   ├── rel_vs_flattened_gbdt.html
│   └── demo_video.mp4            # recorded demo video: 115.4 s, 1920×1080, H.264/AAC voice-over
├── tests/
│   ├── conftest.py
│   ├── test_relational.py        # 17 unit/CLI/chart/RPI-schema/leaky-control tests
│   └── test_record_demo_video.py # 9 video generator tests: metrics guard, narration sync, deck, CLI
└── VIDEO_SCRIPT.md
```

Checklist:

- [x] Reproducible code in `src/` with fixed seed (20261216) and documented runtime
- [x] Metrics only from the official `split` (train 2,915 / validation 625 / test 624)
- [x] Strong baselines (single-table, manual flattening + GBDT), hosted TabPFN-4 live arm, TabPFN-Rel live RPI arm, leaky negative control
- [x] Brier, BSS, log loss, ECE and ROC-AUC/PR-AUC reported (live hosted run clearly labelled)
- [x] Charts rendered with `render_kc_chart(...)`, saved as `results/*.png` + `results/*.html`, embedded in this README
- [x] `VIDEO_SCRIPT.md` finalized with exact live numbers from `results/metrics.json`
- [x] Demo video recorded from `VIDEO_SCRIPT.md` (`results/demo_video.mp4`: 115.4 s, 1920×1080, H.264/AAC voice-over)
- [x] Demo video reproducible via `src/record_demo_video.py` from committed live metrics, chart and script (no credentials/API calls)
- [x] `metrics.json` compact and wall-clock-free; timings in `timing.json`; probabilities in `predictions_test.csv`
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings`; `.env` ignored and never staged/committed
- [x] No raw caches, credentials, tokens or absolute local paths committed

## Video script

[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) — ~2-minute demo script at natural
narration pace with the exact live numbers and a clear "live hosted TabPFN-4"
on-screen label.

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 115.4 s
(under the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 5.6 MB. Scene starts: ≈0:00 title, 0:07 dataset, 0:19 relational schema,
0:38 pipeline & arms, 0:50 result chart, 1:21 leaky trap & calibration, 1:43 takeaway.
The seven scenes follow the script voice-over and use only
the committed live metrics and KC Terminal Card chart. Generated by
[`src/record_demo_video.py`](src/record_demo_video.py): narration parsed from
`VIDEO_SCRIPT.md`, shared local neural Kokoro voice `af_heart` (speed 1.1,
pronunciation normalization) from [`../shared/tts_voice.py`](../shared/tts_voice.py),
shared KC Terminal deck + Playwright + ffmpeg pipeline from
[`../shared/demo_video.py`](../shared/demo_video.py), and an optional
`hex transcribe` check when `hex` is on PATH (`--no-hex-check` skips it).
`--speed`, `--voice`, `--model-dir`, `--out` and `--work-dir` override defaults.

**Status note:** Submission ready and verified with live hosted TabPFN-4 and
TabPFN-Rel runs; offline-demo remains available as a deterministic fallback.

## Demo video on YouTube

**Watch:** [Door 15 — TabPFN REL](https://youtu.be/qXpB7HlclkQ) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
