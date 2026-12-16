# Advent of TabPFN-4 — Krupp Capital Quantitative Research

**A public, reproducible hackathon monorepo for TabPFN-4 benchmarks on financial tabular data.**

Eight door folders · three anonymized benchmark datasets · one shared KC Orderflow Terminal ECharts design system · zero secrets.

![KC Orderflow Terminal sample chart](shared/sample_kc_chart.png)

> Sample KC Terminal Card rendered from the real Door 15 dataset with
> `shared/kc_echarts_renderer.py` (Apache ECharts 5.6.0, 2× Retina PNG,
> 1400×820 px). Open the [interactive HTML version](shared/sample_kc_chart.html)
> for the KC tooltip (`rgba(6,12,17,0.95)`). Sample chart — not benchmark results.

---

## Overview

The **Advent of TabPFN-4** is a seasonal research sprint around [TabPFN](https://github.com/PriorLabs/TabPFN), the foundation model for tabular data. Each door is a self-contained challenge with a deadline, a clear evaluation protocol and a public write-up. This monorepo keeps every submission comparable:

- **One security gate** for all doors (`shared/security_scan.py`) — zero leakage of keys, tokens, passwords, internal IPs or raw caches; enforced locally and in CI on every push/pull request to `main`.
- **One data kit** (`shared/extract_clean_datasets.py`) — clean, anonymized, self-contained Parquet datasets (zstd, each < 60 MB) with full provenance in `shared/datasets/MANIFEST.json`.
- **One visual language** (`shared/kc_echarts_renderer.py` + `shared/kc_echarts_theme.js`) — Apache ECharts 5.6+ in the exact KC Orderflow Terminal design: KC Terminal Cards with mandatory bottom legend, takeaway and provenance, exported as deterministic 2× Retina PNG + interactive HTML.
- **One binding chart spec** (`shared/CHART_GUIDELINES.md`) and a **door prompt template** (`shared/DOOR_PROMPT_TEMPLATE.md`) so current and upcoming doors render identically.
- **One submission structure** — every door folder has the same files: reproducible code, fixed splits, honest baselines, high-resolution charts, 60-second video script.

---

## Doors & status

| Door | Folder | Focus | Dataset | Opens | Deadline | Status |
| :---: | --- | --- | --- | --- | --- | --- |
| **01** | [`door-01-go-big-tabpfn4/`](door-01-go-big-tabpfn4/README.md) | Go Big with TabPFN-4 — embargoed context scaling (2k → 74,969) on ES intraday | [`door01_go_big.parquet`](shared/datasets/door01_go_big.parquet) | — | 2026-12-22 | Ready · Verified (Live TabPFN-4) |
| **03** | [`door-03-impress-grandmaster/`](door-03-impress-grandmaster/README.md) | Impress the Grandmaster — Track B "In the Wild": fail-closed autofit loop + pre-market briefing | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) (primary) · [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) (supporting) | — | 2026-12-24 | Ready · Verified (Live TabPFN-4) |
| **08** | [`door-08-tabpfn4-thinking/`](door-08-tabpfn4-thinking/README.md) | TabPFN-4 Thinking — Thinking OFF/ON + Adaptive Hybrid Gate across 9 contexts | [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) | — | 2026-12-29 | Ready · Verified (Live TabPFN-4) |
| **10** | [`door-10-best-predictive-agent/`](door-10-best-predictive-agent/README.md) | Best Predictive Agent — router, preflight guardrail, TabPFN tool and demo CLI | [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) · [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) | — | 2026-12-31 | Ready · Verified (Live TabPFN-4) |
| **15** | [`door-15-tabpfn-rel/`](door-15-tabpfn-rel/README.md) | TabPFN REL — 4-table relational schema vs manual flattening + GBDT | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) | — | 2027-01-05 | Ready · Verified (Live TabPFN-4) |
| **17** | [`door-17-upcoming/`](door-17-upcoming/README.md) | Reserved for Door 17 | TBA | 2026-12-17 | TBA | Upcoming |
| **22** | [`door-22-upcoming/`](door-22-upcoming/README.md) | Reserved for Door 22 | TBA | 2026-12-22 | TBA | Upcoming |
| **24** | [`door-24-upcoming/`](door-24-upcoming/README.md) | Reserved for Door 24 | TBA | 2026-12-24 | TBA | Upcoming |

**Ready · Verified (Live TabPFN-4)** means the door has a committed **live
hosted TabPFN-4 API** benchmark on the official chronological splits
(`results/metrics.json` declares `meta.execution_mode = "live"` and
`meta.live_tabpfn_used = true`), unit tests under `tests/`, KC Terminal ECharts
PNGs + interactive HTMLs, and a final README + 60–120 s video script. All five
doors authenticated through `tabpfn-client >= 0.11.2`
(`TabPFNClassifier(model_path="v4_default")`, or hosted `TabPFNRel(model="client")`
in Door 15) using `TABPFN_TOKEN` from the gitignored repository-root `.env`
(`python-dotenv`; `TABPFN_API_KEY` accepted as fallback; credentials are never
logged or committed). Zero credentials are committed. The seeded
`--offline-demo` path (sklearn surrogates on the same official splits, < 15 s)
remains available for credential-free checks; when live results exist it writes
`results/metrics_offline_demo.json` and never overwrites live artifacts.
Wall-clock timings are kept outside `metrics.json` where charts depend on them
(Door 08 and Door 15 store timings in `results/timing.json`; Door 01 caches
live probabilities in `results/live_cache.npz`). "Upcoming" doors keep the
scaffold; their brief is inserted on opening day using
[`shared/DOOR_PROMPT_TEMPLATE.md`](shared/DOOR_PROMPT_TEMPLATE.md).

---

## Verified results — live TabPFN-4 API

All numbers below are **live hosted TabPFN-4 API results on the official test
splits** (`meta.execution_mode = "live"`, `meta.live_tabpfn_used = true`,
`tabpfn-client 0.11.6`, `model_path = "v4_default"`; Door 15 also runs hosted
`tabpfn-rel 0.0.7`). `python3 shared/security_scan.py --all` reports
`OK — 0 findings`, and all 103 door unit tests plus 3 security-scanner regression tests pass (106 total). The shared API key ended
the session at 657,476 of 5,000,000 credits used (including smoke tests and
prototypes).

| Door | Submission (live mode) | Headline official-test-split result | Artifacts |
| :---: | --- | --- | --- |
| **01** | Go Big — embargoed context scaling `2k → 74,969` + recency `sample_weight` + session bootstrap + step=15 check + selective prediction | Full context 74,579 rows **PR-AUC 0.5013**, **ROC-AUC 0.5294**, Brier **0.2501**, BSS **+0.0000**, Log-Loss 0.6933, ECE 0.0242 (vs HGB PR 0.4933 / ROC 0.5045; LogReg PR 0.4894 / ROC 0.5053, ECE 0.0241). 10k truncation PR 0.4960, BSS −0.0173, ECE 0.0585; high-vol slice 10k → full: PR **0.4707 → 0.4755**, BSS **−0.0310 → −0.0109**, ECE **0.0945 → 0.0464**. Recency arm (half-life 90 sessions chosen on validation) is neutral on test (Brier +0.00016, BSS −0.00066; CIs include 0) → not promoted. Session-cluster bootstrap full−10k BSS Δ +0.0173 (95% CI 0.0025–0.0312), Brier Δ −0.00435 (CI −0.00782 to −0.00064); disjoint step=15 PR-AUC 0.5079, BSS +0.0021; selective prediction shows no monotonic accuracy edge (honest negative). | [`README`](door-01-go-big-tabpfn4/README.md) · [`metrics.json`](door-01-go-big-tabpfn4/results/metrics.json) · [`scaling.png`](door-01-go-big-tabpfn4/results/scaling_auc_vs_rows.png) · [`tail_calibration.png`](door-01-go-big-tabpfn4/results/tail_calibration_reliability.png) |
| **03** | Track B "In the Wild" — fail-closed data gate + 5-round autofit loop + Caruana greedy ensemble + OOS gate + dry-run briefing | Champion **R4 Caruana Greedy Ensemble** (validation-selected weights: `tabpfn4_raw_native` 0.65, `logistic_domain_imputed` 0.20, `lightgbm_domain_native` 0.10, `tabpfn4_domain_native` 0.05; gate R1 and R4 PASS, R2 and R3 FAIL vs R1). Test ROC-AUC **0.6815**, PR-AUC **0.4295**, Brier **0.1668**, BSS **+0.0832**, Log-Loss 0.5107, ECE 0.0404; validation Brier 0.1756 / PR-AUC 0.4599. Latest signal p=0.4166 ≥ 0.1881 → ELEVATED; dry-run audit hash `4c1ae39a…`. Honest limitation: R0 baseline test BSS +0.0876 is marginally higher than R4. | [`README`](door-03-impress-grandmaster/README.md) · [`metrics.json`](door-03-impress-grandmaster/results/metrics.json) · [`session_report.json`](door-03-impress-grandmaster/results/autofit_session_report.json) · [`autofit_progression.png`](door-03-impress-grandmaster/results/autofit_progression.png) |
| **08** | TabPFN-4 Thinking — pooled multi-context Thinking OFF / ON (`micro`, `mini`; no `medium` due to quota) + validation-derived Adaptive Gate + NaN ablation + cluster bootstrap | Pooled test OFF / ON / Hybrid: Brier **0.3228 / 0.3796 / 0.3228**, BSS **−0.1875 / −0.3963 / −0.1875**, ROC-AUC 0.4220 / 0.3712 / 0.4220, PR-AUC 0.2305 / 0.2165 / 0.2305. Validation-derived gate `enabled_horizons = []` routes 0% (honest negative: ON loses validation on all horizons; micro beats mini by 0.000168 validation Brier; medium quoted 2,966,400 credits > 1,600,000 cap). ON test ΔBrier (OFF−ON): 0dte +0.0064, short_swing +0.0921, swing −0.2863 (drift, not tuned). Ablation: native-26 0.3228, active-13 0.3228, median-imputed 0.3187. Wall-clock in `timing.json`: OFF 2.50 s vs ON micro 77.45 s (43× fit, 31× total); Hybrid 3.85 ms per test tick. | [`README`](door-08-tabpfn4-thinking/README.md) · [`metrics.json`](door-08-tabpfn4-thinking/results/metrics.json) · [`timing.json`](door-08-tabpfn4-thinking/results/timing.json) · [`pareto.png`](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.png) · [`regime_delta.png`](door-08-tabpfn4-thinking/results/regime_thinking_delta.png) |
| **10** | Predictive Quant Agent — 25-query router (`LOOKUP`/`PREDICTION`/`AMBIGUOUS`/`ADVERSARIAL_LEAKAGE`) + fail-closed preflight + live TabPFN-4 tool + demo CLI | Live 0DTE test (n=225): ROC-AUC **0.4254**, PR-AUC **0.4261**, Brier **0.2874**, BSS **−0.1576**, Log-Loss 0.7727, ECE 0.1751 — below Logistic Regression (ROC 0.4606, Brier 0.2721) and climatology (Brier 0.2483), honest negative. 15/15 context windows clear P ≥ 0.58 (threshold non-discriminating); top **ES 0DTE W4 P = 0.6941** (90% CI 0.4984–0.8898). 25-query self-authored suite: routing 25/25, LOOKUP 6/6, AMBIGUOUS 6/6, adversarial leakage catch **5/5 = 1.00** vs Unchecked Baseline 8/25 routing and 0/5 catch. LOFO top driver `vix` (mean |ΔP| 0.0198). | [`README`](door-10-best-predictive-agent/README.md) · [`metrics.json`](door-10-best-predictive-agent/results/metrics.json) · [`demo_transcript.json`](door-10-best-predictive-agent/results/demo_transcript.json) · [`agent_output.png`](door-10-best-predictive-agent/results/agent_prediction_output.png) |
| **15** | TabPFN-Rel — 4-table PIT star schema vs single-table vs manual flattening + GBDT vs Manual PIT + TabPFN-4 vs Leaky-Naive-SQL-Join negative control | Clean arms: Manual PIT + TabPFN-4 **PR-AUC 0.4223** (best clean), ROC-AUC 0.6827, Brier 0.1672, BSS +0.0815, ECE 0.0363; Manual Flattening + GBDT PR 0.4174, ROC **0.6953**, Brier **0.1662**, BSS **+0.0870**, 168 glue LOC; Single-Table PR 0.3995, BSS +0.0666, ECE **0.0190**, 3 LOC; hosted TabPFN-Rel live **PR 0.3545, BSS +0.0133, ECE 0.0871** (honest negative on default RPI config, 47.2 s) vs 0.4082 offline surrogate. Red-team Leaky-Naive-SQL-Join inflates ROC-AUC to **0.8234** (+0.1281) and PR-AUC to **0.7043** (+0.2869, BSS +0.3246) — excluded from the decision rule, which selects Manual PIT + TabPFN-4 by highest clean PR-AUC. `gex_microstructure` uses documented PIT proxy columns. | [`README`](door-15-tabpfn-rel/README.md) · [`metrics.json`](door-15-tabpfn-rel/results/metrics.json) · [`timing.json`](door-15-tabpfn-rel/results/timing.json) · [`predictions_test.csv`](door-15-tabpfn-rel/results/predictions_test.csv) · [`rel_vs_gbdt.png`](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.png) |

Per-door reproduction commands are in each `README.md`; `--live` regenerates
the committed numbers (needs Python ≥ 3.10, `tabpfn-client>=0.11.2`,
`tabpfn-rel[api]>=0.0.6` for Door 15, and `TABPFN_TOKEN` in the gitignored
repo-root `.env`). `--offline-demo` is the seeded credential-free fallback
(< 15 s) and writes `results/metrics_offline_demo.json` when live artifacts
already exist, so it never overwrites live results or charts.

---

## End-to-end architecture — The Institutional TabPFN-4 Quant Desk

```mermaid
flowchart LR
    subgraph DATA["1 - Shared PIT Data and Security Kit"]
        D1["door01_go_big.parquet<br/>107,969 ES 1m bars"]
        D8["door08_tabpfn4_thinking.parquet<br/>9 PIT contexts - 12 all-NaN cols"]
        D15["door15_rel_vol_regime.parquet<br/>4,164h ES + VIX term structure"]
        SEC["security_scan.py + CI gate<br/>OK - 0 findings"]
    end

    subgraph LIVE["2 - Hosted TabPFN-4 / TabPFN-Rel API"]
        API["tabpfn-client 0.11.6 - model v4_default<br/>TABPFN_TOKEN from gitignored .env"]
    end

    subgraph DOORS["3 - Five Verified Quant Engines (Live TabPFN-4)"]
        T1["Door 01 - Go Big<br/>74,579-row scaling + recency weight<br/>session bootstrap + step=15 check"]
        T3["Door 03 - Impress the Grandmaster<br/>fail-closed autofit loop + Caruana ensemble<br/>pre-market briefing"]
        T8["Door 08 - Thinking<br/>group_col + group_time_col<br/>Pareto + validation-derived gate"]
        T10["Door 10 - Predictive Agent<br/>25-query router + leakage guardrail<br/>MCP-compatible TabPFN tool"]
        T15["Door 15 - TabPFN-Rel<br/>4-table PIT schema + leaky control<br/>reliability calibration"]
    end

    subgraph OUTPUT["4 - KC Orderflow Terminal and Upcoming Doors"]
        UI["kc_echarts_renderer.py<br/>2x Retina PNG + interactive HTML"]
        UP["Doors 17 - 22 - 24<br/>scaffold + prompt template ready"]
    end

    D1 --> T1
    D8 --> T8
    D8 --> T10
    D15 --> T3
    D15 --> T10
    D15 --> T15
    D1 --> T10
    API --> T1
    API --> T3
    API --> T8
    API --> T10
    API --> T15
    T1 --> UI
    T3 --> UI
    T8 --> UI
    T10 --> UI
    T15 --> UI
    SEC -.-> DOORS
    UI --> UP
```

---

## Quickstart

```bash
git clone https://github.com/maxkru92/Advent-of-tabpfn-2026-KC.git
cd Advent-of-tabpfn-2026-KC
cp .env.example .env          # optional for --offline-demo; add TABPFN_TOKEN for --live; .env is git-ignored
```

Live TabPFN-4 (`tabpfn-client>=0.11.2`; `tabpfn-rel[api]>=0.0.6` for Door 15)
requires **Python ≥ 3.10**. `--offline-demo` needs no API key.

### Option A — uv (recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # numpy, pandas, pyarrow, scikit-learn, lightgbm, playwright, pytest, python-dotenv, tabpfn-client, tabpfn-rel[api]
python shared/security_scan.py
```

### Option B — pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python shared/security_scan.py
```

PNG chart export uses Playwright (`pip install playwright && playwright install chromium`);
an installed Google Chrome is detected automatically. Without a browser, render
interactive HTML only with `python3 shared/kc_echarts_renderer.py --html-only`.

**Live API credentials.** Put your own `TABPFN_TOKEN` (the code also accepts
`TABPFN_API_KEY` as a fallback) in the gitignored repo-root `.env`. Every door
loads it with `python-dotenv`, calls `tabpfn_client.set_access_token(...)` and
fails closed with exit code 2 when the package or credential is missing; it
never prints or commits the credential and never silently falls back to the
offline surrogate. The live path uses the hosted API (`model_path="v4_default"`;
Door 15 also uses hosted `tabpfn-rel`). No local `tabpfn` package or GPU is
required.

### Rebuild the shared assets

```bash
python3 shared/extract_clean_datasets.py      # exports the three Parquet datasets + MANIFEST.json
python3 shared/kc_echarts_renderer.py         # regenerates shared/sample_kc_chart.png + .html
python3 shared/security_scan.py               # must print: OK — 0 findings
```

---

## Repository layout

```text
Advent-of-tabpfn-2026-KC/
├── README.md
├── .env.example                 # optional placeholders only
├── .gitignore                   # secrets, caches, logs, raw data (> 85 MB)
├── pyproject.toml               # uv / PEP 621 dependencies
├── requirements.txt             # pip dependencies
├── .github/workflows/
│   └── security-scan.yml        # CI gate: security_scan.py on push/PR to main
├── shared/
│   ├── kc_echarts_renderer.py   # render_kc_chart(...) -> KC Terminal Card PNG + HTML
│   ├── kc_echarts_theme.js      # KC Orderflow Terminal ECharts theme/tokens/ramps
│   ├── CHART_GUIDELINES.md      # binding chart specification for all agents
│   ├── DOOR_PROMPT_TEMPLATE.md  # prompt template for new doors (17, 22, 24 Dec)
│   ├── extract_clean_datasets.py# read-only cache scan + Parquet exporter + fallback
│   ├── security_scan.py         # regex zero-leakage gate
│   ├── sample_kc_chart.png      # 2× Retina sample (1400×820 px)
│   ├── sample_kc_chart.html     # interactive sample (KC tooltip)
│   ├── vendor/
│   │   ├── echarts.min.js       # Apache ECharts 5.6.0 (inlined into HTML exports)
│   │   └── README.md            # version, license, SHA-256
│   └── datasets/
│       ├── MANIFEST.json        # provenance, schemas, checksums
│       ├── door01_go_big.parquet
│       ├── door08_tabpfn4_thinking.parquet
│       └── door15_rel_vol_regime.parquet
├── tests/                        # security_scan.py regression tests (local .env handling)
├── door-01-go-big-tabpfn4/       # Ready · Verified (Live TabPFN-4) — scaling + recency + bootstrap
├── door-03-impress-grandmaster/  # Ready · Verified (Live TabPFN-4) — autofit loop + ensemble + briefing
├── door-08-tabpfn4-thinking/     # Ready · Verified (Live TabPFN-4) — Thinking Pareto + gate
├── door-10-best-predictive-agent/# Ready · Verified (Live TabPFN-4) — 25-query router + agent CLI
├── door-15-tabpfn-rel/           # Ready · Verified (Live TabPFN-4) — 4-table relational + leaky control
├── door-17-upcoming/
├── door-22-upcoming/
└── door-24-upcoming/
```

All eight door folders share the same scaffold: `README.md`, `pyproject.toml`,
`src/__init__.py`, `data/.gitkeep`, `results/.gitkeep`, `VIDEO_SCRIPT.md`. The five verified doors add submission modules under `src/`, tests under `tests/`,
and committed live results (`results/metrics.json`, `results/*.png`,
`results/*.html`; Door 08 and Door 15 `results/timing.json`; Door 01
`results/live_cache.npz` + `results/live_cache_meta.json`; Door 15
`results/predictions_test.csv` and offline-check `results/metrics_offline_demo.json`
files). Door 15 additionally commits its generated 4-table schema under
`data/relational/`.

---

## Shared data & design kit

### Curated datasets

| Dataset | Door | Rows | Features | Size | Positive rate | Split (train / valid / test) |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `door01_go_big.parquet` | 01 | 107,969 | 20 | 13.154 MB | 0.497 | 74,969 / 16,200 / 16,800 |
| `door08_tabpfn4_thinking.parquet` | 08 | 4,344 | 26 | 0.106 MB | 0.510 | 3,042 / 654 / 648 |
| `door15_rel_vol_regime.parquet` | 15 | 4,164 | 21 | 0.548 MB | 0.254 | 2,915 / 625 / 624 |

All files use Parquet with `zstd` compression and stay well below the 60 MB
per-dataset budget. Targets, features, missingness and SHA-256 checksums are
documented per dataset in [`shared/datasets/MANIFEST.json`](shared/datasets/MANIFEST.json).

### How the export works

`shared/extract_clean_datasets.py` scans neighbouring repositories **read-only**:
it inventories Parquet/DuckDB/snapshot caches, reads the relevant market-data
sources and never writes to them. The manifest recorded this local scan:

- **MDQO_v3_Complete** — 7,955 snapshot Parquet files, 1 DuckDB store, 9 context `.npz` files and 4 compressed minute-bar files; bars and contexts used read-only for Doors 01 and 08.
- **trading suite v12** — hourly ES/VIX/VIX9D/VIX3M CSVs used read-only for Door 15 (account and ledger tables are not touched).
- **Data-Warehouse-KC--main** — no local Parquet/DuckDB data cache; `warehouse/oracle_schema.sql` used as a schema reference.
- **orderflow-terminal** — read-only reference for the KC Orderflow Terminal chart design system; no Parquet/DuckDB caches used for this export.

Anonymization: only derived market features, public instrument symbols
(`ES`, `SPX`, `SPY`), UTC timestamps and binary labels are exported. Account
IDs, client/order IDs, hostnames, absolute local paths and credentials never
enter a dataset.

Point-in-time policy: features use only data available at or before each
timestamp, targets use strictly future bars, and missing values remain `NaN`
(no imputation or zero-filling). Chronological 70/15/15 splits prevent temporal
leakage.

Fallback: if a local cache is missing (for example on a fresh clone), the
exporter builds a deterministic, statistically calibrated synthetic dataset
with the same schema and records `mode: "fallback_synthetic"` in the manifest.
Test it with:

```bash
python3 shared/extract_clean_datasets.py --force-fallback --out-dir /tmp/kc_fallback
```

### KC Orderflow Terminal ECharts design system

All charts in this repository use **Apache ECharts 5.6+** (vendored at
`shared/vendor/echarts.min.js`) and are rendered through
`render_kc_chart(...)` in [`shared/kc_echarts_renderer.py`](shared/kc_echarts_renderer.py).
Matplotlib/Seaborn is no longer used. The binding specification is
[`shared/CHART_GUIDELINES.md`](shared/CHART_GUIDELINES.md).

| Token | Hex | Typical use |
| --- | --- | --- |
| Canvas | `#04080c` | Card / chart canvas |
| Panel | `#0a1218` | Axis / panel background |
| Panel 2 | `#0e1820` | Bottom legend/footer bar |
| Border | `#16242e` | Borders, footer divider, tooltip border |
| Text | `#c8d6dc` | Titles, primary text |
| Muted | `#5a7280` | Subtitles, provenance, axis labels |
| Cyan | `#00e5ff` | TabPFN-4 / primary series |
| Green | `#00ffbb` | Gains / best / positive |
| Red | `#ff0055` | Baseline loss / tail risk / stress |
| Gold | `#d4af37` | Thresholds / cumulative |
| Violet | `#8b5cf6` | Secondary model / feature group |
| Blue | `#3b82f6` | Secondary model / feature group |
| Amber | `#f59e0b` | Warning / secondary highlight |

**Every chart is a KC Terminal Card:**

1. **Top header** — uppercase title with `letter-spacing: .08em`, metric
   subtitle, right-aligned `KRUPP CAPITAL · ADVENT OF TABPFN-4`.
2. **ECharts canvas** — Orderflow Terminal axes (monospace `9px` labels,
   `animation: false`), grid, colour ramps (`divergingRamp`, `cyanRamp`,
   `surfaceCyanRamp`, `ivRamp`) and gold dashed markLine thresholds.
3. **Bottom legend & footer bar** directly under the chart —
   `border-top: 1px solid #16242e`, `background: #0e1820` — with colour
   swatches/line indicators for every series, a one-sentence **Takeaway** and
   right-aligned provenance **`source · rows · metric`**.

Every export produces a **deterministic 2× Retina PNG** (default 700×410 CSS →
1400×820 px) for README embedding and an **interactive, self-contained HTML**
file with the KC tooltip `rgba(6,12,17,0.95)`. Same inputs → byte-identical
outputs.

```python
from shared.kc_echarts_renderer import render_kc_chart

render_kc_chart(
    option,                                   # ECharts 5.6+ option dict
    title="Door 01 · Model comparison",
    subtitle="ROC-AUC on official test split · chronological 70/15/15",
    takeaway="TabPFN-4 beats the logistic baseline while staying calibrated.",
    source="shared/datasets/door01_go_big.parquet",
    rows=16800,
    metric="ROC-AUC (test)",
    out_png="door-01-go-big-tabpfn4/results/benchmark.png",
    out_html="door-01-go-big-tabpfn4/results/benchmark.html",
)
```

Colour semantics: `#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055`
baseline loss/tail risk, `#d4af37` thresholds/cumulative. See
[`shared/CHART_GUIDELINES.md`](shared/CHART_GUIDELINES.md) for the full call
signature, legend rules, templates and checklist. New doors start from
[`shared/DOOR_PROMPT_TEMPLATE.md`](shared/DOOR_PROMPT_TEMPLATE.md).

---

## Submission architecture

Every door follows the same contract:

```text
door-XX-<name>/
├── README.md          # brief, status, dataset, setup, charts, results, limitations
├── VIDEO_SCRIPT.md    # 60–120-second demo script with exact results numbers
├── pyproject.toml     # door package metadata (+ scikit-learn for verified doors)
├── src/               # reproducible code: --live (committed) + --offline-demo fallback
├── tests/             # pytest suite (mocked live path; no real API calls)
├── data/              # .gitkeep — local scratch (Door 15: data/relational/ derived schema)
└── results/           # live metrics.json, timing/cache artifacts, PNG + HTML charts, offline check JSON
```

Shared rules for every submission:

1. **Official split only.** Train on `train`, tune on `validation`, report on `test`. No test-set leakage.
2. **Point-in-time features.** No future bars, no forward-filled labels, no target-derived features.
3. **Baselines included.** Every benchmark number is paired with a naive baseline (constant, logistic regression or gradient boosting).
4. **Calibration matters.** Report at least one proper scoring rule (Brier or log loss) in addition to ranking metrics.
5. **Charts use the KC Terminal design system.** Render every chart with `render_kc_chart(...)`; commit deterministic `results/*.png` (2× Retina) plus `results/*.html`, keep the mandatory bottom legend, takeaway and provenance, and follow `shared/CHART_GUIDELINES.md`. Matplotlib/Seaborn is not allowed.
6. **Datasets stay central.** Door folders reference `shared/datasets/`; do not duplicate raw data into door folders.
7. **Security scan passes.** `python3 shared/security_scan.py` must print `OK — 0 findings` before every commit; the GitHub Actions workflow `.github/workflows/security-scan.yml` enforces the same gate on every push and pull request to `main`.
8. **Video script matches results.** Update `VIDEO_SCRIPT.md` with the final 60–120-second scene plan and only the numbers from `results/`.
9. **Dual-mode execution with live-committed results.** Every verified door commits genuine `--live` hosted results (`results/metrics.json` declares `meta.execution_mode = "live"` and `meta.live_tabpfn_used = true`, using `tabpfn-client >= 0.11.2` with `model_path="v4_default"` or `tabpfn-rel` in Door 15; auth via the gitignored `.env`; fails closed without package or credential; no silent fallback). The seeded `--offline-demo` path (< 15 s, sklearn surrogates on the official splits) stays runnable for credential-free checks and writes `results/metrics_offline_demo.json` when live results exist, so live artifacts are never overwritten. Offline numbers are never presented as live TabPFN-4 API results; measured wall-clock timings live outside deterministic metrics where charts depend on them (Door 08 and Door 15 `results/timing.json`).

---

## Security & zero-leakage

This is a public repository. Treat every commit as public disclosure.

- **`.gitignore`** excludes all `.env` variants (`.env.example` is whitelisted), `.secrets/`, `.cloud-attachments/`, `*.key`, `*.pem`, `__pycache__/`, `.venv/`, `.pytest_cache/`, `*.log`, and raw caches under `data/raw_*` (files above 85 MB must stay local).
- **`.env.example`** contains placeholders only (`TABPFN_TOKEN=your_key_here`, `TABPFN_API_KEY=your_key_here`, `TABPFN_MODEL_PATH=v4_default`, `KC_LOG_LEVEL=INFO`).
- **`shared/security_scan.py`** is a regex pre-commit gate that scans tracked and untracked non-ignored files (and, with `--all`, the working tree excluding local secret files `.env`/`.env.*`, `.secrets/`, `.venv/`, `.cloud-attachments/`) for:
  - real API keys and named secrets (`LSE_KEY`, `LSE_API_KEY`, `TASTYTRADE_*`, `BOT_TOKEN_*`, `KC_DATA_API_KEY`, `*_API_KEY`, `*_SECRET`, `*_TOKEN`, `*_PASSWORD`, and bare `TOKEN` / `SECRET` assignments with opaque values),
  - OAuth/bearer tokens, JWTs, PEM private keys, URL credentials and known token shapes (GitHub, `sk-` API keys, Slack, AWS, Google, Telegram, Cloudflare),
  - internal/private IPv4 addresses and banned infrastructure subnets,
  - files larger than 85 MB.
- **GitHub Actions CI gate** — [`.github/workflows/security-scan.yml`](.github/workflows/security-scan.yml) runs `python3 shared/security_scan.py` on every `push` and `pull_request` to `main`; any finding fails the build immediately.

```bash
python3 shared/security_scan.py            # scan what would be committed
python3 shared/security_scan.py --all      # scan the whole working tree
```

The scanner never prints full secret values; findings are masked and return a
non-zero exit code. The repository is expected to report `0 findings`.

---

## Disclaimer

This repository is an independent research and education project by Krupp
Capital. It is not affiliated with Prior Labs (the developer of TabPFN). All
datasets are derived, anonymized research samples; nothing here is investment
advice or a solicitation to trade. Do not redistribute raw exchange data or
third-party credentials.
