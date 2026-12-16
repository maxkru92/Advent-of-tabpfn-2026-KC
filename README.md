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
| **01** | [`door-01-go-big-tabpfn4/`](door-01-go-big-tabpfn4/README.md) | Go Big with TabPFN-4 — embargoed context scaling (2k → 74,969) on ES intraday | [`door01_go_big.parquet`](shared/datasets/door01_go_big.parquet) | — | 2026-12-22 | Ready · Verified |
| **03** | [`door-03-impress-grandmaster/`](door-03-impress-grandmaster/README.md) | Impress the Grandmaster — Track B "In the Wild": fail-closed autofit loop + pre-market briefing | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) (primary) · [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) (supporting) | — | 2026-12-24 | Ready · Verified |
| **08** | [`door-08-tabpfn4-thinking/`](door-08-tabpfn4-thinking/README.md) | TabPFN-4 Thinking — Thinking OFF/ON + Adaptive Hybrid Gate across 9 contexts | [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) | — | 2026-12-29 | Ready · Verified |
| **10** | [`door-10-best-predictive-agent/`](door-10-best-predictive-agent/README.md) | Best Predictive Agent — router, preflight guardrail, TabPFN tool and demo CLI | [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) · [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) | — | 2026-12-31 | Ready · Verified |
| **15** | [`door-15-tabpfn-rel/`](door-15-tabpfn-rel/README.md) | TabPFN REL — 4-table relational schema vs manual flattening + GBDT | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) | — | 2027-01-05 | Ready · Verified |
| **17** | [`door-17-upcoming/`](door-17-upcoming/README.md) | Reserved for Door 17 | TBA | 2026-12-17 | TBA | Upcoming |
| **22** | [`door-22-upcoming/`](door-22-upcoming/README.md) | Reserved for Door 22 | TBA | 2026-12-22 | TBA | Upcoming |
| **24** | [`door-24-upcoming/`](door-24-upcoming/README.md) | Reserved for Door 24 | TBA | 2026-12-24 | TBA | Upcoming |

**Ready · Verified** means the door has a reproducible offline-demo benchmark,
unit tests under `tests/`, `results/metrics.json`, KC Terminal ECharts PNGs +
interactive HTMLs, and a final README + 60–120 s video script. All five
verified submissions were produced on the official chronological splits with
seeded **offline-demo surrogates** (`meta.execution_mode =
"offline_demo"`, `meta.live_tabpfn_used = false`) because no `tabpfn` package or
`TABPFN_API_KEY` is available in the build environment; every door implements a
real `--live` TabPFN-4 path that fails closed without credentials and is covered
by mocked unit tests. Model fits, predictions, transcripts and chart layouts are
deterministic given the seeds and inputs; measured latency/runtime fields in
`results/metrics.json` vary slightly across reruns (Door 08's Pareto chart plots
measured latency). "Upcoming" doors keep the scaffold; their brief is
inserted on opening day using [`shared/DOOR_PROMPT_TEMPLATE.md`](shared/DOOR_PROMPT_TEMPLATE.md).

---

## Verified results — offline-demo benchmark

All numbers below are **offline-demo surrogate results on the official test
splits** (not live TabPFN-4 API results). `python3 shared/security_scan.py --all`
reports `OK — 0 findings`, and all 78 door unit tests pass.

| Door | Submission (mode) | Headline test-split result | Artifacts |
| :---: | --- | --- | --- |
| **01** | Go Big — embargoed context scaling `2k → 74,969` (HGB surrogate + HGB/LogReg baselines) | Full context PR-AUC **0.5010**, Brier Skill Score **−0.0024**, ECE 0.0295 vs 10k PR-AUC 0.4864 / BSS −0.0989. High-vol stress slice 10k → full: PR-AUC **0.4636 → 0.5081**, BSS **−0.1711 → −0.0036**, ECE **0.1819 → 0.0443**. Baselines: HGB PR-AUC 0.4933, LogReg PR-AUC 0.4894 (best ECE 0.0241). | [`README`](door-01-go-big-tabpfn4/README.md) · [`metrics.json`](door-01-go-big-tabpfn4/results/metrics.json) · [`scaling.png`](door-01-go-big-tabpfn4/results/scaling_auc_vs_rows.png) · [`tail_calibration.png`](door-01-go-big-tabpfn4/results/tail_calibration_reliability.png) |
| **03** | Track B "In the Wild" — fail-closed data gate + 5-round autofit + OOS gate + dry-run briefing | Champion **R2 Domain Feature Engineering** (R1, R2 pass gate; R3, R4 blocked on validation PR-AUC). Test ROC-AUC **0.6641**, PR-AUC **0.4115**, Brier **0.1691**, BSS **+0.0710**, Log-Loss 0.5185, ECE 0.0435. Dry-run audit hash `0bf4faed…`; latest signal 0.3350 ≥ 0.2647 → ELEVATED. | [`README`](door-03-impress-grandmaster/README.md) · [`metrics.json`](door-03-impress-grandmaster/results/metrics.json) · [`session_report.json`](door-03-impress-grandmaster/results/autofit_session_report.json) · [`autofit_progression.png`](door-03-impress-grandmaster/results/autofit_progression.png) |
| **08** | TabPFN-4 Thinking — Thinking OFF / ON / Adaptive Hybrid Gate by horizon | OFF / ON / Hybrid: Brier **0.3157 / 0.2854 / 0.3158**, BSS **−0.1613 / −0.0498 / −0.1619**, ROC-AUC **0.3958 / 0.4261 / 0.4082**. Honest negative result: ON gain concentrates in `swing` (+0.098 Brier) while the 0dte-only gate routes 16.5% of ticks and captures none of the pooled gain (90% target not met). p50 latency 0.73 ms OFF vs 28.5 ms ON; hybrid throughput within 200 ms budget. | [`README`](door-08-tabpfn4-thinking/README.md) · [`metrics.json`](door-08-tabpfn4-thinking/results/metrics.json) · [`pareto.png`](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.png) · [`regime_delta.png`](door-08-tabpfn4-thinking/results/regime_thinking_delta.png) |
| **10** | Predictive Quant Agent — deterministic router (`LOOKUP`/`PREDICTION`/`AMBIGUOUS`) + preflight + explainable TabPFN tool + demo CLI | Router suite **13/13 = 1.00**; 0DTE test slice (n=225) ROC-AUC **0.5734**, PR-AUC **0.5238**, Brier **0.2657**, BSS **−0.0702**, ECE 0.1458. 2/15 0DTE windows clear `P ≥ 0.58`; top **SPY 0DTE W2 P = 0.62** (90% CI 0.42–0.83). Limitation: test Brier is worse than climatology (0.2483) under prevalence drift. | [`README`](door-10-best-predictive-agent/README.md) · [`metrics.json`](door-10-best-predictive-agent/results/metrics.json) · [`demo_transcript.json`](door-10-best-predictive-agent/results/demo_transcript.json) · [`agent_output.png`](door-10-best-predictive-agent/results/agent_prediction_output.png) |
| **15** | TabPFN REL — 4-table star schema vs single-table vs manual flattening + GBDT (18 handcrafted features) | Manual Flattening + GBDT **PR-AUC 0.4174**, BSS **+0.0870**, 168 glue LOC vs TabPFN-Rel **0.4082 / +0.0686 / 7 LOC** vs Single-Table **0.3995 / +0.0666 / 3 LOC**. Decision rule selects Manual Flattening + GBDT; `gex_microstructure` uses documented PIT proxy columns (raw GEX is not in the shared dataset). | [`README`](door-15-tabpfn-rel/README.md) · [`metrics.json`](door-15-tabpfn-rel/results/metrics.json) · [`rel_vs_gbdt.png`](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.png) |

Per-door reproduction commands are in each `README.md` (`--offline-demo` is the
default and runs in under 15 s); add `--live` with TabPFN-4 installed and
`TABPFN_API_KEY` exported to regenerate live numbers.

---

## Quickstart

```bash
git clone https://github.com/maxkru92/Advent-of-tabpfn-2026-KC.git
cd Advent-of-tabpfn-2026-KC
cp .env.example .env          # optional — placeholders only; .env is git-ignored
```

### Option A — uv (recommended)

```bash
uv sync                       # installs numpy, pandas, pyarrow, scikit-learn, playwright, pytest
uv run python shared/security_scan.py
```

### Option B — pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 shared/security_scan.py
```

PNG chart export uses Playwright (`pip install playwright && playwright install chromium`);
an installed Google Chrome is detected automatically. Without a browser, render
interactive HTML only with `python3 shared/kc_echarts_renderer.py --html-only`.

Install TabPFN-4 separately according to its official instructions when a door
needs model inference (for example `uv pip install tabpfn` or `pip install tabpfn`).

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
├── door-01-go-big-tabpfn4/       # Ready · Verified — scaling + tail calibration
├── door-03-impress-grandmaster/  # Ready · Verified — autofit loop + briefing
├── door-08-tabpfn4-thinking/     # Ready · Verified — Thinking Pareto + regime delta
├── door-10-best-predictive-agent/# Ready · Verified — router + agent CLI
├── door-15-tabpfn-rel/           # Ready · Verified — 4-table relational benchmark
├── door-17-upcoming/
├── door-22-upcoming/
└── door-24-upcoming/
```

All eight door folders share the same scaffold: `README.md`, `pyproject.toml`,
`src/__init__.py`, `data/.gitkeep`, `results/.gitkeep`, `VIDEO_SCRIPT.md`. The
five verified doors add submission modules under `src/`, tests under `tests/`,
and committed results (`results/metrics.json`, `results/*.png`,
`results/*.html`); Door 15 additionally commits its generated 4-table schema
under `data/relational/`.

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
├── src/               # reproducible code: --offline-demo default + --live adapter
├── tests/             # pytest suite (offline, seeded, mocked live path)
├── data/              # .gitkeep — local scratch (Door 15: data/relational/ derived schema)
└── results/           # metrics.json, results/*.json, results/*.png, results/*.html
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
9. **Dual-mode execution.** Every verified door runs `--offline-demo` (seeded, < 15 s, sklearn surrogate on the official splits; model outputs are deterministic, measured latency/runtime fields vary slightly) and `--live` (real TabPFN-4 via `tabpfn`/`tabpfn_client`, fails closed without package/key). `results/metrics.json` declares `meta.execution_mode` and `meta.live_tabpfn_used`; offline numbers are never presented as live TabPFN-4 API results.

---

## Security & zero-leakage

This is a public repository. Treat every commit as public disclosure.

- **`.gitignore`** excludes all `.env` variants (`.env.example` is whitelisted), `.secrets/`, `*.key`, `*.pem`, `__pycache__/`, `.venv/`, `*.log`, and raw caches under `data/raw_*` (files above 85 MB must stay local).
- **`.env.example`** contains optional placeholders only (`TABPFN_API_KEY=your_key_here`, `HF_TOKEN=your_token_here`, `KC_LOG_LEVEL=INFO`).
- **`shared/security_scan.py`** is a regex pre-commit gate that scans tracked and untracked non-ignored files for:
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
