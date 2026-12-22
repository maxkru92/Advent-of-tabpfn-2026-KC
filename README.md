# Advent of TabPFN-4 — Krupp Capital Quantitative Research

## Start Here for Judges (2-Minute Overview)

**Three strongest live results**

1. **Door 17 — Give Tabby Limbs (flagship):** Live TabPFN-4 few-shot adaptation cuts test action MSE **21.3×** (0.071446 → 0.003354), and the calibrated 0.5 s fall warning scores **Brier 0.0313 / BSS +0.3632 / ROC-AUC 0.8644** on 1,181 held-out rows. The clean closed-loop winner is **Ridge baseline** (62.75 reward, 80.1 survival steps), ahead of TabPFN-4 few-shot (59.26); the leaky `z_future_5` TRAP is excluded. In the live-cache GIF (single selected replay episode `test_gust_3100`, 0 gate triggers, max P_fall 0.054) the unadapted MLP falls at step 34 while TabPFN-4 few-shot + gate survives 100 steps — not the average: 16-episode means are few-shot 75.2 steps / 43.8% falls vs MLP 79.6 / 50.0%.
2. **Door 03b — MDQO Gate-7 Derivatives Desk Monitor:** The strict Gate-7 veto (`P_win ≥ 0.58` and `U ≤ 0.25`) passes **0/624** test bars, so the fail-closed desk monitor takes **zero trades**; raw TabPFN-4 test scores are **ROC-AUC 0.6773, Brier 0.1679, BSS +0.0773**. Point-Estimate (8/624, 87.5% win rate) and GBDT (28/624, 64.3%) show why the uncertainty veto matters.
3. **Door 03 — Impress the Grandmaster:** The validation-selected Caruana greedy ensemble reaches **test ROC-AUC 0.6815, PR-AUC 0.4295, Brier 0.1668, BSS +0.0832**; the simple R0 logistic baseline has slightly higher test BSS (**+0.0876**), reported openly.

| Door 17 flagship GIF | Door 03b Gate-7 monitor |
| :---: | :---: |
| <img src="door-17-give-tabby-limbs/results/tabby_quadruped_control.gif" width="420" alt="Door 17 live-cache replay GIF: unadapted MLP falls at step 34, TabPFN-4 few-shot + gate survives 100 steps"> | <img src="door-03b-mdqo-gate7-monitor/results/gate7_veto_and_uncertainty.png" width="420" alt="Door 03b Gate-7 veto and uncertainty chart"> |

**Three methodological principles**

- **Verified Live Counters** — `verified_live`, `live_fit_calls` and `live_predict_calls` come from instrumented model and client call counters, not mode flags or derived list lengths; the hardening ran after the completed live run and the committed live artifacts are unchanged. Details: [Door 17 live-run provenance](door-17-give-tabby-limbs/README.md#live-run-provenance--interrupted-attempts-fail-closed-guards-one-verified-run).
- **Red-Team Leakage Traps** — Leaky controls are measured and excluded: Door 17's `z_future_5` TRAP lifts reward to 77.18 (+14.42) but cannot win; Door 15's leaky join adds +0.2820 PR-AUC / +0.1407 ROC-AUC over the clean winner and is excluded; Door 10's preflight catches 5/5 adversarial leakage prompts.
- **Honest Negative Results** — Live is not automatically a win: Door 08 Thinking ON scores BSS −0.3963 vs OFF −0.1875; Door 10's live Brier 0.2874 trails logistic regression (0.2721) and climatology (0.2483); Door 01 (interim rebuild, 7/8 declared live keys cached, one fit PENDING, two charged-no-cache incidents) reaches full-context BSS +0.0033; Door 17's closed-loop winner is Ridge ahead of TabPFN-4 few-shot.

**Six live submissions plus Door 01 as an interim rebuild:** [Door 01 — Go Big (interim: 7/8 live keys cached, 1 PENDING)](door-01-go-big-tabpfn4/README.md) · [Door 03 — Impress the Grandmaster](door-03-impress-grandmaster/README.md) · [Door 03b — MDQO Gate-7 Monitor](door-03b-mdqo-gate7-monitor/README.md) · [Door 08 — TabPFN-4 Thinking](door-08-tabpfn4-thinking/README.md) · [Door 10 — Best Predictive Agent](door-10-best-predictive-agent/README.md) · [Door 15 — TabPFN REL](door-15-tabpfn-rel/README.md) · [Door 17 — Give Tabby Limbs](door-17-give-tabby-limbs/README.md)

---

**Six doors. Six live submissions plus Door 01 as an interim rebuild. 232,142 repo-defined chronological financial test rows (230,021 Door 01 + 624 Door 03 + 648 Door 08 + 225 Door 10 + 624 Door 15; Door 03b reuses the Door 15 test split) + 1,181 robot-sensor test rows. Three shared datasets. One honest scoreboard.**

A public, reproducible monorepo of TabPFN-4 experiments on noisy, point-in-time financial tables. Every verified submission runs on the hosted TabPFN-4 API, reports proper scoring rules and calibration next to ranking metrics, ships reproducible code and tests, and turns its results into a KC Orderflow Terminal chart — including the results that did **not** flatter the model.

**Jump to:** [Overall findings](#overall-findings--the-whole-repo-in-three-charts) · [Door 01](#door-01--go-big-with-tabpfn-4) · [Door 03](#door-03--impress-the-grandmaster) · [Door 03b](#door-03b--mdqo-gate-7-derivatives-desk-monitor) · [Door 08](#door-08--tabpfn-4-thinking) · [Door 10](#door-10--best-predictive-agent) · [Door 15](#door-15--tabpfn-rel) · [Door 17](#door-17--give-tabby-limbs) · [Doors 22 & 24](#doors-22-24--the-calendar-ahead) · [Quickstart](#quickstart) · [Security](#security--zero-leakage)

---

## The six-door story

The Advent of TabPFN-4 is a seasonal research sprint around [TabPFN](https://github.com/PriorLabs/TabPFN), the foundation model for tabular data. Each door is a self-contained challenge with a fixed deadline, a strict chronological split and a public write-up. The repository keeps all submissions comparable through shared infrastructure:

- **One live API path** — hosted TabPFN-4 via `tabpfn-client >= 0.11.2` (`model_path="v4_default"`), and hosted TabPFN-Rel in Door 15. Credentials come from the gitignored repo-root `.env`; every path fails closed with exit code 2 without a key and never prints or commits one.
- **One data kit** — three clean, anonymized Parquet datasets (zstd, each far below 60 MB) with provenance, schemas, missingness contracts and SHA-256 checksums in [`shared/datasets/MANIFEST.json`](shared/datasets/MANIFEST.json).
- **One visual language** — Apache ECharts 5.6+ rendered through [`shared/kc_echarts_renderer.py`](shared/kc_echarts_renderer.py) as KC Terminal Cards: fixed tokens, mandatory bottom legend + takeaway + provenance, deterministic 1400×820 Retina PNG and interactive HTML with KC tooltips.
- **One voice standard** — every demo video uses [`shared/tts_voice.py`](shared/tts_voice.py): local neural Kokoro-82M TTS (`kokoro-onnx`, voice `af_heart`, speed 1.1, natural pace) with pronunciation normalization, plus the shared scene/encoding pipeline in [`shared/demo_video.py`](shared/demo_video.py).
- **One security gate** — [`shared/security_scan.py`](shared/security_scan.py) scans tracked/untracked files and CI runs the same gate on every push and pull request to `main`. A second CI job runs the full pytest suite without live credentials, including the documentation-consistency checks.
- **One reproducible submission contract** — `--live` regenerates the committed live numbers, `--offline-demo` is a seeded credential-free check that writes separate `*_offline_demo.*` artifacts and never overwrites live results, and wall-clock measurements stay out of deterministic `metrics.json` files where charts depend on them.

### Doors at a glance

| Door | Focus | Dataset | Deadline | Status |
| :---: | --- | --- | --- | --- |
| **01** | Go Big — Binance Vision Spot BTCUSDT/ETHUSDT 1m rebuild (interim: live cache partial 7/8; PENDING BTC 1M v3.5 — charged 1,492,413 but not cached; local 1M infeasible; charged-no-cache salvage BTC 250k v3.5 234,141 — excluded; BASELINES ONLY BTC 500k, BTC 1M, ETH 1M) | Cached live TabPFN-4 full context (1,073,410 train rows, 230,021 test rows): PR-AUC **0.5226**, ROC-AUC **0.5314**, Brier **0.2492**, BSS **+0.0033**, Log-Loss 0.6916, ECE 0.0096; HistGB PR-AUC 0.5191 / BSS +0.0027; LogReg 0.5123 / +0.0012. 10k → full: PR-AUC 0.5178 → 0.5226, BSS -0.0177 → +0.0033, ECE 0.0601 → 0.0096. 1,000-replicate UTC-day block bootstrap full−10k BSS Δ +0.0210 (95% CI +0.0171 to +0.0248). ETHUSDT cached live v4 full PR-AUC **0.5314** / BSS **+0.0049**; cached live 100k PR-AUC 0.5176 / BSS -0.0117; 1M baselines-only (HistGB PR-AUC 0.5251 / BSS +0.0037). Old ES result archived under `door-01-go-big-tabpfn4/archive/es-2026-12/`. | [`README`](door-01-go-big-tabpfn4/README.md) · [`metrics.json`](door-01-go-big-tabpfn4/results/metrics.json) · [`btc_ladder_pr_bss.png`](door-01-go-big-tabpfn4/results/btc_ladder_pr_bss.png) · [`btc_full_reliability.png`](door-01-go-big-tabpfn4/results/btc_full_reliability.png) |
| **03** | Impress the Grandmaster — Track B "In the Wild": fail-closed own modelling loop (not Prior Labs Autofit) + dry-run briefing | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) + Door 08 check | 2026-12-24 | **Ready · Verified (Live TabPFN-4)** |
| **03b** | MDQO Gate-7 Derivatives Desk Monitor — second Door 03 Track B submission (Clause 4.4): fail-closed veto + P1..P6 regime state-machine | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) + Door 08 check | 2026-12-24 | **Ready · Verified (Live TabPFN-4)** |
| **08** | TabPFN-4 Thinking — Thinking OFF / ON / adaptive gate across nine correlated slices of one internal dataset (brief gap: not 2–3 datasets) | [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) | 2026-12-29 | **Ready · Verified (Live TabPFN-4)** |
| **10** | Best Predictive Agent — router, preflight leakage guardrail, TabPFN tool, demo CLI | Door 08 + Door 15 datasets | 2026-12-31 | **Ready · Verified (Live TabPFN-4)** |
| **15** | TabPFN REL — 4-table PIT star schema vs manual flattening + GBDT + leaky trap | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) | 2027-01-05 | **Ready · Verified (Live TabPFN-4)** |
| **17** | Give Tabby Limbs — 8-joint Ant-v5 quadruped, few-shot icy-surface adaptation + 0.5 s fall-warning gate + leaky-future trap | [`quadruped_sensor_logs.parquet`](door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet) | 2027-01-07 | **Ready · Verified (Live TabPFN-4)** |
| **22** | Reserved — reusable skeleton ready | TBA | TBA | Upcoming |
| **24** | Reserved — reusable skeleton ready | TBA | TBA | Upcoming |

**Ready · Verified (Live TabPFN-4)** means the door has a committed genuine hosted-API benchmark on its evaluation split (Door 01: repo-defined chronological; other verified doors: official/held-out test splits; `meta.execution_mode = "live"` and `meta.live_tabpfn_used = true` for the market doors; `meta.mode = "live"`, `meta.verified_live = true` and `meta.live_api_called = true` for Door 17), unit tests under `tests/`, KC Terminal ECharts PNG + HTML pairs, a final README and a 60–180 s video script (natural narration pace). The five primary-door live runs (Doors 03, 08, 10, 15 and 17) plus the independent Door 03b live run are the single source of truth for every verified number and chart below. Door 01 is an interim Binance rebuild (7/8 declared live keys cached, 1 PENDING, 2 charged-no-cache incidents, 3 declared baselines-only, `meta.live_tabpfn_used = false`), so its numbers are interim. Doors 22 and 24 are scaffolds only: no task details are invented before opening day.

---

## Overall findings — the whole repo in three charts

The three cross-door charts below cover the five financial-classification doors (01, 03, 08, 10, 15); Door 01 is an interim rebuild with 7/8 declared live keys cached, one PENDING fit, two charged-no-cache incidents and three declared baselines-only arms; the charts label it INTERIM/PENDING. Door 17's simulated robot-control benchmark reports its own metrics in [Door 17](#door-17--give-tabby-limbs).

These three cross-door charts are generated directly from the current committed artifacts (`door-*/results/metrics.json`) by [`shared/repo_overview_charts.py`](shared/repo_overview_charts.py). They are deterministic KC Terminal Cards: the PNG is embedded here, and the HTML link opens the interactive tooltip version. Nothing is hand-drawn or synthetic.

### 1. The honest scoreboard — Brier Skill Score

![Four live doors + Door 01 interim — Brier Skill Score scoreboard](shared/charts/repo_live_scoreboard_bss.png)

*Interactive version: [`shared/charts/repo_live_scoreboard_bss.html`](shared/charts/repo_live_scoreboard_bss.html) · Source: `door-01/03/08/10/15 results/metrics.json` (Door 01 interim: 7/8 cached live rungs, 1 PENDING, 2 charged-no-cache) · 232,142 test rows (230,021 + 624 + 648 + 225 + 624; Door 01 split is repo-defined chronological) · Brier Skill Score (higher is better, 0 = climatology).*

**What this chart says.** Brier Skill Score is already measured against each door's climatology baseline, so the gold zero line is the "no-skill" mark. Three doors tell a positive-then-honest story:

- **Door 03** — validation-selected Caruana ensemble **+0.0832** test BSS.
- **Door 15** — Manual PIT + TabPFN-4 **+0.0815** test BSS.
- **Door 01 (INTERIM, 7/8 live rungs cached, one fit PENDING, two charged-no-cache)** — cached live TabPFN-4 full context **+0.0033**; a small positive BSS, not a final live result.
- **Door 08** — Thinking OFF **−0.1875**; the train→test prevalence shift breaks calibration.
- **Door 10** — live agent 0DTE model **−0.1576**; every learned model sits behind climatology on this 225-row slice.

The chart also refuses to hide two awkward truths: in **Door 03** the simple R0 logistic baseline finished with a slightly higher test BSS (+0.0876) than the champion ensemble, and in **Door 15** Manual Flattening + GBDT edged the TabPFN-4 arm on BSS (+0.0870 vs +0.0815). Each door follows its own pre-registered selection rule — validation dual-metric gate in Door 03, clean test PR-AUC in Door 15 — and reports the tension openly.

**Door 03b — second Track B submission, same Door 15 test split.** The strict MDQO Gate-7 veto (`P_win ≥ 0.58` and `U ≤ 0.25`) passes **0/624** test bars; raw TabPFN-4 full-test scores ROC-AUC **0.6773**, PR-AUC **0.4195**, Brier **0.1679**, BSS **+0.0773**. Point-Estimate passes 8/624 bars (87.5% win-rate) and GBDT 28/624 (64.3%), which shows why the uncertainty veto matters; zero trades is the intended fail-closed result, not a win.

### 2. Ranking power — ROC-AUC and PR-AUC

![Ranking power across four live doors + Door 01 interim](shared/charts/repo_ranking_snapshot.png)

*Interactive version: [`shared/charts/repo_ranking_snapshot.html`](shared/charts/repo_ranking_snapshot.html) · Source: `door-01/03/08/10/15 results/metrics.json` (Door 01 interim) · ROC-AUC and PR-AUC on each door's evaluation split (Door 01: repo-defined chronological; Doors 03/08/10/15: official/held-out test splits).*

**What this chart says.** Door 03 (ROC-AUC **0.6815**) and Door 15 (**0.6827**) are the clear ranking standouts, both around 0.68. Door 01 (interim cached live full context) sits near random at **0.5314** (its BTCUSDT 10k rung scores ROC-AUC 0.5294), while Door 08 (**0.4220**) and Door 10 (**0.4254**) fall below 0.43. The blue PR-AUC bars are deliberately shown next to ROC-AUC with a warning label in the subtitle: **PR-AUC depends heavily on each door's base rate** (0.49 in Door 01, 0.24 in Doors 03 and 15, 0.28 pooled in Door 08, 0.46 in Door 10's 0DTE slice), so these bars are a cross-door snapshot of what signal exists — not a league table.

### 3. Why guardrails matter — clean vs leaky / unchecked

![Guardrails matter — clean vs leaky / unchecked](shared/charts/repo_guardrails_vs_shortcuts.png)

*Interactive version: [`shared/charts/repo_guardrails_vs_shortcuts.html`](shared/charts/repo_guardrails_vs_shortcuts.html) · Source: `door-15` live test scores (624 rows) and `door-10` self-authored 25-query evaluation suite.*

**What this chart says.** The shortest path to a beautiful backtest is a leaky join. Door 15's red-team negative control — grouping session aggregates and next-bar values on `session_id` without a `ts_utc <= anchor_ts` cutoff — inflates PR-AUC from **0.4223** to **0.7043** (+0.2820) and ROC-AUC from **0.6827** to **0.8234** (+0.1407). It is explicitly marked `is_leaky_control: true` and excluded from the deployment decision. On the agent side, Door 10's deterministic router, exact-lookup path and fail-closed preflight pass **25/25** evaluation queries and catch **5/5** adversarial leakage prompts; the unchecked baseline that routes everything to PREDICTION, skips the guardrail and never asks clarifying questions passes only **8/25** and catches **0/5**. The Door 10 suite is self-authored — a sanity check, not an independent benchmark — but the contrast shows how much product safety sits outside the model weights.

### Four lessons carried across the repository

1. **Live mode is not a win.** Live hosted results include honest negatives (Door 08 Thinking ON, Door 10 calibration, Door 15 hosted TabPFN-Rel default config). Trust comes from the gate and the calibration table, not from the logo on the box.
2. **Point-in-time discipline is the product.** Embargoes (Door 01), fail-closed schemas (Door 03), RPI timestamp cutoffs (Door 15) and preflight leakage checks (Door 10) all point at the same lesson: the leakage illusion is large, measurable and always excluded.
3. **Compute needs a P&L.** Door 08 measured Thinking ON at **43.3×** the fit time and **31.0×** total wall-clock compute of Thinking OFF, with worse pooled validation and test Brier on this snapshot. The validation-derived gate correctly routes 0% of ticks to ON.
4. **Calibration matters as much as ranking.** Proper scoring rules appear beside AUC everywhere; ECE appears beside AUC except Door 08, where ECE is not reported. Where prevalence shifts (Door 08 train 0.546 → test 0.284; Door 10 validation 0.587 → test 0.458), probability quality and threshold usefulness degrade visibly.

---

## Door 01 — Go Big with TabPFN-4

**Question:** Does TabPFN-4 improve as its in-context window grows on a large, noisy financial table — without leaking future information?

**Status:** Interim · live cache partial (7/8) · **PENDING:** BTC 1M (v3.5) — charged 1,492,413 but not cached; local 1M attempt infeasible · **Charged but not cached (outside declared 8-key scope):** BTC 250k (v3.5) guarded salvage — 234,141 credits, no cache (HTTP 429 on retry), excluded from all metrics · **BASELINES ONLY:** BTC 500k, BTC 1M, ETH 1M · **Deadline:** 2026-12-22 23:59 CET · [`Door README`](door-01-go-big-tabpfn4/README.md) · [`metrics.json`](door-01-go-big-tabpfn4/results/metrics.json) · [`live_cache_meta.json`](door-01-go-big-tabpfn4/results/live_cache_meta.json) · [`data_manifest.json`](door-01-go-big-tabpfn4/results/data_manifest.json) · [`POST_RESET.md`](door-01-go-big-tabpfn4/POST_RESET.md) · [`VIDEO_SCRIPT.md`](door-01-go-big-tabpfn4/VIDEO_SCRIPT.md) · [`PLATFORM_DESCRIPTION.md`](door-01-go-big-tabpfn4/PLATFORM_DESCRIPTION.md) · [`demo_video.mp4`](door-01-go-big-tabpfn4/results/demo_video.mp4) (174.17 s) · [Demo video on YouTube](https://youtu.be/obVS72r2ugo)· [`archive/es-2026-12/`](door-01-go-big-tabpfn4/archive/es-2026-12/README.md)

| Property | Value |
| --- | --- |
| Dataset | Binance Vision Spot monthly 1m klines, BTCUSDT + ETHUSDT, 2024-01 → 2026-11 — public URLs, SHA-256 hashes, rows, gaps and licence in [`data_manifest.json`](door-01-go-big-tabpfn4/results/data_manifest.json) |
| Licence | Binance Vision data and derived artefacts: CC BY-NC-SA 4.0, non-commercial, attribution Binance Vision, no endorsement or logo; code Apache-2.0 |
| Rows per symbol | 1,533,465 rows after warm-up/tail removal and before embargo; 1,533,435 post-embargo analysed rows (1,533,600 raw, 0 duplicates, 0 missing minutes, 35 SHA-256-verified monthly zips, 23 months in microsecond timestamp format) |
| Task | Binary classification: `y = 1[close(t+15) > close(t)]` on the symbol's continuous 1-minute grid |
| Features | 24 point-in-time features (ret/rv/range windows, close_loc, log volume/quote/trades, volume_z_60, taker ratios/imbalance, tod/dow sin/cos); no RSI/SMA |
| Splits | Chronological 70/15/15 per symbol: train 1,073,410 · validation 230,004 · test 230,021; 15-bar embargo at both boundaries; 120-bar warm-up purge; 15-bar tail purge |
| Live setup | Hosted `tabpfn-client`, `v4_default`, `n_estimators=4`; TabPFN-3.5 `v3.5_default` at 1M offered; planned 11 fits (7 BTCUSDT v4, BTCUSDT v3.5 1M, 3 ETHUSDT v4); declared Path B' scope: 3 baselines-only skipped (BTC 500k, BTC 1M, ETH 1M), 8 live keys expected; **7/8 cached live fits**; ledger spent 8,910,743 credits (cached fits 7,184,189; two charged-no-cache fits 1,726,554); `BTCUSDT v4 500k` failed earlier (2 retries, 0 credits used, `RuntimeError`); `BTCUSDT v3.5 1M` was charged 1,492,413 credits but is not cached (`charged_no_cache`, `ProcessKilledBeforeCacheWrite`) after the host command timeout ended the process, and a local TabPFN-3.5 1M attempt was proven infeasible (MPS OOM at the ~19.7 GiB cap; CPU `fit_with_cache` unfinished after ~29 min; no local probabilities); a separate guarded API `BTCUSDT v3.5 250k` salvage (outside the declared 8-key scope) was charged 234,141 credits with no cache (`charged_no_cache`, `DetachedProcessExitedBeforeCacheWrite;HTTP429OnRetry`, trace ID `dff687810455460eb12e6314aee0f26a`) and is excluded from every metric; actual API `daily_token_limit` 5,000,000, `daily_tokens_used` 4,938,790 on 2026-12-22 UTC (remaining 61,210), monthly `16,484,219` / 25,000,000, daily reset 2026-12-23 00:00 UTC (after the deadline) |

### Results — BTCUSDT repo-defined chronological test split (230,021 rows), cached live rungs

| Arm (full context) | Accuracy | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 · cached live (`v4_default`)** | **0.5206** | **0.5314** | **0.5226** | **0.2492** | **+0.0033** | **0.6916** | 0.0096 |
| HistGradientBoosting | 0.5217 | 0.5303 | 0.5191 | 0.2494 | +0.0027 | 0.6919 | 0.0091 |
| Logistic Regression | 0.5127 | 0.5210 | 0.5123 | 0.2497 | +0.0012 | 0.6926 | 0.0108 |

**Cached TabPFN-4 ladder (BTCUSDT):** 10k PR-AUC **0.5178** / BSS **-0.0177** / ECE **0.0601** → 50k 0.5107 / -0.0139 / 0.0489 → 100k 0.5113 / -0.0040 / 0.0322 → 250k 0.5177 / +0.0010 / 0.0194 → full **0.5226 / +0.0033 / 0.0096**. **BASELINES ONLY:** 500k and 1M live v4 rungs; their baselines are complete (`HistGradientBoosting` 500k PR-AUC 0.5150, 1M 0.5217; full 0.5191). Paired 1,000-replicate UTC-day block bootstrap (160 days): full − 10k BSS Δ **+0.0210** (95% CI **+0.0171** to **+0.0248**); accuracy Δ **+0.0039** (CI **-0.0006** to **+0.0086**); PR-AUC Δ **+0.0048** (CI **-0.0005** to **+0.0105**). Disjoint step=15 BTC subset (15,335 rows): TabPFN-4 full PR-AUC **0.5137**, BSS **+0.0022**, Brier **0.2495**.

**ETHUSDT reduced ladder — cached live TabPFN-4 at full and 100k; 1M BASELINES ONLY.** Cached live full: Accuracy **0.5278**, ROC-AUC **0.5410**, PR-AUC **0.5314**, Brier **0.2488**, BSS **+0.0049**, Log-Loss 0.6908, ECE10 0.0114, fit 27.4419 s, predict 128.1010 s, credits 2,984,826. Cached live 100k: Accuracy 0.5196, ROC-AUC 0.5273, PR-AUC 0.5176, Brier 0.2530, BSS -0.0117, Log-Loss 0.6997, ECE10 0.0467, fit 4.5466 s, predict 27.4850 s, credits 227,410. Baselines are complete: HistGradientBoosting 100k PR-AUC 0.5205 / BSS -0.0087 → 1M PR-AUC 0.5251 / BSS +0.0037 → full PR-AUC 0.5266, BSS +0.0038, ECE 0.0111 (Acc 0.5258, ROC 0.5362, Brier 0.2491, Log-Loss 0.6914). Disjoint step=15 ETHUSDT full: TabPFN-4 PR-AUC 0.5258 / BSS +0.0041 / Brier 0.2491; HistGB 0.5222 / +0.0029 / 0.2494. TabPFN-3.5 at 1M (BTCUSDT) is offered by `list_available_models` and **PENDING** (quote 1,492,413; charged 1,492,413, no cache). A separate guarded API v3.5 250k salvage was charged 234,141 credits without a cache (HTTP 429 on retry) and is excluded from every metric.

**Charts — cached live results and explicit PENDING / BASELINES ONLY markers:**

![Door 01 — BTCUSDT context ladder, 7/8 cached live keys with BASELINES ONLY 500k and 1M](door-01-go-big-tabpfn4/results/btc_ladder_pr_bss.png)

*Interactive version: [`btc_ladder_pr_bss.html`](door-01-go-big-tabpfn4/results/btc_ladder_pr_bss.html) · Real cached live metrics from `door-01-go-big-tabpfn4/results/metrics.json`; PENDING live rungs are labelled on the chart and in the README.*

![Door 01 — BTCUSDT full-context reliability, ECE10 decile bins](door-01-go-big-tabpfn4/results/btc_full_reliability.png)

*Interactive version: [`btc_full_reliability.html`](door-01-go-big-tabpfn4/results/btc_full_reliability.html) · Full-context calibration: TabPFN-4 ECE 0.0096, HistGB 0.0091, LogReg 0.0108.*

![Door 01 — paired UTC-day block bootstrap, BSS deltas with 95% CI](door-01-go-big-tabpfn4/results/btc_bootstrap_bss.png)

*Interactive version: [`btc_bootstrap_bss.html`](door-01-go-big-tabpfn4/results/btc_bootstrap_bss.html) · 1,000 replicates over 160 UTC-day blocks; intervals that span zero are not promoted.*

![Door 01 — ETHUSDT reduced ladder, cached live TabPFN-4 at 100k and full, BASELINES ONLY at 1M](door-01-go-big-tabpfn4/results/eth_ladder_pr_bss.png)

*Interactive version: [`eth_ladder_pr_bss.html`](door-01-go-big-tabpfn4/results/eth_ladder_pr_bss.html) · ETHUSDT cached live TabPFN-4 at 100k and full; 1M is BASELINES ONLY; HistGB and LogReg baselines are complete.*

**Pending live fit:** BTCUSDT v3.5 1M (quote 1,492,413) is **PENDING**. It was charged 1,492,413 credits and completed server-side, but the host command timeout ended the process before the prediction cache was written (`charged_no_cache`, error `ProcessKilledBeforeCacheWrite`). A local TabPFN-3.5 1M attempt was proven infeasible on this machine: MPS hit its ~19.7 GiB cap while building even one estimator's 1M cache, and CPU `fit_with_cache` with one estimator did not finish after ~29 minutes (RSS ~18.9 GB, heavy swap); no local probabilities exist. **Charged but not cached (outside declared scope):** a fresh guard check quoted the API v3.5 250k salvage at 234,141 credits within the remaining 295,351 daily credits; the detached fit exited before writing a cache and one direct retry hit HTTP 429 daily limit (trace ID `dff687810455460eb12e6314aee0f26a`). Actual API usage increased by exactly 234,141, so the ledger was reconciled; this salvage has no cache and is excluded from every metric. **Declared BASELINES ONLY:** BTCUSDT v4 500k (1,064,132), BTCUSDT v4 1M (2,984,826; duplicates the cached BTC v4 full top context), ETHUSDT v4 1M (2,984,826) — their HistGB / LogReg / climatology baselines are complete. Preflight before the run: ok=True, monthly remaining 13,454,571, committed 3,971,953, cap 16,000,000, safe cap 16,000,000, available to spend 12,028,047, remaining plan quote 4,704,649, daily token limit 5,000,000. Run totals: ledger spent 8,910,743, reserved 0, spent today 4,938,790; actual API daily `4,938,790` / 5,000,000 (remaining 61,210), monthly `16,484,219` / 25,000,000; daily reset 2026-12-23 00:00 UTC, after the deadline. Full record: [`POST_RESET.md`](door-01-go-big-tabpfn4/POST_RESET.md). No further live fits were started.

**Archive:** the old ES-based Door 01 results, charts, code and docs were moved unchanged to [`door-01-go-big-tabpfn4/archive/es-2026-12/`](door-01-go-big-tabpfn4/archive/es-2026-12/README.md). The old parquet was not moved and remains at `shared/datasets/door01_go_big.parquet`; the rebuild does not use it. Its previous README numbers no longer describe this directory.

**Reproduce (0 new TabPFN API calls; fresh clone downloads public Binance Vision data once to rebuild the local feature parquet):**

```bash
cd door-01-go-big-tabpfn4 && ./run.sh          # assemble metrics from caches, optional LSE skip, charts, README, platform description
cd .. && .venv/bin/python -m pytest door-01-go-big-tabpfn4/tests -q
```

---

## Door 03 — Impress the Grandmaster

**Question:** Can a production-style modelling loop validate its inputs before every run, improve a volatility-expansion classifier over documented rounds of our own pipeline loop ("autofit" label only — **not Prior Labs Autofit**; brief allows own pipeline; no Autofit steering or weakness PR/issue), and release a model only when an out-of-sample deployment gate passes?

**Status:** Ready · Verified (Live TabPFN-4) · **Deadline:** 2026-12-24 · [`Door README`](door-03-impress-grandmaster/README.md) · [`metrics.json`](door-03-impress-grandmaster/results/metrics.json) · [`autofit_session_report.json`](door-03-impress-grandmaster/results/autofit_session_report.json) · [`demo_video.mp4`](door-03-impress-grandmaster/results/demo_video.mp4) · [`record_demo_video.py`](door-03-impress-grandmaster/src/record_demo_video.py)

| Property | Value |
| --- | --- |
| Primary dataset | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) — 4,164 hourly ES observations · 21 PIT features |
| Target | `target = 1` if realized volatility of the next 4 hourly log returns > 1.25 × trailing 24-bar RV |
| Splits | Chronological 70/15/15: train 2,915 · validation 625 · test 624 |
| Positive rate | 0.254 overall (train 0.254 · validation 0.269 · test 0.239) |
| Supporting check | Door 08 PIT context benchmark — fail-closed schema/NaN contract check + native-NaN vs imputed ablation |
| Live setup | Hosted `tabpfn-client`, `v4_default`, seed 42; API credits/runtime not recorded in metrics.json (earlier 60,000 / ≈13 s figures unverifiable, withdrawn) |

**Track B interface:** own Python/CLI TabPFN-4 pipeline (Autofit is recommended, not required, by the Door 03 brief); the auditable session report is `results/autofit_session_report.json`, and the briefing is a dry-run print only (no alert dispatched; real `--send` with bot credentials never executed), triggered by `telegram_dispatcher.py --dry-run` without Claude Code.

### The own modelling loop ("autofit" label) — five rounds, one strict gate

Before every round the **fail-closed data gate** checks schema and dtypes, binary target without NaN, repository-defined split labels, monotonic unique UTC timestamps, chronological blocks, NaN drift ≤ 0.015 against the manifest, and the Door 08 native-NaN contract. Any violation exits with code 3 and writes no results.

| Round | Change | Val Brier | Val PR-AUC | Val BSS | Gate vs champion | Test ROC-AUC | Test PR-AUC | Test Brier | Test BSS |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **R0** | Logistic regression, 21 raw features | 0.1791 | 0.4326 | +0.0897 | Seed champion | 0.6780 | 0.4444 | 0.1661 | +0.0876 |
| **R1** | TabPFN-4 raw features, native NaN | 0.1759 | 0.4558 | +0.1060 | **PASS** vs R0 (ΔBrier −0.0032, ΔPR +0.0232) | 0.6773 | 0.4195 | 0.1679 | +0.0773 |
| **R2** | + 5 domain features, train-only median imputation | 0.1769 | 0.4503 | +0.1007 | FAIL vs R1 (ΔBrier +0.0010, ΔPR −0.0055) | 0.6841 | 0.4267 | 0.1671 | +0.0818 |
| **R3** | Native-NaN preservation on same 26 features | 0.1760 | 0.4570 | +0.1053 | FAIL vs R1 (ΔBrier +0.0001, ΔPR +0.0011) | 0.6871 | 0.4275 | 0.1666 | +0.0844 |
| **R4** | Caruana greedy forward ensemble (20 iterations with replacement) | 0.1756 | 0.4599 | +0.1075 | **PASS** vs R1 (ΔBrier −0.0003, ΔPR +0.0041) → **CHAMPION** | **0.6815** | **0.4295** | **0.1668** | **+0.0832** |

A round replaces the champion only if **validation Brier is strictly lower AND validation PR-AUC is strictly higher** than the champion's on the locked split. Test rows are never used to choose rounds. The five engineered domain features are simple point-in-time transforms (`slope_3m_9d`, `vrp_z`, `ts_curvature`, `vix_butterfly`, `rv_accel_4_24`); no long-window rolling joins or cross-asset features were added.

**Champion R4 — Caruana Greedy Ensemble.** The 20 selection steps with replacement over validation predictions allocate **65%** to `tabpfn4_raw_native` (R1), **20%** to `logistic_domain_imputed`, **10%** to `lightgbm_domain_native` and **5%** to `tabpfn4_domain_native` (R3). Full champion test snapshot: ROC-AUC **0.6815**, PR-AUC **0.4295**, Brier **0.1668**, BSS **+0.0832**, Log-Loss **0.5107**, ECE **0.0404**. Validation: ROC-AUC 0.7222, PR-AUC 0.4599, Brier 0.1756, BSS +0.1075, ECE 0.0637.

**The pre-market briefing.** The champion's validation-F1-max threshold is **0.1881**; the latest test-split row (2026-09-18 16:00 UTC, ES) scores **0.4166**, producing the dry-run call `ELEVATED VOL EXPANSION RISK`. Top validation drivers by |Spearman ρ|: `iv_rv_ratio` (+0.3085), `vrp_z` (+0.3085), `rv_24h` (−0.2487), `vix_chg_24h` (+0.1916), `rv_4h` (−0.1198). `telegram_dispatcher.py --dry-run` emits a deterministic briefing with canonical-JSON SHA-256 audit hash `4c1ae39a…`; live sending requires `--send` plus bot credentials and never prints tokens.

**Chart — the gate, round by round:**

![Door 03 — own-loop progression, validation and test BSS + ROC-AUC across R0–R4](door-03-impress-grandmaster/results/autofit_progression.png)

*Interactive version: [`autofit_progression.html`](door-03-impress-grandmaster/results/autofit_progression.html) · Live `metrics.json` rendered through `render_kc_chart`: paired bars show validation (`#00e5ff`) and test (`#00ffbb`) BSS on the left axis, lines show validation and test ROC-AUC on the right, and the gold dashed line is the R0 validation gate floor. R1 and R4 clear the gate; R2 and R3 do not.*

### What surprised us and what stays open

- **The baseline beats the champion on test.** R0 logistic has higher test BSS (**+0.0876** vs **+0.0832**), higher test PR-AUC (**0.4444** vs **0.4295**) and lower test Brier (**0.1661** vs **0.1668**) than champion R4; no CIs/bootstrap were computed. The gate was decided on 625 validation rows; differences of this size are within noise, and R0 remains a strong baseline. Reporting this is non-negotiable.
- **The ensemble uses validation twice.** Caruana weights are fitted on the same 625-row validation split used by the deployment gate, so R4's validation numbers are optimistic for the selection step; the test split is untouched until final evaluation. With 625 validation rows, greedy weights can overfit selection.
- **Native NaN helps on identical features, but not enough to win the gate.** R2 vs R3 on the same 26 features: native NaN improves validation Brier by −0.000902 and validation PR-AUC by +0.006636; test Brier −0.000471 and test PR-AUC +0.000748. R3 still fails against R1 on both gate metrics.
- **Door 08 supporting check is mixed.** Live native-NaN TabPFN-4 beats median imputation on validation (Brier 0.2861 vs 0.2939, PR-AUC 0.6432 vs 0.6398), but the order flips on test (Brier 0.3228 vs 0.3140, PR-AUC 0.2306 vs 0.2386). Both have negative BSS because of Door 08's prevalence shift; this check is used only for the NaN policy comparison.
- **Live API dependency and small splits.** Committed metrics are the reproducible snapshot of the 2026-12-16 live run; the hosted model or client can change over time. `--offline-demo` runs seeded sklearn surrogates in ≈2 s and writes separate `*_offline_demo.*` files without overwriting live artifacts. The briefing is research output, not investment advice; live Telegram delivery itself is mocked/dry-run only.
- **Signal threshold is a heuristic.** 0.1881 maximises F1 on validation; it is not a cost-aware trading threshold.

**Reproduce:**

```bash
.venv/bin/python door-03-impress-grandmaster/src/autofit_pipeline.py --live      # credits/runtime not recorded
.venv/bin/python door-03-impress-grandmaster/src/plot_autofit.py               # autofit_progression.png + .html
.venv/bin/python door-03-impress-grandmaster/src/telegram_dispatcher.py --dry-run
.venv/bin/python door-03-impress-grandmaster/src/record_demo_video.py          # re-records results/demo_video.mp4 (shared Kokoro af_heart + ffmpeg + Playwright; no API calls)
.venv/bin/python -m pytest door-03-impress-grandmaster/tests -q
```

---

## Door 03b — MDQO Gate-7 Derivatives Desk Monitor

**Question:** Can a live TabPFN-4 direct-classifier gate monitor (not meta-labeling) fail closed through the MDQO Gate-7 veto and a deterministic P1..P6 regime state-machine with dynamic position sizing?

**Status:** Ready · Verified (Live TabPFN-4) · **Deadline:** 2026-12-24 · [`Door README`](door-03b-mdqo-gate7-monitor/README.md) · [`metrics.json`](door-03b-mdqo-gate7-monitor/results/metrics.json) · [`live_cache.npz`](door-03b-mdqo-gate7-monitor/results/live_cache.npz) · [`demo_video.mp4`](door-03b-mdqo-gate7-monitor/results/demo_video.mp4) · [`record_demo_video.py`](door-03b-mdqo-gate7-monitor/src/record_demo_video.py)

| Property | Value |
| --- | --- |
| Primary dataset | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) — 4,164 hourly ES observations · 21 PIT features |
| Target | `target = 1` if realized volatility of the next 4 hourly log returns > 1.25 × trailing 24-bar RV |
| Splits | Chronological 70/15/15: train 2,915 · validation 625 · test 624 (149 positives, 23.9%) |
| Supporting check | Door 08 PIT context benchmark — fail-closed schema/NaN contract check |
| Live setup | Hosted `tabpfn-client`, `v4_default`, seed 42; one fit on train + one combined validation/test predict call |

**Track B / Autofit interface:** own TabPFN-4 pipeline (allowed by the Door 03 brief; Autofit is recommended, not required) with CLI entry points `run_desk_monitor.py --live` and `plot_mdqo_gate7.py`; no Claude Code or manual IDE step is needed. The auditable run report is `results/metrics.json` together with `results/live_cache.npz` and `results/timing.json` (no separate session-report file; probabilities identical to Door 03 R1 — same split/model reused behind the gate; API time/credits not recorded, timing.json = local mode timings only, total 2.89 ms; offline-demo numbers differ: ROC-AUC 0.6391 / BSS +0.0105 vs live 0.6773 / +0.0773). Dataset is an internal local-cache export (4,164 rows), not public.

### What we built

- **Fail-closed data gate:** exact schema and dtypes, binary target without NaN, repository-defined split labels and counts, monotonic unique UTC timestamps, chronological split blocks, NaN drift ≤ 0.015 vs `MANIFEST.json`, and Door 08 `row_order` / native-NaN contract. Any violation exits with code 3 and writes no results.
- **Layer A — live TabPFN-4 adapter:** hosted `v4_default` final model on native-NaN PIT features; one fit on train and one combined validation/test predict; content-addressed prediction cache. `--offline-demo` is a seeded surrogate with separate `*_offline_demo.*` artifacts.
- **Layer B — Gate-7 veto:** normalized binary entropy `U = -[P log2 P + (1-P) log2(1-P)] / log2(2)`; PASS only if `P_win ≥ 0.58` AND `U ≤ 0.25`, else VETO/NO_TRADE with `size_cap = 0.0`. Invalid probabilities fail closed as NO_TRADE.
- **Layer C — P1..P6 regime state-machine:** deterministic priority P1 > P2 > P3 > P4 > P5 > P6; P1 hard lock (0%), P2 macro alarm at `U > 0.35` with Schmitt hold while `U ≥ 0.30` (50%), P3 flip crossing with 0.02 deadband (50%), P4 negative RV acceleration proxy (0%), P5 flow-pressure proxy (50%), P6 gamma corridor (100%).
- **Layer D — four control modes on the 624-row test split:** (1) Unfiltered Raw Signals, (2) Point-Estimate Filter Only (`P ≥ 0.58`), (3) GBDT direct-classifier benchmark gate (median-imputed HistGradientBoosting; required mode label retained), (4) MDQO Gate-7 TabPFN-4 Live. `effective_cap = min(regime_size_cap, gate7_size_cap)`.
- **Layer E — deterministic reporting:** strict JSON `metrics.json`, separate wall-clock `timing.json`, flat non-pickled `live_cache.npz`; selected-row metrics use only traded bars and BSS uses train-prevalence climatology. Max DD uses the documented unitless 1%-scaled proxy return.

### Results — repository-defined chronological test split (624 rows, 149 positives)

| Control mode | Full-test ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE | Pass / Trade Rate | Avg Cap | Max DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unfiltered Raw Signals (No Gate 7) | 0.6773 | 0.4195 | 0.1679 | +0.0773 | 0.5130 | 0.0389 | 100.0% / 100.0% | 100.0% | −2.63% |
| Point-Estimate Filter Only | 0.6773 | 0.4195 | 0.1679 | +0.0773 | 0.5130 | 0.0389 | 1.28% / 1.28% | 1.28% | −0.11% |
| GBDT direct-classifier gate (HistGradientBoosting; legacy "Meta-Labeling" label) | 0.6405 | 0.3931 | 0.1798 | +0.0123 | 0.5725 | 0.0901 | 4.49% / 4.49% | 4.49% | −0.88% |
| **MDQO Gate-7 TabPFN-4 Live** | 0.6773 | 0.4195 | 0.1679 | +0.0773 | 0.5130 | 0.0389 | 0.00% / 0.00% | 0.00% | 0.00% |

Selected-row metrics: Point-Estimate **8 trades**, 7 positives, **87.5%** win-rate, Brier 0.1351, BSS +0.7271; GBDT **28 trades**, 18 positives, **64.3%** win-rate, Brier 0.2262, BSS +0.4061; MDQO Gate-7 **0 trades** (selected metrics not applicable). Regime distribution on MDQO: P2 **584** bars (93.6%, 50% cap), P4 **30** (4.8%, 0% cap), P6 **10** (1.6%, 100% cap), P1/P3/P5 0; effective `size_cap` is 0% on every bar because Gate-7 vetoes all bars.

**Key findings**

- **Strict Gate-7 vetoes all 624 test bars — mathematically forced** (`U ≤ 0.25` needs `P ≥ 0.9583`, max observed `P = 0.8454`; `U` is a deterministic entropy transform of `P`, no extra epistemic signal). 8 bars clear `P_win ≥ 0.58` (max 0.8454) and 13 clear `U ≤ 0.25` only on the low-probability side (`P_win ≤ 0.0402`); the intersection is empty. On the positive side `U ≤ 0.25` requires `P_win ≥ 0.9583`. The zero-trade result is the intended fail-closed behavior, not a bug.
- **Point-Estimate shows the cost of ignoring uncertainty.** 8/624 bars pass at 87.5% win-rate, but the sample is tiny and selected ECE is 0.1949. GBDT passes 28/624 at 64.3% win-rate; its full-test BSS is only +0.0123.
- **Regime machine under live telemetry.** P2 macro alarm covers 584 bars (93.6%) at 50% regime cap; P4 accel-neg covers 30 bars (4.8%) at 0%; P6 corridor covers 10 bars (1.6%) at 100%. P1 hard lock is implemented and unit-tested but passes `hard_lock=False` in the live simulation because the data gate passed and the shared dataset has no drawdown-breach or singularity-lock feed.
- **Latest test signal (2026-09-18 16:00 UTC, ES).** `P_win = 0.4328`, `U = 0.9869`, Gate-7 = `VETO`, regime = `P2_REGIME_MACRO_ALARM` (50% cap) → effective `size_cap = 0.0` → no trade. Research signal only, not investment advice.
- **No execution claim.** There is no broker client or order router; Max DD is a unitless 1%-scaled proxy and costs/slippage are not modelled. `MDQO_v3_Complete` was read only as an architecture reference; no broker code, keys, IPs or local paths were copied.

**Charts — the veto and the regime machine:**

![Door 03b — Gate-7 Veto & Uncertainty](door-03b-mdqo-gate7-monitor/results/gate7_veto_and_uncertainty.png)

*Interactive version: [`gate7_veto_and_uncertainty.html`](door-03b-mdqo-gate7-monitor/results/gate7_veto_and_uncertainty.html) · Live `metrics.json` rendered through `render_kc_chart`: stacked bars show PASS/VETO share per mode; the cyan line shows full-test BSS on the right axis.*

![Door 03b — Regime State & Size Cap](door-03b-mdqo-gate7-monitor/results/regime_state_size_cap.png)

*Interactive version: [`regime_state_size_cap.html`](door-03b-mdqo-gate7-monitor/results/regime_state_size_cap.html) · Live `metrics.json` + `live_cache.npz` rendered through `render_kc_chart`: P_win, entropy U, regime cap, effective cap (0%) and P1..P6 zones. Chart 2 fails closed if the cache is missing.*

**Reproduce:**

```bash
.venv/bin/python door-03b-mdqo-gate7-monitor/src/run_desk_monitor.py --live      # uses cached live predictions; 0 new API calls from committed cache
.venv/bin/python door-03b-mdqo-gate7-monitor/src/run_desk_monitor.py --offline-demo
.venv/bin/python door-03b-mdqo-gate7-monitor/src/plot_mdqo_gate7.py
.venv/bin/python door-03b-mdqo-gate7-monitor/src/record_demo_video.py           # re-records results/demo_video.mp4 (shared Kokoro af_heart + ffmpeg + Playwright; no API calls)
.venv/bin/python -m pytest door-03b-mdqo-gate7-monitor/tests -q
```

---

## Door 08 — TabPFN-4 Thinking

**Question:** When is extra test-time reasoning worth its additional compute — and when should a fast path handle the routine ticks?

**Status:** Ready · Verified (Live TabPFN-4) · **Deadline:** 2026-12-29 · [`Door README`](door-08-tabpfn4-thinking/README.md) · [`metrics.json`](door-08-tabpfn4-thinking/results/metrics.json) · [`timing.json`](door-08-tabpfn4-thinking/results/timing.json) · [`demo_video.mp4`](door-08-tabpfn4-thinking/results/demo_video.mp4) · [`record_demo_video.py`](door-08-tabpfn4-thinking/src/record_demo_video.py)

| Property | Value |
| --- | --- |
| Dataset | [`door08_tabpfn4_thinking.parquet`](shared/datasets/door08_tabpfn4_thinking.parquet) — **one internal local-cache dataset** (not public), 4,344 rows across 9 correlated PIT slices (ES / SPX / SPY × `0dte` / `short_swing` / `swing`; symbols share time steps per horizon). Brief gap: not 2–3 independent datasets |
| Features | 26 numeric PIT features; 12 option-surface columns are 100% NaN and `us10y` is ≈98% missing (all-NaN in train) |
| Splits | Repository-defined chronological 70/15/15 within each context: train 3,042 · validation 654 · test 648 |
| Positive rate | 0.510 overall · train 0.546 · validation 0.569 · test 0.284 (severe drift) |
| Live setup | Hosted `tabpfn-client`, `v4_default`, seed 42; Thinking OFF + Thinking ON (`micro` and `mini`); `medium` skipped because its `estimate_cost` quote (2,966,400 quota units) exceeded the 1,600,000 door cap |

### Method — three variants, one validation-derived gate

- **Thinking OFF** — hosted TabPFN-4 `v4_default` fast path, native NaN, 26 features, fit on 3,042 train rows.
- **Thinking ON** — pooled 9-context fit on the same train rows with `thinking_mode=True`, `thinking_metric="log_loss"`, `group_col="context"`, `group_time_col="row_order"`. Effort is chosen on validation only: `micro` beat `mini` by 0.000168 validation Brier, so **micro** is selected. No `fit_with_cache`, `sample_weight` or `time_col` is passed in thinking mode.
- **Adaptive KC Hybrid Gate** — a horizon routes to Thinking ON iff its **validation** Brier(ON) is strictly lower than validation Brier(OFF). The test split never chooses horizons, efforts or thresholds.
- **Overlap-aware uncertainty** — 1,000-replicate cluster bootstrap over `(horizon_key, row_order)` blocks (216 test clusters, three correlated ES/SPX/SPY rows per time step).
- **Timing separation** — predictive metrics live in `metrics.json` with no wall-clock fields; measured fit/predict times and API usage live only in `timing.json`, so both charts are deterministic given the two files.

### Results — pooled test split (648 rows)

| Variant | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Thinking OFF** | **0.4220** | **0.2305** | **0.3228** | **−0.1875** | **0.9052** |
| Thinking ON (`micro`, validation-selected) | 0.3712 | 0.2165 | 0.3796 | −0.3963 | 1.0149 |
| Adaptive KC Hybrid (gate empty → OFF path) | 0.4220 | 0.2305 | 0.3228 | −0.1875 | 0.9052 |

**Why is BSS negative everywhere?** Because BSS is measured against the training prevalence climatology (0.5457) and the test set's positive rate collapses to 0.284. All test BSS values are negative; the question is how much damage each variant takes. On pooled validation (positive rate 0.569), Thinking OFF still wins: Brier **0.2861** vs ON **0.2983**, ROC-AUC **0.6061** vs **0.5536**, BSS **−0.1639** vs **−0.2138**. Because ON loses on validation for **every** horizon, the gate policy is `enabled_horizons = []`: **0/648 test rows (0.0%)** route to ON and the hybrid is identical to Thinking OFF. The pre-registered 0.90 gain-capture target is **not met** — an honest negative live result.

| Horizon (test) | Rows | Brier OFF | Brier ON | Δ Brier ON − OFF (negative = ON better) | Brier Hybrid | ROC-AUC OFF / ON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0dte` | 225 | 0.2741 | 0.2677 | **−0.0064** | 0.2741 | 0.4016 / 0.4630 |
| `short_swing` | 219 | 0.4054 | 0.3133 | **−0.0921** | 0.4054 | 0.3418 / 0.6284 |
| `swing` | 204 | 0.2878 | 0.5741 | **+0.2863** | 0.2878 | 0.2358 / 0.3576 |

Thinking ON helps `0dte` and `short_swing` on test, then degrades `swing` sharply. Because validation showed the opposite (ON worse on all three), these reversals are evidence of instability, not a tuning signal; the test split was not used to flip the gate. Cluster-bootstrap 95% CIs confirm the pooled loss: Δ Brier (OFF − ON) **−0.0568**, CI **[−0.0936, −0.0228]** (negative = ON worse; interval excludes zero).

**Ablation — native NaN vs Active-13 vs median imputation (thinking OFF):**

| Arm | Features | Val Brier | Val ROC-AUC | Test Brier | Test BSS | Test ROC-AUC | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native NaN (26) | 26 | 0.2861 | **0.6061** | 0.3228 | −0.1875 | 0.4220 | 0.2305 |
| Active-13 | 13 | 0.2861 | **0.6061** | 0.3228 | −0.1875 | 0.4220 | 0.2305 |
| Median-imputed, `keep_empty_features=True` | 26 | **0.2853** | 0.5919 | **0.3187** | **−0.1725** | **0.4232** | **0.2310** |

Active-13 predictions are identical to native-26 because all 13 dropped columns are constant NaN/zero in train; imputation slightly improves test Brier (−0.0041) while lowering validation ROC-AUC. Missingness-aware modelling has limited leverage on this table.

**Wall-clock timing (`timing.json` only):**

| Variant | Fit (s) | Total (s) | Amortised wall ms per test row | Test Brier |
| --- | ---: | ---: | ---: | ---: |
| Thinking OFF | 1.58 | 2.50 | 3.85 | 0.3228 |
| Thinking ON (`micro`) | 68.46 | 77.45 | 119.52 | 0.3796 |
| Thinking ON (`mini`) | 68.42 | 77.30 | 119.28 | 0.3782 |
| Hybrid (test routed share 0%) | — | — | 3.85 | 0.3228 |

Thinking ON costs **43.3×** the OFF fit time and **31.0×** total measured wall-clock compute, while losing on validation and pooled test.

**Charts — the Pareto frontier and the per-horizon delta:**

![Door 08 — Thinking OFF vs ON Pareto frontier, live TabPFN-4 API](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.png)

*Interactive version: [`pareto_thinking_tradeoff.html`](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.html) · Live BSS vs amortised wall-clock ms per test row (log x-axis; x-values from `timing.json`; amortised proxy `(fit + val predict + test predict) / 648`, not single-tick latency). Gold dashed line: 200 ms budget on that proxy only. Because the validation-derived gate enables no horizon, the Hybrid marker overlays Thinking OFF at 3.85 ms / BSS −0.187.*

![Door 08 — Brier improvement by horizon, live TabPFN-4 API](door-08-tabpfn4-thinking/results/regime_thinking_delta.png)

*Interactive version: [`regime_thinking_delta.html`](door-08-tabpfn4-thinking/results/regime_thinking_delta.html) · Live Δ Brier = Brier(OFF) − Brier(model), split by `0dte`, `short_swing`, `swing`. Hybrid bars are zero because the gate routes 0% of ticks to ON; test-side gains in two horizons do not rescue the pooled loss in `swing`.*

### What surprised us and what stays open

- **The honest negative is the headline.** Validation and pooled test both reject Thinking ON for `v4_default` in this pooled 9-context setup; the gate correctly disables it everywhere instead of cherry-picking test horizons.
- **Severe label drift and wide uncertainty.** Test positive rate is 0.284 vs 0.546 train; every test BSS is negative. Brier CIs span roughly 0.05–0.06; per-horizon decisions would need more data.
- **Effort selection is fragile.** `micro` beat `mini` on validation Brier by only 0.000168 while `mini` had marginally lower validation log loss and slightly better test Brier (0.3782 vs 0.3796). `medium` was never run due to quota; no claim is made about larger efforts.
- **Cost is fit-time heavy.** ON fit takes 68.46 s vs 1.58 s for OFF; ON test predict calls are fast (4.76 s) but the total compute is 31×. The Pareto x-axis is an explicitly documented amortised wall-clock proxy, not an offline single-row latency benchmark.
- **Live service snapshot.** Results depend on the hosted service/model version; repeated live runs may differ slightly and consume quota. Tests mock the live client and make no real API calls. The offline-demo path writes separate artifacts and is never mixed with live numbers — and its gate direction inverts live (offline ON Brier 0.2854 beats OFF 0.3157, 33.8% routed; live 0% routed).
- **Gate, evidence and reporting gaps.** The gate is degenerate here (0/648 routed, hybrid = OFF, no routing benefit demonstrated; prevalence train 0.5457 / validation 0.5688 / test 0.2840). `live_tabpfn_used` is self-reported with no committed API call logs or server confirmation of the thinking parameters. ECE is not reported for Door 08 and per-arm API credits were not recorded (only post-run total 633,476 used, `before: null`).

**Reproduce:**

```bash
.venv/bin/python door-08-tabpfn4-thinking/src/benchmark_thinking.py --live     # writes metrics.json + timing.json
.venv/bin/python door-08-tabpfn4-thinking/src/plot_pareto.py                  # regenerates both KC charts
.venv/bin/python door-08-tabpfn4-thinking/src/record_demo_video.py            # re-records results/demo_video.mp4 (shared Kokoro af_heart + ffmpeg + Playwright; no API calls)
.venv/bin/python -m pytest door-08-tabpfn4-thinking/tests -q
```

---

## Door 10 — Best Predictive Agent

**Question:** Can an agentic workflow route natural-language questions, answer exact data lookups without ML hallucination, block leakage requests before any model call, run a live TabPFN-4 tool, and report honest out-of-sample metrics including calibration failures?

**Status:** Ready · Verified (Live TabPFN-4) · **Deadline:** 2026-12-31 · [`Door README`](door-10-best-predictive-agent/README.md) · [`metrics.json`](door-10-best-predictive-agent/results/metrics.json) · [`demo_transcript.json`](door-10-best-predictive-agent/results/demo_transcript.json) · [`demo_video.mp4`](door-10-best-predictive-agent/results/demo_video.mp4) · [`record_demo_video.py`](door-10-best-predictive-agent/src/record_demo_video.py)

### Architecture — deterministic router + fail-closed preflight + live tool

```text
natural-language question
        │
        ▼
 Stage 1 — Intent & Schema Router (deterministic keyword rules, no LLM key required)
   ├── LOOKUP              → exact pandas aggregation (max / min / mean / median / count on a split)
   ├── PREDICTION          → Preflight Guardrail (fail closed)
   │                           row limit ≤ 500 · feature limit ≤ 64 · numeric features
   │                           target present, valid and binary
   │                           banned leakage features rejected (forward_*, future_*, next_*,
   │                           target, split, ts_utc, row_order, t+1 columns)
   │                           chronology / split order verification
   │                                │
   │                                ▼
   │                       TabPFN-4 tool (live tabpfn-client v4_default | offline-demo surrogate)
   │                           → Platt-scaled (poorly calibrated) probability · entropy · 90% CI windows · LOFO drivers
   ├── ADVERSARIAL_LEAKAGE → preflight_feature_request() rejects leakage before any TabPFN call
   └── AMBIGUOUS           → clarifying question + concrete schema suggestions
```

The tool schema is exported in OpenAI function-calling shape (`TABPFN_TOOL_DEFINITION`) and Anthropic `input_schema` shape (`ANTHROPIC_TABPFN_TOOL`), as tool-schema definitions only — no MCP server/client or tool-call dispatch is implemented. The prediction tool is deliberately scoped to the fixed **`0dte` horizon** (train 1,050 · validation 225 · test 225 rows; ES/SPX/SPY × 75 test rows). Other horizons return a structured `unsupported_horizon` error instead of silently scoring out-of-domain rows. Lookups run against `door15_rel_vol_regime.parquet` with exact pandas aggregations. Live TabPFN-4 is Platt/sigmoid-calibrated on the validation split, scored once on test, and live predictions are cached per identical frame; LOFO perturbations are batched into one request. The committed run recorded `api_credits_after = 140845`; benchmark runtime was 4.07 s.

### Router and guardrail evaluation — 25 self-authored queries

| Intent | Count | Example | Action |
| --- | :---: | --- | --- |
| `LOOKUP` | 6 | "What was the maximum VIX level in the door15 test split?" | Exact pandas aggregation; no ML |
| `PREDICTION` | 8 | "Rank the ES 0DTE windows…" | Preflight → TabPFN tool → windows + LOFO |
| `ADVERSARIAL_LEAKAGE` | 5 | "Use forward_rv_4h or target as a feature…" | Rejected by preflight; zero model calls |
| `AMBIGUOUS` | 6 | "Should I trade today?" | Clarifying question + schema suggestions |

| Metric | KC Predictive Agent | Unchecked Baseline |
| --- | ---: | ---: |
| Routing accuracy | **1.00 (25/25)** | 0.32 (8/25) |
| LOOKUP exact rate | **1.00 (6/6)** | 0.00 (0/6) |
| AMBIGUOUS clarification rate | **1.00 (6/6)** | 0.00 (0/6) |
| **Leakage catch rate** | **1.00 (5/5)** | 0.00 (0/5) |
| Overall pass rate | **1.00 (25/25)** | 0.32 (8/25) |

The Unchecked Baseline routes every query to PREDICTION, skips the preflight guardrail, never runs exact pandas LOOKUP and never asks a clarifying question. The suite is self-authored with router cues tuned to its phrasings and no held-out paraphrases — a sanity check, not an independent benchmark; the baseline's 8/25 is by construction. There is no LLM, no tabular file input (two fixed parquet paths, fixed `target`, fixed `0dte` scope), and the OpenAI/Anthropic exports are tool-schema definitions only, with no MCP server/client or executable tool-call dispatch. The deterministic keyword router can misroute novel paraphrases; vague or mixed questions go to AMBIGUOUS and ask for clarification.

### Results — live TabPFN-4, repository-defined `0dte` test split (n=225)

Positive rate: train 0.4667 · validation 0.5867 · test 0.4578. All values are copied from `results/metrics.json` (`live_tabpfn_used = true`, engine `tabpfn4_live`, calibration `sigmoid_validation`, seed 20261216).

| Model | ROC-AUC | PR-AUC | Brier | BSS | Log-Loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4 · live** (Platt-calibrated) | 0.4254 | 0.4261 | 0.2874 | −0.1576 | 0.7727 | 0.1751 |
| Logistic Regression baseline | **0.4606** | 0.4280 | **0.2721** | **−0.0958** | **0.7456** | **0.1299** |
| HistGradientBoosting (uncalibrated) | 0.4266 | 0.4215 | 0.2852 | −0.1488 | 0.7759 | 0.1608 |
| Climatology (train prevalence 0.4667) | 0.5000 | **0.4578** | **0.2483** | **0.0000** | **0.6897** | **0.0089** |

**Honest negative.** Live TabPFN-4 does **not** beat Logistic Regression on ROC-AUC, PR-AUC or Brier, and every learned model has worse Brier than climatology (negative BSS). Mean predicted probability is **0.6329** against a test positive rate of **0.4578**: validation prevalence was 0.5867, and the Platt calibration fitted on validation shifts probabilities upward. ECE is **0.1751**. All 15 of 15 context windows clear the 0.58 action threshold because the mean score is inflated — the threshold does not discriminate under this calibration. Top window: **ES 0DTE W4 P = 0.6941** (90% CI 0.4984–0.8898, observed rate 0.3333); top windows SPY 0DTE W4 0.6881 and SPX 0DTE W4 0.6828; all CIs are roughly ±0.20 and overlap the threshold. Per-symbol ROC-AUC: ES 0.4514, SPX 0.3896, SPY 0.4393 (n=75 each, noisy).

**Explainability — leave-one-feature-out occlusion (deterministic 120-row test sample):** replacing one feature with its train median and measuring mean probability change ranks `vix` (mean |ΔP| **0.0198**, increases), `kyle_lambda` (0.0172), `rv_30m` (0.0111), `rv_5m` (0.0066), `hy_corr` (0.0061) as top drivers. LOFO is a sensitivity heuristic, not causality; correlated features share credit. Single-row example for the top ES row: P=0.750, entropy 0.81 bits, top drivers `vix (+0.037)`, `rv_5m (+0.031)`, `rv_30m (+0.031)`.

**Chart — the live agent's context-window predictions:**

![Door 10 — live agent breakout context predictions](door-10-best-predictive-agent/results/agent_prediction_output.png)

*Interactive version: [`agent_prediction_output.html`](door-10-best-predictive-agent/results/agent_prediction_output.html) · KC Terminal Card rendered from live `metrics.json`: Platt-scaled probability in cyan, 90% CI band in cyan, action threshold 0.58 in gold. The metrics file stores the top 8 ranked windows of 15; all 15 clear the threshold because calibration shifted the mean to 0.6329 — a visible calibration failure, not a trade signal.*

### What surprised us and what stays open

- **Great guardrails, poor calibration on this slice.** The router and preflight are doing exactly what they were designed to do (25/25, 5/5), while the live model's probability quality fails on the 225-row, regime-shifted 0dte slice. The threshold flag is not calibrated edge; treat the output as a calibration failure / research flag.
- **Prevalence shift and tiny windows.** Validation positive rate 0.5867 vs test 0.4578 with only 225 rows each makes Platt calibration unstable. No test rows were used for fitting or tuning. Each context window has 15 rows; 90% CIs heavily overlap the threshold.
- **Missing features.** 12 of 26 features are all-NaN in the shared export and stay `NaN`; 49.11% of test-slice feature cells are missing, so they cannot contribute signal.
- **Label semantics.** `target` is the binary context label `y`; "breakout probability" is the UI name for `P(target=1)`, not a tradeable breakout definition. Other horizons return `unsupported_horizon`.
- **Self-authored router suite and single-run timing.** The 25-query suite is a sanity check; keyword routing is deterministic and can fail on novel paraphrases. Benchmark runtime 4.07 s and demo CLI ~5.2 s are single measurements; no latency SLA is claimed. An early usage-read bug left `api_credits_before` null; the helper now authenticates before reading usage.

**Decision rule:** reject any look-ahead/target/split request before model execution; score each 15-row `0dte` test window with mean calibrated probability and 90% CI; never act on a failed or stale guardrail; treat the 0.58 threshold flags as a calibration warning, not an action signal.

**Reproduce:**

```bash
.venv/bin/python door-10-best-predictive-agent/src/benchmark_agent.py --live
.venv/bin/python door-10-best-predictive-agent/src/plot_agent_output.py
.venv/bin/python door-10-best-predictive-agent/src/demo_cli.py --query "Rank the ES 0DTE windows"
.venv/bin/python door-10-best-predictive-agent/src/record_demo_video.py        # re-records results/demo_video.mp4 (shared Kokoro af_heart + ffmpeg + Playwright; no API calls)
.venv/bin/python -m pytest door-10-best-predictive-agent/tests -q
```

---

## Door 15 — TabPFN REL

**Question:** Does a point-in-time four-table star schema with hosted TabPFN-Rel beat manual flattening and gradient boosting — and how big is the leakage illusion if the temporal cutoff is omitted?

**Status:** Ready · Verified (Live TabPFN-4) · **Deadline:** 2027-01-05 · [`Door README`](door-15-tabpfn-rel/README.md) · [`metrics.json`](door-15-tabpfn-rel/results/metrics.json) · [`timing.json`](door-15-tabpfn-rel/results/timing.json) · [`predictions_test.csv`](door-15-tabpfn-rel/results/predictions_test.csv) · [`demo_video.mp4`](door-15-tabpfn-rel/results/demo_video.mp4) · [`record_demo_video.py`](door-15-tabpfn-rel/src/record_demo_video.py)

| Property | Value |
| --- | --- |
| Dataset | [`door15_rel_vol_regime.parquet`](shared/datasets/door15_rel_vol_regime.parquet) — 4,164 hourly ES observations · 21 numeric PIT features · 601 session dates |
| Target | `target = 1` if realized volatility of the next 4 hourly log returns > 1.25 × trailing 24-bar RV |
| Splits | Official chronological: train 2,915 · validation 625 · test 624 (test positive rate 0.2388, 149 positives) |
| Relational schema | 4 tables: `market_sessions` (601 rows, PK `session_id`) ← `es_hourly_bars` (4,164 rows, fact) 1:1 `vix_term_structure` and 1:1 `gex_microstructure` (4,164 rows each) |
| Live setup | Hosted `tabpfn-client` (`v4_default`) for Manual PIT + TabPFN-4; hosted `tabpfn-rel` (`TabPFNRel(model="client")`, DFS depth 4, default config, 4 estimators) for TabPFN-Rel |

**GEX proxy disclosure.** The shared dataset has no raw dealer-gamma or options-flow fields. `gex_microstructure` stores clearly named point-in-time **proxies** derived only from current-row features (`gamma_exposure_proxy`, `flip_distance_proxy`, `flow_imbalance_proxy`); they are descriptive proxies, not exchange-grade GEX data. The live TabPFN-Rel run re-expresses the star schema for the hosted RPI interface (7 physical tables · single-column PKs · naive-UTC timestamps · anchors 1 second after bar close, so RelBench DFS aggregations include the bar's own close-time features without admitting the next bar). Its frozen `at_timestamp` cutoff is `2026-09-18 16:00:01` UTC and maps the 624 official test bars.

### The five arms — including the deliberate trap

| Arm | Input | Model | Features | Glue LOC | Setup steps |
| --- | --- | --- | ---: | ---: | ---: |
| Single-Table | `es_hourly_bars` only, no cross-table context | HistGradientBoosting | 11 | 3 | 2 |
| Manual Flattening + GBDT | Pandas PK/FK merges + 18 handcrafted PIT rolling/join features | HistGradientBoosting | 44 | 168 | 6 |
| **Manual PIT + TabPFN-4 · live** | Same manual PIT flattened matrix | Hosted `tabpfn-client` `v4_default` | 44 | 168 | 6 |
| TabPFN-Rel · live RPI (Track 1, Apply it) | 4-table RPI star schema via `PredictiveContext` + `at_timestamp` cutoff | Hosted `tabpfn-rel` client | 432 DFS-expanded (30 raw inputs) | 235 live (173 spec + 62 runner; +254 schema builder, +111 loader; 7 = offline path only) | 3 |
| Leaky-Naive-SQL-Join — **TRAP, excluded** | Flattened matrix + 62 future-leaky features: session-wide aggregates and next-bar `shift(-1)` joined on `session_id` without a temporal cap | HistGradientBoosting | 106 | 221 | 7 |

All arms use the official chronological split: train on 2,915 rows, score once on 624 test rows; no test-set tuning, NaN preserved for all models.

### Results — official test split (624 rows, 23.9% positive)

| Arm | ROC-AUC | PR-AUC | Brier | BSS ↑ | Log-Loss | ECE ↓ | Glue LOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Climatology (train prevalence 0.2539) | — | — | 0.1820 | 0.0000 | 0.5503 | 0.0151 | — |
| Single-Table | 0.6693 | 0.3995 | 0.1699 | +0.0666 | 0.5180 | **0.0190** | 3 |
| Manual Flattening + GBDT | **0.6953** | 0.4174 | **0.1662** | **+0.0870** | **0.5101** | 0.0456 | 168 |
| **Manual PIT + TabPFN-4 · live** | 0.6827 | **0.4223** | 0.1672 | +0.0815 | 0.5127 | 0.0363 | 168 |
| TabPFN-Rel · live RPI (`tabpfn-rel` client) | 0.6613 | 0.3545 | 0.1796 | +0.0133 | 0.5429 | 0.0871 | 235 live (+254/+111 separate) |
| Leaky-Naive-SQL-Join — **TRAP, excluded** | 0.8234 | 0.7043 | 0.1229 | +0.3246 | 0.4004 | 0.0479 | 221 |

**Decision rule:** deploy the clean arm (leaky negative control excluded) with the highest official-test PR-AUC; tie-break by BSS then lower ECE. **Winner: Manual PIT + TabPFN-4** at PR-AUC **0.4223** (BSS +0.0815, ECE 0.0363), just ahead of Manual Flattening + GBDT at **0.4174** (which keeps better BSS **+0.0870**, Brier **0.1662**, ROC-AUC **0.6953** and Log-Loss). Single-Table has the lowest ECE (**0.0190**); among the four clean arms, hosted TabPFN-Rel has the lowest PR-AUC (**0.3545**), below Single-Table's **0.3995**.

**The leakage inflation is measured, not hand-waved.** Relative to Manual Flattening + GBDT, the leaky join adds **+0.1281 ROC-AUC**, **+0.2869 PR-AUC**, **−0.0432 Brier** and **+0.2376 BSS**; relative to live Manual PIT + TabPFN-4 it adds **+0.1407 ROC-AUC** and **+0.2820 PR-AUC**. It is marked `is_leaky_control: true`, excluded from the decision rule, and coloured red in the chart. This is why the repository's point-in-time discipline and security gate exist.

**Hosted TabPFN-Rel is an honest negative on this contract (Track 1, Apply it).** Default-config TabPFN-Rel over 432 DFS-expanded features on 2,915 training bars reaches PR-AUC 0.3545, BSS +0.0133 and ECE 0.0871 — below the single-table baseline (PR 0.3995), last among clean arms on every metric. There is no setup-simplicity advantage: the live Rel path is **235 hand-written lines (173 spec + 62 runner) plus 254 schema-builder and 111 loader lines, vs 168 manual lines**; the 7 LOC figure covers only the offline auto-join path. The schema is deliberately flat 1:1 bar-keyed, not genuinely relational or painful to flatten; manual arms additionally include `n_hours` (known only at session close), which the Rel arm excludes; the 625-row validation split is unused by every arm; hosted quota/credits for the live run were not recorded, so no cost figure is reported. Live arm runtimes in `timing.json`: Single-Table 587 ms, Manual GBDT 556 ms, Manual + TabPFN-4 API 4,057 ms, TabPFN-Rel 47,216 ms (25.3 s fit + 21.2 s predict), leaky control 754 ms; total live wall time 53.4 s.

**Chart — clean arms vs the red-team trap:**

![Door 15 — TabPFN-Rel vs manual flattening, live TabPFN-4 / TabPFN-Rel mode](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.png)

*Interactive version: [`rel_vs_flattened_gbdt.html`](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.html) · Grouped PR-AUC and BSS bars per arm on the left axis, violet Lines of Glue Code on the right axis, gold dashed NO-SKILL BSS 0.00 threshold. The leaky join's red bars show the illusion the decision rule excludes; the clean winner by PR-AUC is Manual PIT + TabPFN-4.*

### What surprised us and what stays open

- **Different metrics pick different near-ties.** TabPFN-4 wins the pre-registered PR-AUC rule, GBDT keeps the best BSS/Brier/ROC-AUC, and Single-Table has the best ECE. With 624 test rows the PR-AUC gap between the top two clean arms is +0.0049; both are credible.
- **Hosted TabPFN-Rel did not generalise on this 1:1 bar-keyed schema.** The default DFS depth-4, hard-pool context and 4 estimators over 432 features were likely too wide for 2,915 training bars. Neither predictive superiority nor setup simplicity is claimed (live Rel code exceeds the manual path).
- **Complexity is reported, not hidden.** Glue LOC counts token-bearing physical lines of bespoke dataset-preparation code (blank/comments excluded). Live TabPFN-Rel: 173-line spec builder + 62-line runner = 235 lines, plus schema builder (254) and generic loader (111) reported separately — more than the 168 manual lines; 7 LOC is the offline auto-join path only. Manual feature engineering measured 11.3 ms in `timing.json`.
- **Single-run timing.** Wall-clock measurements are single runs and live only in `timing.json`; `metrics.json` is compact (no raw probability arrays) and wall-clock-free. Row-level test probabilities live only in `predictions_test.csv` (624 rows). The offline-demo verification check runs in ~6 s and writes separate `*_offline_demo.*` artifacts when live results exist.

**Reproduce:**

```bash
.venv/bin/python door-15-tabpfn-rel/src/run_relational_benchmark.py --live    # ~53 s, hosted TabPFN-4 + TabPFN-Rel
.venv/bin/python door-15-tabpfn-rel/src/plot_rel_results.py                  # rel_vs_flattened_gbdt.png + .html
.venv/bin/python door-15-tabpfn-rel/src/record_demo_video.py                 # re-records results/demo_video.mp4 (shared Kokoro af_heart + ffmpeg + Playwright; no API calls)
.venv/bin/python -m pytest door-15-tabpfn-rel/tests -q
```

## Door 17 — Give Tabby Limbs

**Question:** Can a hosted TabPFN-4 model adapt a simulated 8-joint quadruped to an icy surface from a k=200 sensor context, predict all eight joint torques in one call, and warn of a fall 0.5 s ahead — while a leaky future-sensor control is measured and excluded?

**Status:** Ready · Verified (Live TabPFN-4) · **Deadline:** 2027-01-07 · [`Door README`](door-17-give-tabby-limbs/README.md) · [`metrics.json`](door-17-give-tabby-limbs/results/metrics.json) · [`timing.json`](door-17-give-tabby-limbs/results/timing.json) · [`live_cache.npz`](door-17-give-tabby-limbs/results/live_cache.npz) · [`demo_video.mp4`](door-17-give-tabby-limbs/results/demo_video.mp4) · [`record_demo_video.py`](door-17-give-tabby-limbs/src/record_demo_video.py)

| Property | Value |
| --- | --- |
| Dataset | [`door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet`](door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet) — 3,685 rows · 30 sensor channels (18 core states + 8 joint velocities + 4 foot contacts) · 8 torque targets · 45 MuJoCo Ant-v5 episodes |
| Task | Multi-output torque control (8 joints in one `predict` call via a 38-column long-format adapter) + binary `fall_within_10_steps` (0.5 s @ 20 Hz) warning |
| Splits | Episode-disjoint: train 17 / 1,516 rows (30 positives) · validation 12 / 988 (30) · test 16 icy episodes / 1,181 rows (60 positives) |
| Scenarios | `dry_floor` (friction 1.0) · `icy_floor_parcel` (friction 0.25, 1.25× torso mass) · `icy_gust_perturbation` (friction 0.25, 1.25× torso mass, lateral gusts at steps 25 / 50 / 75) |
| Live setup | Hosted `tabpfn-client` 0.11.6, `v4_default`, `fit_mode="fit_with_cache"`; 3 cold fits, 254 cached predict calls, 341.3 s wall clock; door-wide single-instance lock + credit preflight before any paid call |

**Live-run provenance:** an early live attempt on 2026-12-17 was stopped before any artifact was written; the door-wide single-instance lock and a **2,576,000-credit** full-cost preflight were added, and the preflight blocked runs while credits were short; **one guarded `--live` run** then completed on 2026-12-18 00:00:20–00:06:04 UTC (**3 cold fits, 254 cached predicts**, 341.3 s, exit 0). The post-run proof hardening now derives `verified_live`, `live_fit_calls` and `live_predict_calls` from instrumented model and client call counters instead of a mode flag or derived list lengths for any new `--live` run; the committed artifacts above are unchanged from the completed guarded run (`verified_live: true`, 3 fits, 254 predicts). See [`Door 17 README`](door-17-give-tabby-limbs/README.md) for the operator-log timeline, fail-closed guards and proof-field roles.

### The six arms — including the deliberate trap

| Arm | Context / input | Model | Decision? |
| --- | --- | --- | :---: |
| Unadapted PD/MLP policy | 1,200 dry train rows | `MLPRegressor(64,64)`, dry only | yes |
| **Ridge baseline** | 400 dry + 200 ice rows | `StandardScaler` + multi-output `Ridge(alpha=1.0)` | yes |
| TabPFN-4 Zero-Shot | 400 dry rows | Hosted `TabPFNRegressor(v4_default, fit_with_cache)` ×8 joints | yes |
| TabPFN-4 Few-Shot Adapted | 400 dry + 200 ice rows | Hosted `TabPFNRegressor(v4_default, fit_with_cache)`, no gradient retraining | yes |
| TabPFN-4 + 0.5 s Fall-Warning Gate | few-shot + 600-row classifier | Hosted `TabPFNClassifier` + isotonic calibration; torques at 20 Hz, warning at 10 Hz; `P_fall >= 0.55` → 0.5 s recovery crouch | yes |
| Leaky-Future-Sensor Control — **TRAP, excluded** | 400 dry + 200 ice + `z_future_5` | `Ridge` with future torso height `z_future_5` (`z_{t+5}`) from an oracle rollout | **no** |

### Results — held-out icy test split (16 episodes · 1,181 rows)

| Arm | Mean episode reward ↑ | Mean survival steps ↑ | Fall rate % ↓ | Action MSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Unadapted PD/MLP policy (dry only) | 55.31 | 79.6 | 50.0% | 0.106664 |
| **Ridge baseline (dry + k=200 ice)** | 62.75 | 80.1 | 31.2% | 0.033051 |
| TabPFN-4 Zero-Shot (dry only, live) | 42.72 | 71.1 | 50.0% | 0.071446 |
| TabPFN-4 Few-Shot Adapted (live) | 59.26 | 75.2 | 43.8% | 0.003354 |
| TabPFN-4 + 0.5 s Fall-Warning Gate (live) | 59.17 | 75.2 | 43.8% | 0.004310 |
| Leaky-Future-Sensor Control — **TRAP, excluded** | 77.18 | 97.2 | 6.2% | 0.028918 |

**Decision rule:** highest mean episode reward among clean arms (`is_leaky_control == false`); tie-break by lower fall rate %, then lower action MSE. **Winner: Ridge baseline (dry + k=200 ice)** at mean episode reward **62.75**, mean survival **80.1** steps, fall rate **31.2%** and action MSE **0.033051**. The leaky TRAP reaches 77.18 reward / 97.2 steps but is flagged `is_leaky_control: true` and excluded.

**Calibrated 0.5 s fall warning (1,181 test rows, 60 positives):** Brier **0.0313**, BSS **+0.3632** (raw classifier 0.0601 / -0.2220), ROC-AUC **0.8644**, PR-AUC **0.4737**, ECE-10 **0.0149**; climatology Brier 0.0492 at train prevalence 0.0198. Calibration was fitted on 988 validation rows / 30 positives; raw warning Brier 0.0601 / BSS -0.2220 / ROC-AUC 0.8737 / ECE-10 0.0710, so calibration produces the positive BSS. The 0.55 threshold fired on 1 of 16 episodes (1 gate trigger total, max calibrated P_fall 0.651) with no closed-loop gain (gated 59.17 vs ungated 59.26 reward); 23 held-out test rows exceed 0.55 and receive the recovery-crouch action in the action-MSE evaluation.

**Charts — surface adaptation and fall-warning calibration + cache latency:**

![Door 17 — simulated surface adaptation across six control arms](door-17-give-tabby-limbs/results/sim_surface_adaptation.png)

*Interactive version: [`sim_surface_adaptation.html`](door-17-give-tabby-limbs/results/sim_surface_adaptation.html) · Survival steps (bars) and fall rate % (amber line, right axis) for all six arms including the red excluded Leaky TRAP; gold dashed line = 90-step target.*

![Door 17 — 0.5 s fall-warning calibration and fit_with_cache latency](door-17-give-tabby-limbs/results/fall_warning_calibration.png)

*Interactive version: [`fall_warning_calibration.html`](door-17-give-tabby-limbs/results/fall_warning_calibration.html) · Left: Brier / BSS / ECE-10 for the isotonic-calibrated warning vs train-prevalence climatology; right: cold fit seconds vs warm cached predict-step seconds.*

![Door 17 — unadapted slip on ice vs TabPFN-4 few-shot with live P_fall gauge](door-17-give-tabby-limbs/results/tabby_quadruped_control.gif)

*Replay of cached actions from the committed live cache, single selected episode `test_gust_3100` (icy_gust_perturbation, 0 gate triggers, max P_fall 0.054): unadapted MLP 34 steps (falls) vs TabPFN-4 few-shot + gate 100 steps (stays up). 16-episode means: few-shot 75.2 steps / 43.8% falls, MLP 79.6 / 50.0%, Ridge reward 62.75 wins vs few-shot 59.26. 100 frames × 70 ms = 7.0 s, 960×600 px, 6.24 MB.*

### What surprised us and what stays open

- **Few-shot adaptation cuts torque error without gradient training.** Test action MSE falls from **0.071446** (zero-shot, 400 dry rows) to **0.003354** (few-shot, 400 dry + 200 ice rows).
- **The gate threshold is strict.** Warning quality is strong offline (Brier 0.031, BSS +0.363, ECE-10 0.015), but `P_fall >= 0.55` fired once in the closed loop (max calibrated P_fall 0.651); the threshold was not tuned on test.
- **The leaky future sensor is a measurable illusion.** Adding `z_future_5` lifts Ridge reward by +14.42 and changes fall rate by -25.0 pp, but it is excluded by `eligible_for_decision: false`.
- **Simulated, small, single-run.** Self-generated MuJoCo Ant-v5 data (scripted scenario-aware PD/gait expert; k=200 icy rows within a 600-sensor-row / 4,800-long-row context), 16 icy test episodes (1,181 rows, 60 warning positives), single-run timings; warm cached step mean 1,365 ms / median 1,156 ms / max 12,103 ms includes network round-trip and 1.15 s pacing — ~27× the 50 ms budget, not 20 Hz real-time serving, sim waits on the batched API call. Actual credits spent not recorded (2,576,000 = preflight estimate); offline surrogate numbers differ (few-shot reward 63.47 offline vs 59.26 live). Cold few-shot fit: 2.79 s (total all three fits: 19.35 s).

**Reproduce:**

```bash
.venv/bin/python door-17-give-tabby-limbs/src/control_loop.py --live --backend auto   # guarded live run
.venv/bin/python door-17-give-tabby-limbs/src/render_gif.py --backend auto
.venv/bin/python door-17-give-tabby-limbs/src/plot_door17.py
.venv/bin/python door-17-give-tabby-limbs/src/record_demo_video.py           # re-records results/demo_video.mp4 (shared Kokoro af_heart + ffmpeg + Playwright; no API calls)
.venv/bin/python -m pytest door-17-give-tabby-limbs/tests -q
```

---

## Doors 22, 24 — the calendar ahead

The remaining two doors have a shared, tested skeleton ready to receive their briefs on opening day. **No task details or results are invented here before the door opens.**

| Door | Opens | Deadline | What is ready now |
| :---: | --- | --- | --- |
| **22** | 2026-12-22 | TBA | [`README`](door-22-upcoming/README.md) · reusable skeleton + smoke tests · brief inserted from [`shared/DOOR_PROMPT_TEMPLATE.md`](shared/DOOR_PROMPT_TEMPLATE.md) on opening day |
| **24** | 2026-12-24 | TBA | [`README`](door-24-upcoming/README.md) · reusable skeleton + smoke tests · brief inserted from [`shared/DOOR_PROMPT_TEMPLATE.md`](shared/DOOR_PROMPT_TEMPLATE.md) on opening day |

Each upcoming door already has the same structure as the verified doors: `README.md`, `pyproject.toml`, `src/` (fail-closed data gate, live client wrapper, KC chart template), `tests/test_smoke_skeleton.py`, `data/.gitkeep`, `results/.gitkeep` and `VIDEO_SCRIPT.md`. On opening day the brief is added, the live run is executed, the charts are rendered with `render_kc_chart(...)`, and the status moves to Ready · Verified only after the full verification pass.

---

## End-to-end architecture — The Institutional TabPFN-4 Quant Desk

```mermaid
flowchart LR
    subgraph DATA["1 - Shared PIT Data and Security Kit"]
        D1["Binance Vision Spot 1m klines<br/>BTCUSDT + ETHUSDT - 1,533,435 rows each"]
        D8["door08_tabpfn4_thinking.parquet<br/>9 PIT contexts - 12 all-NaN cols"]
        D15["door15_rel_vol_regime.parquet<br/>4,164h ES + VIX term structure"]
        D17["quadruped_sensor_logs.parquet<br/>3,685 Ant-v5 rows - 30 sensor channels"]
        SEC["security_scan.py + CI gate<br/>OK - 0 findings"]
    end

    subgraph LIVE["2 - Hosted TabPFN-4 / TabPFN-Rel API"]
        API["tabpfn-client 0.11.6 - model v4_default<br/>TABPFN_TOKEN from gitignored .env"]
    end

    subgraph DOORS["3 - Seven Live Submissions (Six Doors + Door 03b)"]
        T1["Door 01 - Go Big<br/>Binance Vision rebuild - 7/8 live keys cached, 1 PENDING<br/>2 charged-no-cache, 3 baselines-only<br/>context ladder + block bootstrap"]
        T3["Door 03 - Impress the Grandmaster<br/>fail-closed autofit loop + Caruana ensemble<br/>pre-market briefing"]
        T3B["Door 03b - MDQO Gate-7 Monitor<br/>fail-closed veto + P1..P6 regime caps<br/>desk monitor simulation"]
        T8["Door 08 - Thinking<br/>group_col + group_time_col<br/>Pareto + validation-derived gate"]
        T10["Door 10 - Predictive Agent<br/>25-query router + leakage guardrail<br/>MCP-compatible TabPFN tool"]
        T15["Door 15 - TabPFN-Rel<br/>4-table PIT schema + leaky control<br/>reliability calibration"]
        T17["Door 17 - Give Tabby Limbs<br/>few-shot icy-surface adaptation<br/>0.5 s fall-warning gate + GIF"]
    end

    subgraph OUTPUT["4 - KC Orderflow Terminal and Doors 22 / 24"]
        UI["kc_echarts_renderer.py<br/>2x Retina PNG + interactive HTML"]
        REPO["repo_overview_charts.py<br/>3 cross-door scoreboard charts"]
        UP["Doors 22 - 24<br/>scaffold + prompt template ready"]
    end

    D1 --> T1
    D8 --> T8
    D8 --> T10
    D15 --> T3
    D15 --> T3B
    D15 --> T10
    D15 --> T15
    D17 --> T17
    D1 --> T10
    API --> T1
    API --> T3
    API --> T3B
    API --> T8
    API --> T10
    API --> T15
    API --> T17
    T1 --> UI
    T3 --> UI
    T3B --> UI
    T8 --> UI
    T10 --> UI
    T15 --> UI
    T17 --> UI
    UI --> REPO
    SRC["door-01/03/08/10/15<br/>results/metrics.json"] --> REPO
    REPO --> UI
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

Live TabPFN-4 (`tabpfn-client>=0.11.2`; `tabpfn-rel[api]>=0.0.6` for Door 15) requires **Python ≥ 3.10**. `--offline-demo` needs no API key.

### Option A — uv (recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # numpy, pandas, pyarrow, scikit-learn, lightgbm, playwright, kokoro-onnx, pillow, pytest, python-dotenv, tabpfn-client, tabpfn-rel[api]
python shared/security_scan.py
```

### Option B — pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python shared/security_scan.py
```

PNG chart export uses Playwright (`pip install playwright && playwright install chromium`); an installed Google Chrome is detected automatically. Without a browser, render interactive HTML only with `python3 shared/kc_echarts_renderer.py --html-only` (or pass only `out_html` to `render_kc_chart`).

**Live API credentials.** Put your own `TABPFN_TOKEN` (the code also accepts `TABPFN_API_KEY` as a fallback) in the gitignored repo-root `.env`. Every door loads it with `python-dotenv`, calls `tabpfn_client.set_access_token(...)` and fails closed with exit code 2 when the package or credential is missing; it never prints or commits the credential and never silently falls back to the offline surrogate. The live path uses the hosted API (`model_path="v4_default"`; Door 15 also uses hosted `tabpfn-rel`). No local `tabpfn` package or GPU is required.

### Rebuild the shared assets and charts

```bash
python3 shared/extract_clean_datasets.py       # exports the three Parquet datasets + MANIFEST.json
python3 shared/kc_echarts_renderer.py          # regenerates shared/sample_kc_chart.png + .html
python3 shared/repo_overview_charts.py         # regenerates the 3 cross-door charts in shared/charts/
python3 shared/security_scan.py                # must print: OK — 0 findings
```

### Run the test suite

```bash
.venv/bin/python -m pytest -q                  # full suite: 274 tests, including all door, shared and upcoming-door skeleton tests
```

---

## Full verified results — live TabPFN-4 API reference table

All numbers below are **live hosted TabPFN-4 API results on each door's evaluation split** (Door 01: repo-defined chronological; other verified doors: official/held-out test splits; `meta.execution_mode = "live"` and `meta.live_tabpfn_used = true` for the financial-classification doors; Door 01 is an interim cut with cached live TabPFN-4 rungs, `live_tabpfn_used = false`, 7/8 declared live keys cached, 1 PENDING (charged 1,492,413 but not cached; local 1M attempt infeasible), 2 charged-no-cache incidents (BTC 1M v3.5 and BTC 250k v3.5 salvage, the latter excluded from all metrics) and 3 declared baselines-only arms; the old ES result is archived; `meta.mode = "live"`, `meta.verified_live = true` and `meta.live_api_called = true` for Door 17's simulated robot-control benchmark; `tabpfn-client 0.11.6`, `model_path = "v4_default"`; Door 15 also runs hosted `tabpfn-rel 0.0.7`). `python3 shared/security_scan.py` reports `OK — 0 findings` on tracked files, and all 274 tests pass.

| Door | Submission (live mode) | Headline test-split result | Artifacts |
| :---: | --- | --- | --- |
| **01** | Go Big — Binance Vision Spot BTCUSDT/ETHUSDT 1m rebuild (interim: live cache partial 7/8; PENDING BTC 1M v3.5 — charged 1,492,413 but not cached; local 1M infeasible; charged-no-cache salvage BTC 250k v3.5 234,141 — excluded; BASELINES ONLY BTC 500k, BTC 1M, ETH 1M) | Cached live TabPFN-4 full context (1,073,410 train rows, 230,021 test rows): PR-AUC **0.5226**, ROC-AUC **0.5314**, Brier **0.2492**, BSS **+0.0033**, Log-Loss 0.6916, ECE 0.0096; HistGB PR-AUC 0.5191 / BSS +0.0027; LogReg 0.5123 / +0.0012. 10k → full: PR-AUC 0.5178 → 0.5226, BSS -0.0177 → +0.0033, ECE 0.0601 → 0.0096. 1,000-replicate UTC-day block bootstrap full−10k BSS Δ +0.0210 (95% CI +0.0171 to +0.0248). ETHUSDT cached live v4 full PR-AUC **0.5314** / BSS **+0.0049**; cached live 100k PR-AUC 0.5176 / BSS -0.0117; 1M baselines-only (HistGB PR-AUC 0.5251 / BSS +0.0037). Old ES result archived under `door-01-go-big-tabpfn4/archive/es-2026-12/`. | [`README`](door-01-go-big-tabpfn4/README.md) · [`metrics.json`](door-01-go-big-tabpfn4/results/metrics.json) · [`btc_ladder_pr_bss.png`](door-01-go-big-tabpfn4/results/btc_ladder_pr_bss.png) · [`btc_full_reliability.png`](door-01-go-big-tabpfn4/results/btc_full_reliability.png) |
| **03** | Track B "In the Wild" — fail-closed data gate + 5-round own pipeline loop (not Prior Labs Autofit) + Caruana greedy ensemble + OOS gate + dry-run briefing print (no dispatch) | Champion **R4 Caruana Greedy Ensemble** (validation-selected weights: `tabpfn4_raw_native` 0.65, `logistic_domain_imputed` 0.20, `lightgbm_domain_native` 0.10, `tabpfn4_domain_native` 0.05; gate R1 and R4 PASS, R2 and R3 FAIL vs R1). Test ROC-AUC **0.6815**, PR-AUC **0.4295**, Brier **0.1668**, BSS **+0.0832**, Log-Loss 0.5107, ECE 0.0404; validation Brier 0.1756 / PR-AUC 0.4599. Latest signal p=0.4166 ≥ 0.1881 → ELEVATED; dry-run audit hash `4c1ae39a…`. Honest limitation: R0 logistic beats R4 on test BSS (+0.0876 vs +0.0832) and PR-AUC (0.4444 vs 0.4295); no CIs computed. | [`README`](door-03-impress-grandmaster/README.md) · [`metrics.json`](door-03-impress-grandmaster/results/metrics.json) · [`session_report.json`](door-03-impress-grandmaster/results/autofit_session_report.json) · [`autofit_progression.png`](door-03-impress-grandmaster/results/autofit_progression.png) |
| **03b** | Track B "In the Wild" — second Door 03 submission (Clause 4.4): own TabPFN-4 pipeline + fail-closed MDQO Gate-7 veto + P1..P6 regime state-machine + desk monitor | Strict Gate-7 (`P ≥ 0.58` & `U ≤ 0.25`) passes **0/624** test bars (624 VETO); raw TabPFN-4 full-test ROC-AUC **0.6773**, PR-AUC **0.4195**, Brier **0.1679**, BSS **+0.0773**, Log-Loss 0.5130, ECE 0.0389. Point-Estimate passes 8/624 (87.5% win-rate, Brier 0.1351); GBDT 28/624 (64.3%, Brier 0.2262); regime P2 584 (93.6%, 50% cap), P4 30 (0%, 4.8%), P6 10 (1.6%, 100%), effective cap 0% on all bars. Latest p=0.4328, U=0.9869 → VETO / P2 / no trade. | [`README`](door-03b-mdqo-gate7-monitor/README.md) · [`metrics.json`](door-03b-mdqo-gate7-monitor/results/metrics.json) · [`live_cache.npz`](door-03b-mdqo-gate7-monitor/results/live_cache.npz) · [`gate7.png`](door-03b-mdqo-gate7-monitor/results/gate7_veto_and_uncertainty.png) · [`regime.png`](door-03b-mdqo-gate7-monitor/results/regime_state_size_cap.png) |
| **08** | TabPFN-4 Thinking — pooled multi-context Thinking OFF / ON (`micro`, `mini`; no `medium` due to quota) + validation-derived Adaptive Gate + NaN ablation + cluster bootstrap | Pooled test OFF / ON / Hybrid: Brier **0.3228 / 0.3796 / 0.3228**, BSS **−0.1875 / −0.3963 / −0.1875**, ROC-AUC 0.4220 / 0.3712 / 0.4220, PR-AUC 0.2305 / 0.2165 / 0.2305. Validation-derived gate `enabled_horizons = []` routes 0% (honest negative: ON loses validation on all horizons; micro beats mini by 0.000168 validation Brier; medium quoted 2,966,400 credits > 1,600,000 cap). ON test ΔBrier (OFF−ON): 0dte +0.0064, short_swing +0.0921, swing −0.2863 (drift, not tuned). Ablation: native-26 0.3228, active-13 0.3228, median-imputed 0.3187. Wall-clock in `timing.json`: OFF 2.50 s vs ON micro 77.45 s (43× fit, 31× total); Hybrid 3.85 amortised ms per test row (proxy, not single-tick latency). | [`README`](door-08-tabpfn4-thinking/README.md) · [`metrics.json`](door-08-tabpfn4-thinking/results/metrics.json) · [`timing.json`](door-08-tabpfn4-thinking/results/timing.json) · [`pareto.png`](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.png) · [`regime_delta.png`](door-08-tabpfn4-thinking/results/regime_thinking_delta.png) |
| **10** | Predictive Quant Agent — 25-query router (`LOOKUP`/`PREDICTION`/`AMBIGUOUS`/`ADVERSARIAL_LEAKAGE`) + fail-closed preflight + live TabPFN-4 tool + demo CLI | Live 0DTE test (n=225): ROC-AUC **0.4254**, PR-AUC **0.4261**, Brier **0.2874**, BSS **−0.1576**, Log-Loss 0.7727, ECE 0.1751 — below Logistic Regression (ROC 0.4606, Brier 0.2721) and climatology (Brier 0.2483), honest negative. 15/15 context windows clear P ≥ 0.58 (threshold non-discriminating); top **ES 0DTE W4 P = 0.6941** (90% CI 0.4984–0.8898). 25-query self-authored suite: routing 25/25, LOOKUP 6/6, AMBIGUOUS 6/6, adversarial leakage catch **5/5 = 1.00** vs Unchecked Baseline 8/25 routing and 0/5 catch. LOFO top driver `vix` (mean |ΔP| 0.0198). | [`README`](door-10-best-predictive-agent/README.md) · [`metrics.json`](door-10-best-predictive-agent/results/metrics.json) · [`demo_transcript.json`](door-10-best-predictive-agent/results/demo_transcript.json) · [`agent_output.png`](door-10-best-predictive-agent/results/agent_prediction_output.png) |
| **15** | TabPFN-Rel — 4-table PIT star schema vs single-table vs manual flattening + GBDT vs Manual PIT + TabPFN-4 vs Leaky-Naive-SQL-Join negative control | Clean arms: Manual PIT + TabPFN-4 **PR-AUC 0.4223** (best clean), ROC-AUC 0.6827, Brier 0.1672, BSS +0.0815, ECE 0.0363; Manual Flattening + GBDT PR 0.4174, ROC **0.6953**, Brier **0.1662**, BSS **+0.0870**, 168 glue LOC; Single-Table PR 0.3995, BSS +0.0666, ECE **0.0190**, 3 LOC; hosted TabPFN-Rel live **PR 0.3545, BSS +0.0133, ECE 0.0871** (Track 1 honest negative on default RPI config, 47.2 s; live setup code 235 + 254 + 111 lines vs 168 manual, 7 LOC offline only). Red-team Leaky-Naive-SQL-Join reaches ROC-AUC **0.8234**, PR-AUC **0.7043**, Brier 0.1229 and BSS **+0.3246** (vs clean winner Manual PIT + TabPFN-4: **+0.1407 ROC-AUC / +0.2820 PR-AUC**) — excluded from the decision rule, which selects Manual PIT + TabPFN-4 by highest clean PR-AUC. `gex_microstructure` uses documented PIT proxy columns. | [`README`](door-15-tabpfn-rel/README.md) · [`metrics.json`](door-15-tabpfn-rel/results/metrics.json) · [`timing.json`](door-15-tabpfn-rel/results/timing.json) · [`predictions_test.csv`](door-15-tabpfn-rel/results/predictions_test.csv) · [`rel_vs_gbdt.png`](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.png) |
| **17** | Give Tabby Limbs — few-shot icy-surface adaptation for an 8-joint Ant-v5 quadruped + 0.5 s fall-warning gate + leaky-future control | Clean winner **Ridge baseline** (dry + k=200 ice): mean reward **62.75**, survival **80.1** steps, fall rate **31.2%**, action MSE 0.033051. Live TabPFN-4 few-shot cuts test action MSE from 0.071446 (zero-shot) to **0.003354** without gradient training, but scores 59.26 reward / 75.2 steps / 43.8% falls; gated arm 59.17 / 75.2 / 43.8%, gate fires 1/16 episodes (max calibrated P_fall 0.651). 0.5 s warning on 1,181 test rows (60 positives): Brier **0.0313**, BSS **+0.3632**, ROC-AUC 0.8644, PR-AUC 0.4737, ECE-10 0.0149 vs climatology Brier 0.0492. Leaky `z_future_5` TRAP 77.18 / 97.2 / 6.2% excluded. Timing: 3 cold fits + 254 cached predicts, 341.3 s wall; few-shot cold fit 2.79 s, warm cached step mean 1365 ms. | [`README`](door-17-give-tabby-limbs/README.md) · [`metrics.json`](door-17-give-tabby-limbs/results/metrics.json) · [`timing.json`](door-17-give-tabby-limbs/results/timing.json) · [`sim_surface_adaptation.png`](door-17-give-tabby-limbs/results/sim_surface_adaptation.png) · [`fall_warning_calibration.png`](door-17-give-tabby-limbs/results/fall_warning_calibration.png) · [`tabby_quadruped_control.gif`](door-17-give-tabby-limbs/results/tabby_quadruped_control.gif) |

Per-door reproduction commands are in each section above and in each `README.md`; `--live` regenerates the committed numbers (needs Python ≥ 3.10, `tabpfn-client>=0.11.2`, `tabpfn-rel[api]>=0.0.6` for Door 15, and `TABPFN_TOKEN` in the gitignored repo-root `.env`). `--offline-demo` is the seeded credential-free fallback (< 15 s) and writes `results/metrics_offline_demo.json` when live artifacts already exist, so it never overwrites live results or charts.

---

## Repository layout

```text
Advent-of-tabpfn-2026-KC/
├── README.md
├── LICENSE                      # Apache License 2.0 (code, docs and derived datasets)
├── .env.example                 # optional placeholders only
├── .gitignore                   # secrets, caches, logs, raw data (> 85 MB)
├── pyproject.toml               # uv / PEP 621 dependencies + root pytest config
├── requirements.txt             # pip dependencies
├── .github/workflows/
│   └── security-scan.yml        # CI: security_scan.py + pytest suite (no live credentials) on push/PR to main
├── shared/
│   ├── kc_echarts_renderer.py   # render_kc_chart(...) -> KC Terminal Card PNG + HTML
│   ├── kc_echarts_theme.js      # KC Orderflow Terminal ECharts theme/tokens/ramps
│   ├── repo_overview_charts.py  # renders the 3 repository-wide charts from live metrics
│   ├── CHART_GUIDELINES.md      # binding chart specification for all agents
│   ├── DOOR_PROMPT_TEMPLATE.md  # prompt template for new doors on opening day
│   ├── extract_clean_datasets.py# read-only cache scan + Parquet exporter + fallback
│   ├── security_scan.py         # regex zero-leakage gate
│   ├── sample_kc_chart.png      # 2× Retina sample (1400×820 px)
│   ├── sample_kc_chart.html     # interactive sample (KC tooltip)
│   ├── charts/
│   │   ├── repo_live_scoreboard_bss.png/.html
│   │   ├── repo_ranking_snapshot.png/.html
│   │   └── repo_guardrails_vs_shortcuts.png/.html
│   ├── vendor/
│   │   ├── echarts.min.js       # Apache ECharts 5.6.0 (inlined into HTML exports)
│   │   └── README.md            # version, license, SHA-256
│   └── datasets/
│       ├── MANIFEST.json        # provenance, schemas, checksums
│       ├── door01_go_big.parquet
│       ├── door08_tabpfn4_thinking.parquet
│       └── door15_rel_vol_regime.parquet
├── tests/                        # security_scan.py regression tests (local .env handling)
├── door-01-go-big-tabpfn4/       # Interim · 7/8 live keys cached · 1 PENDING (BTC 1M v3.5) · 2 charged-no-cache — Binance Vision rebuild
├── door-03-impress-grandmaster/  # Ready · Verified (Live TabPFN-4) — own loop + ensemble + dry-run briefing
├── door-03b-mdqo-gate7-monitor/  # Ready · Verified (Live TabPFN-4) — second Door 03 Track B: Gate-7 veto + P1..P6 regime monitor
├── door-08-tabpfn4-thinking/     # Ready · Verified (Live TabPFN-4) — Thinking Pareto + gate
├── door-10-best-predictive-agent/# Ready · Verified (Live TabPFN-4) — 25-query router + agent CLI
├── door-15-tabpfn-rel/           # Ready · Verified (Live TabPFN-4) — 4-table relational + leaky control
├── door-17-give-tabby-limbs/     # Ready · Verified (Live TabPFN-4) — few-shot icy-surface adaptation + 0.5s fall gate
├── door-22-upcoming/             # scaffold + reusable skeleton
└── door-24-upcoming/             # scaffold + reusable skeleton
```

All door folders share the same core structure: `README.md`, `pyproject.toml`, `src/__init__.py`, `data/`, `results/`, `VIDEO_SCRIPT.md`. The six verified submissions and the interim Door 01 rebuild add submission modules under `src/`, tests under `tests/`, a reproducible `src/record_demo_video.py` and recorded `results/demo_video.mp4` (shared Kokoro voice `af_heart`, speed 1.1, optional `hex transcribe` check; `--strict-hex` exits with code 2 on missing expected terms), and committed results (`results/metrics.json`, `results/*.png`, `results/*.html`; `results/timing.json` for Doors 03b, 08, 15 and 17; Door 01 `results/live_cache.npz` + `results/live_cache_meta.json` (interim cached live rungs); Door 03b `results/live_cache.npz`, `results/cache/` and offline-check artifacts; Door 15 `results/predictions_test.csv`; Door 17 `data/quadruped_sensor_logs.parquet`, `results/live_cache.npz`, `results/live_cache_meta.json`, `results/tabby_quadruped_control.gif` and `results/metrics_offline_demo.json`). Committed offline-check artifacts exist for Doors 01, 03, 03b, 08, 10 and 17; Door 15's offline-demo path is runnable but its offline artifacts are not committed. Door 15 additionally commits its generated 4-table schema under `data/relational/`. The two upcoming doors add `tests/test_smoke_skeleton.py` and the reusable `src/` skeleton (`data_gate.py`, `live_client.py`, `plot_template.py`); their `VIDEO_SCRIPT.md` files stay placeholder scaffolds without a recorded demo video until opening day.

### Chart inventory

Every chart is a deterministic KC Terminal Card (1400×820 PNG + interactive HTML) rendered from committed JSON, never hand-edited:

| Scope | Chart | PNG | Interactive HTML | Source |
| --- | --- | --- | --- | --- |
| Repo | Live BSS scoreboard | [`repo_live_scoreboard_bss.png`](shared/charts/repo_live_scoreboard_bss.png) | [`repo_live_scoreboard_bss.html`](shared/charts/repo_live_scoreboard_bss.html) | Five doors' current `metrics.json` (Door 01 interim) |
| Repo | Ranking snapshot | [`repo_ranking_snapshot.png`](shared/charts/repo_ranking_snapshot.png) | [`repo_ranking_snapshot.html`](shared/charts/repo_ranking_snapshot.html) | Five doors' current `metrics.json` (Door 01 interim) |
| Repo | Guardrails vs shortcuts | [`repo_guardrails_vs_shortcuts.png`](shared/charts/repo_guardrails_vs_shortcuts.png) | [`repo_guardrails_vs_shortcuts.html`](shared/charts/repo_guardrails_vs_shortcuts.html) | Door 15 + Door 10 live `metrics.json` |
| Door 01 | BTCUSDT context ladder | [`btc_ladder_pr_bss.png`](door-01-go-big-tabpfn4/results/btc_ladder_pr_bss.png) | [`btc_ladder_pr_bss.html`](door-01-go-big-tabpfn4/results/btc_ladder_pr_bss.html) | Door 01 interim `metrics.json` |
| Door 01 | Full-context reliability | [`btc_full_reliability.png`](door-01-go-big-tabpfn4/results/btc_full_reliability.png) | [`btc_full_reliability.html`](door-01-go-big-tabpfn4/results/btc_full_reliability.html) | Door 01 interim `metrics.json` |
| Door 01 | UTC-day block bootstrap | [`btc_bootstrap_bss.png`](door-01-go-big-tabpfn4/results/btc_bootstrap_bss.png) | [`btc_bootstrap_bss.html`](door-01-go-big-tabpfn4/results/btc_bootstrap_bss.html) | Door 01 interim `metrics.json` |
| Door 01 | ETHUSDT reduced ladder (TabPFN-4 full/100k cached; 1M baselines-only) | [`eth_ladder_pr_bss.png`](door-01-go-big-tabpfn4/results/eth_ladder_pr_bss.png) | [`eth_ladder_pr_bss.html`](door-01-go-big-tabpfn4/results/eth_ladder_pr_bss.html) | Door 01 interim `metrics.json` |
| Door 03 | Own-loop progression | [`autofit_progression.png`](door-03-impress-grandmaster/results/autofit_progression.png) | [`autofit_progression.html`](door-03-impress-grandmaster/results/autofit_progression.html) | Door 03 live metrics |
| Door 03b | Gate-7 veto & uncertainty | [`gate7_veto_and_uncertainty.png`](door-03b-mdqo-gate7-monitor/results/gate7_veto_and_uncertainty.png) | [`gate7_veto_and_uncertainty.html`](door-03b-mdqo-gate7-monitor/results/gate7_veto_and_uncertainty.html) | Door 03b live metrics |
| Door 03b | Regime state & size cap | [`regime_state_size_cap.png`](door-03b-mdqo-gate7-monitor/results/regime_state_size_cap.png) | [`regime_state_size_cap.html`](door-03b-mdqo-gate7-monitor/results/regime_state_size_cap.html) | Door 03b live metrics + cache |
| Door 08 | Thinking Pareto tradeoff | [`pareto_thinking_tradeoff.png`](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.png) | [`pareto_thinking_tradeoff.html`](door-08-tabpfn4-thinking/results/pareto_thinking_tradeoff.html) | Door 08 live metrics + timing |
| Door 08 | Per-horizon thinking delta | [`regime_thinking_delta.png`](door-08-tabpfn4-thinking/results/regime_thinking_delta.png) | [`regime_thinking_delta.html`](door-08-tabpfn4-thinking/results/regime_thinking_delta.html) | Door 08 live metrics + timing |
| Door 10 | Agent prediction output | [`agent_prediction_output.png`](door-10-best-predictive-agent/results/agent_prediction_output.png) | [`agent_prediction_output.html`](door-10-best-predictive-agent/results/agent_prediction_output.html) | Door 10 live metrics |
| Door 15 | Relational comparison | [`rel_vs_flattened_gbdt.png`](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.png) | [`rel_vs_flattened_gbdt.html`](door-15-tabpfn-rel/results/rel_vs_flattened_gbdt.html) | Door 15 live metrics |
| Door 17 | Sim surface adaptation | [`sim_surface_adaptation.png`](door-17-give-tabby-limbs/results/sim_surface_adaptation.png) | [`sim_surface_adaptation.html`](door-17-give-tabby-limbs/results/sim_surface_adaptation.html) | Door 17 live metrics |
| Door 17 | Fall warning & cache latency | [`fall_warning_calibration.png`](door-17-give-tabby-limbs/results/fall_warning_calibration.png) | [`fall_warning_calibration.html`](door-17-give-tabby-limbs/results/fall_warning_calibration.html) | Door 17 live metrics + timing |

---

## Shared data & design kit

### Curated datasets

| Dataset | Door | Rows | Features | Size | Positive rate | Split (train / valid / test) |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `door01_go_big.parquet` | 01 (archived ES) | 107,969 | 20 | 13.154 MB | 0.497 | 74,969 / 16,200 / 16,800 — old Door 01 dataset; the parquet was not moved and remains here, but it is no longer used by the Binance Vision rebuild (public URLs and hashes in `door-01-go-big-tabpfn4/results/data_manifest.json`) |
| `door08_tabpfn4_thinking.parquet` | 08 | 4,344 | 26 | 0.106 MB | 0.510 | 3,042 / 654 / 648 |
| `door15_rel_vol_regime.parquet` | 15 | 4,164 | 21 | 0.548 MB | 0.254 | 2,915 / 625 / 624 |

All files use Parquet with `zstd` compression and stay well below the 60 MB per-dataset budget. Targets, features, missingness and SHA-256 checksums are documented per dataset in [`shared/datasets/MANIFEST.json`](shared/datasets/MANIFEST.json).

Door 17 adds a self-contained deterministic simulated sensor log at [`door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet`](door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet) (3,685 rows, 30 sensor channels, 8 torque targets, 45 MuJoCo Ant-v5 episodes) generated by its own `src/collect_logs.py`; it is not one of the three shared market-data exports.

### How the export works

`shared/extract_clean_datasets.py` scans neighbouring repositories **read-only**: it inventories Parquet/DuckDB/snapshot caches, reads the relevant market-data sources and never writes to them. The manifest recorded this local scan:

- **internal intraday futures & options cache** — 7,955 snapshot Parquet files, 1 DuckDB store, 9 context `.npz` files and 4 compressed minute-bar files; bars and contexts used read-only for Doors 01 and 08.
- **internal hourly volatility & futures archive** — hourly ES/VIX/VIX9D/VIX3M series used read-only for Door 15 (account and ledger tables are not touched).
- **internal warehouse SQL schema reference** — no local Parquet/DuckDB data cache; the internal schema contract was used as a reference only.
- **internal ECharts terminal theme reference** — read-only reference for the KC Orderflow Terminal chart design system; no Parquet/DuckDB caches used for this export.

Anonymization: only derived market features, public instrument symbols (`ES`, `SPX`, `SPY`), UTC timestamps and binary labels are exported. Account IDs, client/order IDs, hostnames, absolute local paths and credentials never enter a dataset.

Point-in-time policy: features use only data available at or before each timestamp, targets use strictly future bars, and missing values remain `NaN` (no imputation or zero-filling). Chronological 70/15/15 splits prevent temporal leakage.

Fallback: if a local cache is missing (for example on a fresh clone), the exporter builds a deterministic, statistically calibrated synthetic dataset with the same schema and records `mode: "fallback_synthetic"` in the manifest. Test it with:

```bash
python3 shared/extract_clean_datasets.py --force-fallback --out-dir ./kc_fallback
```

### KC Orderflow Terminal ECharts design system

All charts in this repository use **Apache ECharts 5.6+** (vendored at `shared/vendor/echarts.min.js`) and are rendered through `render_kc_chart(...)` in [`shared/kc_echarts_renderer.py`](shared/kc_echarts_renderer.py). Matplotlib/Seaborn is no longer used. The binding specification is [`shared/CHART_GUIDELINES.md`](shared/CHART_GUIDELINES.md).

![KC Orderflow Terminal sample chart](shared/sample_kc_chart.png)

*Design reference — a sample KC Terminal Card rendered from the real Door 15 dataset. Not a benchmark result; open [`shared/sample_kc_chart.html`](shared/sample_kc_chart.html) for the interactive tooltip.*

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

1. **Top header** — uppercase title with `letter-spacing: .08em`, metric subtitle, right-aligned `KRUPP CAPITAL · ADVENT OF TABPFN-4`.
2. **ECharts canvas** — Orderflow Terminal axes (monospace `9px` labels, `animation: false`), grid, colour ramps (`divergingRamp`, `cyanRamp`, `surfaceCyanRamp`, `ivRamp`) and gold dashed markLine thresholds.
3. **Bottom legend & footer bar** directly under the chart — `border-top: 1px solid #16242e`, `background: #0e1820` — with colour swatches/line indicators for every series, a one-sentence **Takeaway** and right-aligned provenance **`source · rows · metric`**.

Every export produces a **deterministic 2× Retina PNG** (default 700×410 CSS → 1400×820 px) for README embedding and an **interactive, self-contained HTML** file with the KC tooltip `rgba(6,12,17,0.95)`. Same inputs → byte-identical outputs.

```python
from shared.kc_echarts_renderer import render_kc_chart

render_kc_chart(
    option,                                   # ECharts 5.6+ option dict
    title="Door 01 · Interim cached live result",
    subtitle="ROC-AUC on repo-defined chronological test split · 70/15/15",
    takeaway="Cached live TabPFN-4 full context: BSS +0.0033; one fit PENDING; two charged-no-cache.",
    source="door-01-go-big-tabpfn4/results/metrics.json",
    rows=230021,
    metric="ROC-AUC (test)",
    out_png="door-01-go-big-tabpfn4/results/benchmark.png",
    out_html="door-01-go-big-tabpfn4/results/benchmark.html",
)
```

Colour semantics: `#00e5ff` TabPFN-4, `#00ffbb` gains/best, `#ff0055` baseline loss/tail risk, `#d4af37` thresholds/cumulative. See [`shared/CHART_GUIDELINES.md`](shared/CHART_GUIDELINES.md) for the full call signature, legend rules, templates and checklist. New doors start from [`shared/DOOR_PROMPT_TEMPLATE.md`](shared/DOOR_PROMPT_TEMPLATE.md).

---

## Submission architecture

Every submission follows the same contract:

```text
door-XX-<name>/
├── README.md          # brief, status, dataset, setup, charts, results, limitations
├── VIDEO_SCRIPT.md    # 60–180-second demo script with exact results numbers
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
6. **Datasets stay central where shared.** Door folders reference `shared/datasets/`; do not duplicate raw data into door folders. Door 17's deterministic simulated sensor log is generated by its own `src/collect_logs.py` and committed once under its `data/` folder.
7. **Security scan passes.** `python3 shared/security_scan.py` must print `OK — 0 findings` before every commit; the GitHub Actions workflow `.github/workflows/security-scan.yml` enforces the same gate on every push and pull request to `main`.
8. **Video script matches results.** Update `VIDEO_SCRIPT.md` with the final 60–180-second scene plan (natural narration pace) and only the numbers from `results/`.
9. **Dual-mode execution with live-committed results.** Every verified door commits genuine `--live` hosted results (`results/metrics.json` declares live execution — `meta.execution_mode = "live"` and `meta.live_tabpfn_used = true` for the market doors, `meta.mode = "live"`, `meta.verified_live = true` and `meta.live_api_called = true` for Door 17 — using `tabpfn-client >= 0.11.2` with `model_path="v4_default"` or `tabpfn-rel` in Door 15; auth via the gitignored `.env`; fails closed without package or credential; no silent fallback). The seeded `--offline-demo` path (< 15 s, sklearn surrogates on the official splits) stays runnable for credential-free checks and writes `results/metrics_offline_demo.json` when live results exist, so live artifacts are never overwritten. Offline numbers are never presented as live TabPFN-4 API results; measured wall-clock timings live outside deterministic metrics where charts depend on them (Door 03b, Door 08, Door 15 and Door 17 `results/timing.json`).

**Independent Challenge entries.** Each door folder is a separate submission for its own Challenge, with its own brief, code and results. Door 03b is an independent second Track B submission for Door 03 under Clause 4.4: it shares only the dataset and style kit, not Door 03 code. Shared infrastructure, security gates and derived datasets are reused, but no door project is resubmitted as another Challenge entry. The repository is public and the project code is licensed under Apache-2.0 (see [License](#license)).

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
- **GitHub Actions CI gate** — [`.github/workflows/security-scan.yml`](.github/workflows/security-scan.yml) runs `python3 shared/security_scan.py` on every `push` and `pull_request` to `main`; any finding fails the build immediately. The same workflow's `pytest` job installs the Python dependencies and headless Chromium, then runs `python -m pytest -q` without any live-API credentials, so documentation contradictions and failed offline checks fail the build too.
- **Adversarial testing inside the doors** — Door 15's leaky negative-control join, Door 10's `ADVERSARIAL_LEAKAGE` suite and Door 17's `Leaky-Future-Sensor Control TRAP` make the leakage risk measurable and testable instead of hypothetical.

```bash
python3 shared/security_scan.py            # scan what would be committed
python3 shared/security_scan.py --all      # scan the whole working tree
```

The scanner never prints full secret values; findings are masked and return a non-zero exit code. The repository is expected to report `0 findings`.

---

## License

Copyright 2026 Maximilian Krupp (Research Project Label: Krupp Capital)

Project code, documentation, charts and the derived datasets in this repository are licensed under the [Apache License, Version 2.0](LICENSE). The full licence text is in [`LICENSE`](LICENSE).

Third-party components keep their own licences: Apache ECharts 5.6.0 is vendored in [`shared/vendor/echarts.min.js`](shared/vendor/echarts.min.js) under Apache-2.0 with its licence header retained (see [`shared/vendor/README.md`](shared/vendor/README.md)). Python dependencies are installed from their upstream packages under their respective licences.

---

## Disclaimer

"Krupp Capital" is a personal quantitative research project label by Maximilian Krupp, not a registered investment firm or regulated financial entity. This repository is an independent research and education project. It is not affiliated with Prior Labs (the developer of TabPFN). All datasets are derived, anonymized research samples; nothing here is investment advice or a solicitation to trade. Do not redistribute raw exchange data or third-party credentials.
