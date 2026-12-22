# Door 17 — Give Tabby Limbs

> **Krupp Capital · Advent of TabPFN-4 2026** · Door 17 · Deadline: **2027-01-07** · Status: **Ready · Verified (Live TabPFN-4)**

**Question:** Can a hosted TabPFN-4 model adapt a simulated 8-joint quadruped from dry ground to an icy surface with k=200 icy rows added to a 400-row dry context (600 sensor rows, 4,800 long-format rows), predict all eight joint torques in one batched call (active episodes × 8 joints; the sim waits on the API), warn of a fall 0.5 s ahead, and show why a leaky future sensor must be excluded?

| | |
| --- | --- |
| **Status** | **Ready · Verified (Live TabPFN-4)** — genuine hosted API run (`meta.mode = "live"`, `meta.verified_live = true`, `meta.live_api_called = true`) |
| **Deadline** | 2027-01-07 |
| **Task** | Few-shot multi-output torque control (8 torques in one batched `predict` call over active episodes × 8 joints) + calibrated binary 0.5 s fall warning |
| **Dataset** | [`data/quadruped_sensor_logs.parquet`](data/quadruped_sensor_logs.parquet) — 3,685 rows · 30 sensor channels · 8 torque targets · 45 MuJoCo Ant-v5 episodes |
| **Splits** | Episode-disjoint: train 17 episodes / 1,516 rows · validation 12 / 988 · test 16 icy episodes / 1,181 rows (60 positives) |
| **Scenarios** | `dry_floor` (friction 1.0) · `icy_floor_parcel` (friction 0.25, +25% torso mass) · `icy_gust_perturbation` (ice + lateral impulses) |
| **Live setup** | Hosted `tabpfn-client` 0.11.6, `TabPFNRegressor` / `TabPFNClassifier(model_path="v4_default", fit_mode="fit_with_cache")`; 3 cold fits and 254 cached predict calls; 341.3 s wall clock |
| **Primary metrics** | Mean episode reward · mean survival steps · fall rate % · action MSE · warning Brier / BSS / ROC-AUC / PR-AUC / ECE-10 |
| **License** | Apache-2.0 |

**Live-proof counters:** `verified_live`, `live_fit_calls` and `live_predict_calls` are emitted from instrumented model and client call counters, not from mode flags or derived list lengths.

## Objective

Door 17 gives a simulated quadruped limbs: every 20 Hz control step maps a 30-channel sensor state to 8 joint torques (`tau_0..tau_7`), and a separate classifier predicts whether the robot will fall within the next 10 steps (0.5 s). The experiment tests whether **in-context few-shot adaptation** with TabPFN-4 on 200 labelled icy rows improves closed-loop survival over dry-only and classical baselines, and whether a calibrated fall-warning gate opens a safe recovery crouch. A deliberate **Leaky-Future-Sensor Control (TRAP)** adds the forbidden future torso height `z_future_5` (`z_{t+5}`) and is excluded from the decision rule.

## Dataset — 30 sensor channels, 8 torques, 0.5 s fall label

- **Source:** `data/quadruped_sensor_logs.parquet`, generated deterministically by `src/collect_logs.py` with MuJoCo Ant-v5 (45 episodes, 3,685 rows). The expert is a scripted, scenario-aware PD/gait controller, so TabPFN-4 imitates hand-written control that knows the scenario — not a learned or physical-robot policy. It is a self-generated simulated sensor log (not a public dataset), separate from the three shared market datasets.
- **30 features:** 18 core sensor states (torso height, upright orientation, linear/angular velocity, joint angles, etc.) + 8 joint velocities + 4 foot contact indicators. No future or leaky column is in the clean feature set.
- **Targets:** 8 continuous torques `tau_0..tau_7` (expert imitation labels) and the binary warning target `fall_within_10_steps` (a fall in the next 10 steps at 20 Hz = 0.5 s).
- **Splits (strict episode separation; fail-closed data gate):**

| Split | Episodes | Rows | Warning positives | Role |
| --- | ---: | ---: | ---: | --- |
| train | 17 | 1,516 | 30 | 12 `dry_floor` episodes (400-row context) + 5 icy adaptation episodes (stratified k=200 context) |
| validation | 12 | 988 | 30 | isotonic calibration of the warning classifier only |
| test | 16 | 1,181 | 60 | held-out icy episodes (`icy_floor_parcel`, `icy_gust_perturbation`); never used for context, calibration or threshold selection |

- **Fail-closed data gate (`src/data_gate.py`):** validates schema and dtypes, 30 clean features, 8 torque targets, binary target, contiguous steps inside every episode, episode-disjoint splits and an explicit leakage guard that rejects `z_future_5`.
- **Torque adapter:** each sensor row becomes 8 long-format rows with a joint one-hot, so 30 sensor features + 8 joint indicators = 38 columns; one `predict` call returns all 8 torques per state. Context sizes: zero-shot 400 dry rows → 3,200 long rows; few-shot 400 dry + 200 ice rows → 4,800 long rows; warning classifier 600 sensor rows.

## Protocol

| Scenario | Friction | Torso mass | Gusts |
| --- | ---: | ---: | --- |
| `dry_floor` | 1.0 | 1.0× | none |
| `icy_floor_parcel` | 0.25 | 1.25× | none |
| `icy_gust_perturbation` | 0.25 | 1.25× | lateral impulses at steps 25 / 50 / 75 |

**Context selection (seed 20261217):** 400 evenly spaced `dry_floor` train rows + 200 stratified icy rows (all 30 icy positives + 170 sampled negatives). No validation or test row enters the context or any TabPFN fit; validation rows are used only for isotonic calibration of the warning classifier.

| Arm | Context / input | Model | Leaky? | Decision? |
| --- | --- | --- | :---: | :---: |
| Unadapted PD/MLP policy | 1,200 dry train rows | `MLPRegressor(64,64)` on dry only | no | yes |
| Ridge baseline | 400 dry + 200 ice rows | `StandardScaler` + multi-output `Ridge(alpha=1.0)` | no | yes |
| TabPFN-4 Zero-Shot | 400 dry rows | Hosted `TabPFNRegressor(v4_default, fit_with_cache)` long-format ×8 joints | no | yes |
| TabPFN-4 Few-Shot Adapted | 400 dry + 200 ice rows | Hosted `TabPFNRegressor(v4_default, fit_with_cache)`, no gradient retraining | no | yes |
| TabPFN-4 + 0.5 s Fall-Warning Gate | few-shot regressor + 600-row warning classifier | Hosted `TabPFNClassifier(v4_default)` + validation-fitted isotonic calibration; torques at 20 Hz, warning evaluated at 10 Hz (`gate_every_steps=2`); if `P_fall >= 0.55`, apply a 10-step (0.5 s) recovery crouch | no | yes |
| Leaky-Future-Sensor Control | 400 dry + 200 ice + `z_future_5` | `Ridge` with the forbidden future torso height `z_future_5` (`z_{t+5}`) from an oracle expert rollout | **yes** | **no** |

- **Closed-loop evaluation:** 16 held-out icy test episodes × max 100 steps at 20 Hz (`action_hold=1`); a fall ends the episode. Mean episode reward, mean survival steps, fall rate % and test action MSE (predictions vs held-out expert torques) are reported for all six arms.
- **Warning calibration:** isotonic regression is fitted on validation raw probabilities (988 rows, 30 positives) and applied to test raw probabilities. BSS reference is the train-split positive prevalence (0.019789); ECE uses 10 equal-width bins. Warning metrics are computed offline on the 1,181 held-out test rows (60 positives).
- **Decision rule:** highest mean episode reward among clean arms (`is_leaky_control == false`); tie-break by lower fall rate %, then lower action MSE. The leaky TRAP can never win.
- **Live execution:** real hosted TabPFN-4 API via `tabpfn-client` 0.11.6; live mode fails closed without credentials, takes a door-wide single-instance lock (`results/.live_run.lock`), and runs a free cost preflight (3 cold fits + 254 cached predict calls = 2,576,000 estimated credits) before any paid call. Live predict requests are paced at 1.15 s to stay below the 60 requests/min limit. `--offline-demo` uses seeded sklearn HistGradientBoosting surrogates and writes only `results/metrics_offline_demo.json`.

## Live-run provenance — interrupted attempts, fail-closed guards, one verified run

The committed live numbers come from **one complete, guarded hosted TabPFN-4 run**. Earlier attempts on 2026-12-17 were interrupted before any artifact was written: after a runner restart a second `--live` process started briefly, and both runs were stopped before metrics, cache, charts or GIF existed. Nothing from those attempts was kept, partially written or committed. The timeline below is an operator log, also stored machine-readably in [`results/live_run_provenance.json`](results/live_run_provenance.json); the completed run's fields are backed by `results/metrics.json`, `results/timing.json` and `results/live_cache_meta.json`.

Before the next run, fail-closed guards were added and tested:

- **Single-instance lock:** `results/.live_run.lock` holds a non-blocking exclusive `flock` for the whole live run. A second `--live` process exits with `LiveRunLocked` before loading data or spending credits, even if it uses a different `--out-dir`.
- **Full-cost credit preflight:** free `tabpfn_client.estimate_cost` calls price the complete run (3 cold fits + every cached predict call = **2,576,000 credits**) and compare it with the free daily **and** monthly credits from the API usage endpoint. Any missing value or shortfall raises `InsufficientLiveCredits` before any model is built; blocked preflights spend no credits.
- **Artifact isolation:** `--offline-demo` writes only `results/metrics_offline_demo.json` and can never overwrite live metrics, timing or cache.

| Operator log (UTC) | Event | Credit / run state |
| --- | --- | --- |
| 2026-12-17 · early attempt | Live attempt interrupted after a runner restart briefly launched a parallel `--live` process; both runs stopped before any artifact was written. | 4,941,476 / 5,000,000 monthly credits used (58,524 free), below the 2,576,000-credit plan; no artifacts written or committed. |
| 2026-12-17 20:11 | Replacement token checked: same account, same monthly limit. | 4,997,476 / 5,000,000 used (2,524 free); fail-closed preflight refuses without spending. |
| 2026-12-17 · before the run | Door-wide lock, full-cost preflight and offline artifact isolation added and tested. | Live run blocked while credits are short; no paid call. |
| 2026-12-18 00:00 | Daily quota resets (monthly limit already raised to 25,000,000); preflight passes. | 2,576,000 credits required; 5,000,000 free. |
| 2026-12-18 00:00:20 → 00:06:04 | Exactly one guarded `--live` run (`model_path="v4_default"`, `fit_mode="fit_with_cache"`, 20 Hz, 16 held-out icy test episodes). | 3 cold fits + 254 cached predict calls; 341.3 s wall clock; exit 0; artifacts written atomically. |
| 2026-12-18 00:06 → 00:13 | Live proof and cache recorded at 00:06 UTC; results committed at 00:13 UTC. | `verified_live: true`, `live_api_called: true`; 3 fits / 254 predicts agree across `timing.json` and `live_cache_meta.json`. |

```mermaid
flowchart LR
    A["2026-12-17 · early attempt interrupted<br/>brief parallel launch after runner restart<br/>stopped before any artifact was written"]
    B["Quota below full-run cost<br/>2,576,000 credits required<br/>preflight fails closed · 0 credits spent"]
    C["Guards enabled<br/>door-wide lock + full-cost preflight<br/>offline artifacts isolated"]
    D["2026-12-18 00:00 UTC · quota reset<br/>preflight passes: 2,576,000 required / 5,000,000 free"]
    E["00:00:20–00:06:04 UTC · one --live run<br/>3 cold fits + 254 cached predicts<br/>341.3 s · exit 0"]
    F["verified_live = true<br/>metrics.json + timing.json<br/>live_cache.npz + live_cache_meta.json"]
    A --> B --> C --> D --> E --> F
    classDef blocked fill:#1b0d12,stroke:#ff0055,color:#c8d6dc;
    classDef live fill:#0c1c2a,stroke:#00e5ff,color:#c8d6dc;
    classDef ok fill:#0b1f19,stroke:#00ffbb,color:#c8d6dc;
    class A,B blocked;
    class C,D live;
    class E,F ok;
```

### Live-proof fields — what each field proves

| Field | Location | Role |
| --- | --- | --- |
| `meta.mode` | `results/metrics.json` | Selected execution mode (`live` or `offline_demo`). A mode label alone is never treated as live proof. |
| `meta.live_api_called` | `results/metrics.json` | True when the instrumented counter recorded at least one successful hosted fit or predict call. |
| `meta.verified_live` | `results/metrics.json`, `results/live_cache_meta.json` | True only when every registered live model wrapper completed at least one fit and one prediction **and** the client-round-trip counter equals the model predict counter. |
| `live_api` | `results/timing.json` | Mirrors `verified_live`: timings are labelled live only when the same counter proof is complete. |
| `live_fit_calls`, `live_predict_calls` | `results/timing.json`, `results/live_cache_meta.json` | Totals from the same `LiveCallCounter.snapshot()`. |
| `client_predict_calls` | `LiveCallCounter.snapshot()` (internal cross-check) | Counted by `_live_predict` once per successful client predict round-trip; must equal model `predict_calls`. |

**How the proof is enforced:** `build_live_regressor` and `build_live_classifier` wrap hosted TabPFN models in `InstrumentedLiveModel` with a shared `LiveCallCounter`. A wrapper advances the counter only after the wrapped `fit`, `predict` or `predict_proba` returns successfully; offline surrogates are rejected; live mode refuses any model that is not an `InstrumentedLiveModel`; and `_live_predict` counts every successful client predict round-trip. A bypassed call path, an unused model or a failed call keeps `verified_live` false. The tests include a mutation run that injects distinct counter values and proves every emitted proof field follows the counter snapshot, not mode flags or list lengths. This hardening was applied after the completed live run and did not re-run the API; the committed artifacts above remain those of the completed run (3 fits, 254 predicts, `verified_live: true`).

**Visual evidence:** both KC Terminal cards tag the run as `verified live` only when `meta.verified_live` is true; the GIF replays the exact actions and calibrated `P_fall` trace from `results/live_cache.npz` and shows the verified-live cache counts in its footer. `--offline-demo` results stay separate in `results/metrics_offline_demo.json`.

**Verify it yourself:** `results/metrics.json` → `meta.mode == "live"`, `meta.verified_live == true`, `meta.live_api_called == true`; `results/timing.json` → `live_fit_calls == 3`, `live_predict_calls == 254`, `wall_clock_seconds == 341.263`; `results/live_cache_meta.json` → same counts and `verified_live == true`; `results/live_run_provenance.json` → operator log with the same final counts. Run `.venv/bin/python -m pytest door-17-give-tabby-limbs/tests -q` (29 tests in `tests/test_door17.py` plus demo-video tests) and `python3 shared/security_scan.py --all` (`OK — 0 findings`).

## Results — held-out icy test split (16 episodes · 1,181 rows)

| Arm | Mean episode reward ↑ | Mean survival steps ↑ | Fall rate % ↓ | Action MSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Unadapted PD/MLP policy (dry only) | 55.31 | 79.6 | 50.0% | 0.106664 |
| **Ridge baseline (dry + k=200 ice)** | 62.75 | 80.1 | 31.2% | 0.033051 |
| TabPFN-4 Zero-Shot (dry only, live) | 42.72 | 71.1 | 50.0% | 0.071446 |
| TabPFN-4 Few-Shot Adapted (live) | 59.26 | 75.2 | 43.8% | 0.003354 |
| TabPFN-4 + 0.5 s Fall-Warning Gate (live) | 59.17 | 75.2 | 43.8% | 0.004310 |
| Leaky-Future-Sensor Control — **TRAP, excluded** | 77.18 | 97.2 | 6.2% | 0.028918 |

**Decision-rule winner:** **Ridge baseline (dry + k=200 ice)** — mean episode reward **62.75**, mean survival **80.1** steps, fall rate **31.2%** (5/16 episodes), test action MSE **0.033051**. The leaky TRAP reaches 77.18 reward / 97.2 steps, but is excluded.

**Fall-warning gate (calibrated `P_fall >= 0.55`):** The 0.55 threshold fired on 1 of 16 episodes (1 gate trigger total, max calibrated P_fall 0.651) and gave no closed-loop gain: gated reward 59.17 vs 59.26 ungated few-shot, same 75.2 mean steps and 43.8% fall rate; 23 held-out test rows exceed 0.55 and receive the recovery-crouch action in the action-MSE evaluation. Gate evaluated at 10.0 Hz with a 0.5 s (10-step) recovery crouch; calibration = `isotonic_regression_fit_on_validation`, fitted on 988 validation rows / 30 positives. The headline warning metrics are post-calibration: raw classifier Brier 0.0601 / BSS -0.2220 / ROC-AUC 0.8737 / ECE-10 0.0710 vs calibrated 0.0313 / +0.3632 / 0.8644 / 0.0149 — calibration, not the raw classifier, produces the positive BSS.

**0.5 s-ahead fall warning — proper scoring rules on the 1,181 held-out test rows (60 positives):**

| Metric | Raw classifier | Isotonic-calibrated (reported) | Climatology (train prevalence 0.0198) |
| --- | ---: | ---: | ---: |
| Brier ↓ | 0.0601 | 0.0313 | 0.0492 |
| BSS ↑ | -0.2220 | +0.3632 | +0.0000 |
| ROC-AUC ↑ | 0.8737 | 0.8644 | 0.5000 |
| PR-AUC ↑ | 0.5239 | 0.4737 | 0.0508 |
| ECE-10 ↓ | 0.0710 | 0.0149 | 0.0310 |

## Charts — KC Orderflow Terminal

Both charts are deterministic KC Terminal Cards rendered through `../shared/kc_echarts_renderer.py` (`render_kc_chart`) from `results/metrics.json` and `results/timing.json` — no Matplotlib or Seaborn.

![Door 17 — simulated surface adaptation across six control arms](results/sim_surface_adaptation.png)

*Interactive version: [`sim_surface_adaptation.html`](results/sim_surface_adaptation.html) · Bars = mean survival steps (left axis) for all six arms including the red excluded Leaky TRAP; amber line = fall rate % (right axis); gold dashed line = 90-step target. Live mode, 16 held-out icy episodes.*

![Door 17 — 0.5 s fall-warning calibration and fit_with_cache latency](results/fall_warning_calibration.png)

*Interactive version: [`fall_warning_calibration.html`](results/fall_warning_calibration.html) · Left: Brier, BSS and ECE-10 for the isotonic-calibrated TabPFN-4 warning vs the train-prevalence climatology; right: cold fit seconds vs warm cached predict-step seconds. Gold dashed line = zero-skill BSS 0.00.*

## Control-loop GIF

![Door 17 — unadapted slip on ice vs TabPFN-4 few-shot with live P_fall gauge](results/tabby_quadruped_control.gif)

*Replay of cached actions from committed `results/live_cache.npz`, single selected episode `test_gust_3100` (icy_gust_perturbation, seed 3100): unadapted MLP survives 34 steps (falls), TabPFN-4 few-shot + gate survives 100 steps (stays up), 0 gate triggers, max calibrated P_fall 0.054. This episode is not the average: across all 16 test episodes few-shot averages 75.2 steps / 43.8% falls vs MLP 79.6 steps / 50.0% falls, and Ridge wins reward 62.75 vs few-shot 59.26. GIF: 100 frames × 70 ms = 7.0 s, 960×600 px, 6.24 MB.*

## Timing — cold fit vs warm cached step (live)

Wall-clock timings live only in `results/timing.json`; `results/metrics.json` is deterministic and contains no timing fields.

| Phase | Measurement |
| --- | ---: |
| Cold fit — zero-shot regressor (3,200 long rows) | 14.87 s |
| Cold fit — few-shot regressor (4,800 long rows) | 2.79 s |
| Cold fit — warning classifier (600 rows) | 1.69 s |
| Cold fit total (all three fits) | 19.35 s |
| Warm cached predict step — few-shot batch (active states × 8 joints, per 20 Hz step) | mean 1365 ms · median 1156 ms · max 12,103 ms |
| Warm cached predict step — zero-shot batch | mean 1170 ms |
| Warm cached predict step — warning classifier (10 Hz) | mean 1159 ms |
| Live API calls | 3 fits · 254 cached predicts |

**Latency caveat:** the warm step is one batched hosted TabPFN-4 predict call covering all active control states × 8 joints, measured including network round-trip and client pacing. Requests are spaced by at least 1.15 s to stay under the live 60 requests/min limit, so this is **not** 20 Hz real-time serving: mean 1,365 ms is ~27× the 50 ms control budget, and the simulation waits on the API. Single-run timings only. Actual credits spent were not recorded (2,576,000 was the preflight estimate, not a measured cost).

## The Leaky-Future-Sensor Control (TRAP, excluded)

The leaky arm adds `z_future_5` — the future torso height at `t+5` from a privileged reference expert rollout — to the Ridge context. It is flagged `is_leaky_control: true` and `eligible_for_decision: false`; `z_future_5` is not part of the clean 30-channel sensor contract. Relative to the clean decision winner (Ridge baseline) it changes mean episode reward by **+14.42** and fall rate by **-25.0 pp**. It is shown only as a red-team leakage demonstration.

## What surprised us and what stays open

- **Few-shot vs zero-shot torque accuracy:** test action MSE falls from **0.071446** (zero-shot, dry context only) to **0.003354** (few-shot with k=200 icy rows) — a 21.3× reduction without gradient retraining.
- **Closed-loop survival is not monotone in action MSE.** The decision winner is **Ridge baseline (dry + k=200 ice)** (62.75 reward, 80.1 steps, 31.2% falls), ahead of TabPFN-4 few-shot (59.26, 75.2, 43.8% — with the lowest test action MSE 0.003354), unadapted MLP (55.31, 79.6, 50.0%) and TabPFN-4 zero-shot (42.72, 71.1, 50.0%).
- **The fall warning is strong offline but the gate is strict.** Brier **0.031**, BSS **+0.363**, ROC-AUC **0.864**, ECE-10 **0.015**; with threshold 0.55 the gate triggered once in closed loop (max calibrated P_fall 0.651). A lower threshold could fire more often; that choice was not tuned on test.
- **The leaky trap shows the value of the guardrail.** Future torso height lifts the Ridge reward from 62.75 to 77.18 (+14.42) and lowers fall rate from 31.2% to 6.2%, but the feature is unavailable at decision time and excluded.
- **Small, simulated, single-split evidence.** 16 test episodes, 1,181 sensor rows and 60 positive warning rows from MuJoCo Ant-v5 — a deterministic simulated benchmark, not a physical robot. No confidence intervals are claimed; a deterministic planar fallback exists for headless runs (`--backend fallback`).
- **Calibration split is small.** The isotonic map is fitted on 988 validation rows with 30 positives; test prevalence differs, so calibration and ECE should be read as a snapshot.
- **Replay GIF uses cached actions.** The animation replays committed actions from `results/live_cache.npz`; the gate gauge shows the calibrated P_fall trace and gate-trigger markers (no crouch trigger in this GIF episode).

## Reproduce

```bash
# Live run (real hosted TabPFN-4; guarded by door-wide lock + credit preflight)
.venv/bin/python door-17-give-tabby-limbs/src/control_loop.py --live --backend auto
# Re-render GIF and both KC Terminal charts from committed live artifacts
.venv/bin/python door-17-give-tabby-limbs/src/render_gif.py --backend auto
.venv/bin/python door-17-give-tabby-limbs/src/plot_door17.py
# Re-record the demo video from VIDEO_SCRIPT.md + committed charts/GIF (local neural
# Kokoro voice af_heart, speed 1.1; ffmpeg/ffprobe, Playwright Chrome/Chromium):
.venv/bin/python door-17-give-tabby-limbs/src/record_demo_video.py
# optional: keep deck.html, scene PNGs/WAVs, timeline.json and transcript.txt outside the repo:
.venv/bin/python door-17-give-tabby-limbs/src/record_demo_video.py --work-dir /tmp/door17-video-work
# Offline demo (seeded sklearn surrogates; writes only metrics_offline_demo.json;
# numbers differ from live, e.g. few-shot reward 63.47 offline vs 59.26 live — not a reproduction)
.venv/bin/python door-17-give-tabby-limbs/src/control_loop.py --offline-demo --backend fallback
# Tests + security gate
.venv/bin/python -m pytest door-17-give-tabby-limbs/tests -q
python3 shared/security_scan.py --all   # OK — 0 findings
```

## Demo video

**Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) — 99.6 s
(within the 240-second hard cap), 1920×1080, H.264 video + AAC stereo
voice-over, 5.6 MB. Scene starts: ≈0:00 title, 0:06 dataset, 0:16 method,
0:30 chart 1, 0:52 chart 2, 1:17 replay, 1:29 takeaway. The seven scenes follow
[`VIDEO_SCRIPT.md`](VIDEO_SCRIPT.md) and use only the committed live metrics,
timing metadata and KC Terminal artifacts (two charts + control-loop GIF).

Generated by [`src/record_demo_video.py`](src/record_demo_video.py): it reads
the narration from `VIDEO_SCRIPT.md`, validates the live metrics/timing/cache
metadata, renders the deck with Playwright, synthesizes the voice with the
shared local neural Kokoro voice `af_heart` from
[`../shared/tts_voice.py`](../shared/tts_voice.py) (speed 1.1, pronunciation
normalization before synthesis), encodes with ffmpeg through
[`../shared/demo_video.py`](../shared/demo_video.py), and runs an optional
`hex transcribe` check on the final video when `hex` is on PATH
(`--no-hex-check` skips it). Use `--speed`, `--voice`, `--model-dir`,
`--work-dir` and `--out` to override defaults or keep the deck, frames, clips,
timeline and transcript for inspection. No API calls or credentials are needed.

## Tests, security & license

- `tests/test_record_demo_video.py` covers the demo-video generator: live
  metrics/timing validation and drift rejection, deck HTML with embedded
  charts/GIF and seven scenes, narration parsed from `VIDEO_SCRIPT.md`, and
  clean CLI errors for bad speed, work-dir and non-live metrics.
- `tests/test_door17.py` covers the fail-closed data gate, episode-disjoint splits, leakage isolation, simulation contracts (MuJoCo Ant-v5 + planar fallback), the long-format single-call torque adapter, fail-closed credentials, instrumented live call counters (including a mutation test that drives every proof field from the counter snapshot), the live single-instance lock and credit preflight, offline-demo artifact isolation, the leaky trap exclusion, committed live metrics/cache/timing consistency, deterministic KC charts, the GIF, the live-run provenance and the documentation.
- `python3 shared/security_scan.py --all` returns `OK — 0 findings`; no token, credential, absolute path or raw cache is committed.
- Code and results are licensed under **Apache-2.0**.

## Demo video on YouTube

**Watch:** [Door 17 — Give Tabby Limbs](https://youtu.be/wWVe2jZKE48) · [All seven doors — Advent of TabPFN-4 playlist](https://www.youtube.com/playlist?list=PLWr_0xs0NXJY)

Published on the [Krupp Capital YouTube channel](https://www.youtube.com/@KruppCapital) for the Prior Labs Winter 2026 "Advent of TabPFN-4" hackathon. The video is recorded from `VIDEO_SCRIPT.md` and the committed live results in `results/`; the same recording is committed as `results/demo_video.mp4`.
