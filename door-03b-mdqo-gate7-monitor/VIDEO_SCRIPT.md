# Door 03b — Video Script (~2:46, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 03b — MDQO Gate-7 Derivatives Desk Monitor · Track B "In the Wild" |
| **Target length** | 170 seconds at natural narration pace (hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/gate7_veto_and_uncertainty.png`, `results/regime_state_size_cap.png`, `results/metrics.json`, `results/live_cache.npz`, live terminal |

> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 167.0 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 9.1 MB.
> Scene starts: ≈0:00 title, 0:13 dataset & layers, 0:35 engine, 1:08 chart 1,
> 1:53 chart 2, 2:28 limitations. Generated reproducibly by
> [`src/record_demo_video.py`](src/record_demo_video.py) (local neural Kokoro
> voice `af_heart` from `../shared/tts_voice.py`, speed 1.1, pronunciation
> normalization before synthesis; shared timeline/encoding helpers in
> `../shared/demo_video.py`; optional `hex transcribe` check when `hex` is on
> PATH; no API calls). The voice-over follows the script text and live numbers
> above at natural narration pace; scene lengths adapt to the spoken narration
> (about 13, 22, 33, 45, 35 and 19 seconds) and stay inside the 240-second hard
> cap. Narration is read from this scene-plan table by the generator.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:13 | Title card: Door 03b — MDQO Gate-7 Derivatives Desk Monitor · Track B "In the Wild" · `Krupp Capital · Advent of TabPFN-4 2026` | "Door 03b Track B: a clean risk-control engine — fail-closed data gate, MDQO Gate-7 veto with normalized binary entropy of P (deterministic transform, no extra epistemic signal); own pipeline, not Prior Labs Autofit, and a six-state regime machine with dynamic position sizing." |
| 0:13–0:35 | Dataset card: Door 15 primary (4,164 hourly ES rows, 21 PIT features, split 2,915 / 625 / 624) + Door 08 supporting contract + Layer A–E diagram | "We model next-four-hour volatility expansion on 4,164 hourly ES observations and use Door 08 as a fail-closed PIT contract check. Five deterministic layers: live TabPFN-4 adapter, Gate-7 veto, P1-to-P6 regime state-machine, desk monitor simulation, and strict metrics serialization." |
| 0:35–1:08 | Terminal: `python3 door-03b-mdqo-gate7-monitor/src/run_desk_monitor.py --live`; show data gate PASSED and the four modes. Call out: "live hosted TabPFN-4 API, one fit plus one combined predict call." | "Every run passes schema, NaN-drift, split-count and PIT timestamp checks before any model call. Layer A gets live `v4_default` probabilities. Layer B computes normalized binary entropy U and passes only if P_win is at least 0.58 AND U is at most 0.25. Layer C runs P1 through P6 with priority P1 over P2 over P3 over P4 over P5 over P6, Schmitt hysteresis, and 0, 50 or 100 percent size caps." |
| 1:08–1:53 | Chart 1: `gate7_veto_and_uncertainty.png` (green PASS / red VETO stacked bars, cyan full-test BSS line) + metrics table | "Live raw TabPFN-4 scores ROC-AUC 0.677, PR-AUC 0.419, Brier 0.168 and BSS plus 0.077 against train climatology. The GBDT direct-classifier baseline scores BSS plus 0.012. Point-Estimate passes only 8 of 624 bars — 1.3 percent — with 7 of 8 positive, but that sample is tiny. Strict Gate-7 vetoes all 624 bars: the model's maximum probability is 0.845, while U at or below 0.25 requires P above 0.958 on the positive side." |
| 1:53–2:28 | Chart 2: `regime_state_size_cap.png` (cyan P_win, red dashed entropy U, violet regime cap, gold effective cap, shaded P1..P6 zones) | "Chart 2 shows the regime telemetry: P2 macro alarm covers 584 bars, 93.6 percent, with a 50 percent regime cap; P4 accel-neg covers 30 bars at 0 percent; P6 corridor covers 10 bars at 100 percent. Effective size cap is 0 percent on every bar because Gate-7 veto overrides the regime cap. Latest test bar: P_win 0.433, U 0.987, VETO, P2 macro alarm, effective cap 0 percent — no trade." |
| 2:28–2:47 | Limitations slide + repo URL + `OK — 0 findings` | "Honest limits: zero trades is mathematically forced here — U at or below 0.25 needs P at least 0.958, max observed P is 0.845, so 0 of 624 could pass; that proves nothing about execution quality and is not a claim the threshold should be relaxed on test data. Regime P4 and P5 are simple proxies, no broker or execution code is included, and the security scan reports zero findings." |

## Numbers used (from `results/metrics.json`)

- Execution mode: `live`; `live_tabpfn_used: true`; `tabpfn-client 0.11.6`,
  `model_path="v4_default"`, seed 42; one hosted fit on train + one combined
  validation/test predict call.
- Repository-defined chronological test split: 624 rows, 149 positives (23.878%). Train prevalence
  climatology: 0.253842.
- Full-test TabPFN-4 (Unfiltered, Point-Estimate, MDQO): ROC-AUC 0.6773 ·
  PR-AUC 0.4195 · Brier 0.1679 · BSS +0.0773 · Log-Loss 0.5130 · ECE 0.0389.
- Full-test GBDT direct-classifier baseline: ROC-AUC 0.6405 · PR-AUC 0.3931 ·
  Brier 0.1798 · BSS +0.0123 · Log-Loss 0.5725 · ECE 0.0901.
- Unfiltered: 624 / 624 traded · win-rate 23.9% · Max DD -2.63% · avg cap 100%.
- Point-Estimate: 8 / 624 passed (1.28%) · 7 positives · win-rate 87.5% ·
  selected Brier 0.1351 · selected BSS +0.7271 · selected ECE 0.1949 · Max DD
  -0.11% · avg cap 1.28%.
- GBDT direct-classifier gate (legacy "Meta" label): 28 / 624 passed (4.49%) · 18 positives · win-rate 64.3% · selected
  Brier 0.2262 · selected BSS +0.4061 · selected ECE 0.1411 · Max DD -0.88% ·
  avg cap 4.49%.
- MDQO Gate-7: 0 / 624 passed (0.00%) · 624 VETO · 0 trades · selected metrics
  not applicable (—) · Max DD 0.00% · avg cap 0.00%.
- Gate-7 thresholds: `P_win ≥ 0.58` AND `U ≤ 0.25`; live max `P_win = 0.8454`;
  8 bars satisfy `P ≥ 0.58`; 13 bars satisfy `U ≤ 0.25` on the low-probability
  side (`P ≤ 0.0402`); intersection is 0; `U ≤ 0.25` with `P ≥ 0.58` implies
  `P ≥ 0.9583`.
- Regime distribution (MDQO Gate-7): P1 hard lock 0 (0.0%, cap 0%; not triggered —
  `hard_lock=False` in simulation) · P2 macro
  alarm 584 (93.6%, cap 50%) · P3 flip 0 (0.0%, cap 50%) · P4 accel-neg 30
  (4.8%, cap 0%) · P5 flow pressure 0 (0.0%, cap 50%) · P6 corridor 10 (1.6%,
  cap 100%).
- Latest signal: 2026-09-18 16:00 UTC, `P_win = 0.4328`, `U = 0.9869`, VETO,
  `P2_REGIME_MACRO_ALARM` (regime cap 50%), effective cap 0.0% → NO TRADE.
- Offline-demo check (separate labeled artifacts): full-test BSS +0.0105,
  ROC-AUC 0.6391; MDQO Gate-7 also 0 passes.

## On-screen rules

- Label the committed charts and numbers as **Live TabPFN-4** (hosted
  `tabpfn-client`, `model_path="v4_default"`) — do not call them offline
  surrogate results. The offline-demo check is a separate labelled artifact.
- Show only repository-defined `test`-split numbers for final metrics; mark selected-row
  metrics clearly as traded bars (`effective_cap > 0`).
- Show the committed KC Terminal Card PNG/HTML
  (`results/gate7_veto_and_uncertainty.*` and `results/regime_state_size_cap.*`).
- Never show credentials, tokens, raw cache paths, absolute local paths or
  `.env` files.
- Do not describe zero trades as a failure or claim profitability for the 8-trade
  Point-Estimate sample.

## Checklist

- [x] 167.0 s at natural narration pace (within the 240 s hard cap), 1080p, readable chart labels
- [x] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [x] Numbers match live `results/metrics.json` and `results/live_cache.npz`
- [x] Gate-7 outcome, regime distribution, fail-closed behavior and limitations shown
- [x] Demo video recorded from this script (`results/demo_video.mp4`: 167.0 s, 1920×1080, H.264/AAC voice-over)
- [x] Reproducible generator: `src/record_demo_video.py` validates live metrics + telemetry cache, renders six scenes with Playwright, synthesizes voice via `../shared/tts_voice.py` (Kokoro `af_heart`, speed 1.1, pronunciation normalization), encodes with ffmpeg via `../shared/demo_video.py` and runs the optional `hex transcribe` check when `hex` is on PATH
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
