# Door 03 — Video Script (~2.3 minutes, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 03 — Impress the Grandmaster · Track B "In the Wild" |
| **Target length** | 138 seconds at natural narration pace (hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/autofit_progression.png`, `results/autofit_progression.html`, `results/autofit_session_report.json`, `results/demo_video.mp4`, README.md |

> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 137.7 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 7.0 MB.
> Scene starts: ≈0:00 title, 0:09 dataset, 0:21 own-loop rounds, 0:46 chart 1,
> 1:41 briefing, 2:03 limitations. Generated reproducibly by
> [`src/record_demo_video.py`](src/record_demo_video.py) (local neural Kokoro
> voice `af_heart` from `../shared/tts_voice.py`, speed 1.1, pronunciation
> normalization before synthesis; shared timeline/encoding helpers in
> `../shared/demo_video.py`; optional `hex transcribe` check when `hex` is on
> PATH; no API calls). The voice-over follows the script text above at a
> natural narration pace; scene lengths adapt to the spoken narration (about
> 9, 12, 25, 55, 22 and 15 seconds) and stay inside the 240-second hard cap.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:09 | Title card: Door 03 — Impress the Grandmaster · Track B "In the Wild" · `Krupp Capital · Advent of TabPFN-4 2026` | "Door 03 Track B: a modelling loop that has to survive the wild — with a fail-closed data gate and an out-of-sample deployment gate." |
| 0:09–0:21 | Dataset cards: Door 15 primary (4,164 hourly rows, 21 PIT features, split 2,915 / 625 / 624) and Door 08 supporting (4,344 rows, 26 features, twelve fully missing contract features) | "We model next-four-hour volatility expansion on 4,164 hourly ES observations and use Door 08's native-NaN contract as a supporting pre-flight check." |
| 0:21–0:46 | Terminal: `python3 src/autofit_pipeline.py --live` (hosted TabPFN-4 API, `model_path="v4_default"`); show R0 → R4 and the gate column. Call out: "live TabPFN-4 API — own pipeline, not Prior Labs Autofit; credits not recorded." | "Every run first passes schema, NaN-drift and PIT-timestamp checks. Then five rounds run against live TabPFN-4: naive logistic, raw TabPFN-4, domain features with VIX butterfly and RV acceleration, native-NaN preservation, and a 20-iteration Caruana greedy ensemble. A round is deployed only if validation Brier falls and validation PR-AUC rises." |
| 0:46–1:41 | Chart `results/autofit_progression.png` (KC Terminal Card: cyan/green BSS bars, violet/blue ROC-AUC lines, gold gate floor) + live metrics table | "R1 passes the gate over R0; R2 and R3 are blocked; R4 passes against R1 and becomes champion with validation BSS +0.1075 versus 0.090 for R0. Its 20-iteration greedy ensemble weights TabPFN-4 raw native at 0.65, engineered logistic at 0.20, LightGBM at 0.10 and domain-native TabPFN-4 at 0.05. On the repository-defined chronological test split the champion scores ROC-AUC 0.681, PR-AUC 0.429, Brier 0.167, BSS plus 0.083 — and R0 logistic beats the champion on test BSS (0.088 vs 0.083) and PR-AUC (0.444 vs 0.429), with no CIs computed — an honest reminder that 625 validation rows are noisy." |
| 1:41–2:03 | Terminal: `python3 src/telegram_dispatcher.py --dry-run` shows `[DRY-RUN]`, live mode, probability 0.4166, threshold 0.1881, ELEVATED VOL EXPANSION RISK, audit SHA-256 4c1ae39a… | "The same model produces a deterministic pre-market briefing: live TabPFN-4 mode, probability 0.417 against a validation threshold of 0.188, regime call elevated, top drivers led by the IV/RV ratio, and a SHA-256 audit hash. Dry-run print only — no alert dispatched, no tokens; real send (--send + bot credentials) was never executed." |
| 2:03–2:18 | Limitations slide + repo URL + `OK — 0 findings` | "Honest limits: validation has 625 rows, R4 reuses validation for ensemble selection and the gate, and R0 is still slightly better on test BSS. Code, live report and tests are in the repository (currently private; dataset is an internal local-cache export)." |

## Numbers used (from `results/metrics.json`)

- Execution mode: `live`; `live_tabpfn_used: true`; `tabpfn-client 0.11.6`,
  `model_path="v4_default"`, seed 42; API credits/runtime not recorded in metrics.json.
- Champion: **R4 — Caruana Greedy Ensemble** (validation Brier 0.1756,
  validation PR-AUC 0.4599, validation BSS +0.1075).
- R4 ensemble weights: `tabpfn4_raw_native` 0.65 (13/20),
  `logistic_domain_imputed` 0.20 (4/20), `lightgbm_domain_native` 0.10 (2/20),
  `tabpfn4_domain_native` 0.05 (1/20); R2 imputed and logistic raw 0.00.
- Test snapshot (champion): ROC-AUC 0.6815 · PR-AUC 0.4295 · Brier 0.1668 ·
  BSS +0.0832 · Log-Loss 0.5107 · ECE 0.0404.
- R0 test snapshot (honest baseline): ROC-AUC 0.6780 · PR-AUC 0.4444 ·
  Brier 0.1661 · BSS +0.0876.
- Gate: R1 PASS vs R0 (ΔBrier −0.0032, ΔPR-AUC +0.0232); R2 FAIL vs R1
  (ΔBrier +0.0010, ΔPR-AUC −0.0055); R3 FAIL vs R1 (ΔBrier +0.0001,
  ΔPR-AUC +0.0011); R4 PASS vs R1 (ΔBrier −0.0003, ΔPR-AUC +0.0041).
- Native-NaN ablation (R2 imputed vs R3 native, live): validation Brier
  −0.000902 and validation PR-AUC +0.006636; test Brier −0.000471, test PR-AUC
  +0.000748.
- Supporting Door 08 live check: native NaN beats imputation on validation
  (Brier 0.2861 vs 0.2939, PR-AUC 0.6432 vs 0.6398); imputation is better on
  test (Brier 0.3140 vs 0.3228, PR-AUC 0.2386 vs 0.2306); both test BSS are
  negative due to prevalence shift.
- Latest signal: 2026-09-18 16:00 UTC, probability 0.4166 vs threshold 0.1881 →
  ELEVATED VOL EXPANSION RISK; briefing audit hash
  `4c1ae39a1153496229ed891972b1042af89d1158664add34af2ec48d83046044`.
- Runtime: live runtime/credits not recorded; offline-demo check ≈ 2 s (preserves live metrics;
  writes `results/metrics_offline_demo.json`).

## On-screen rules

- Label the committed chart and numbers as **Live TabPFN-4** (hosted
  `tabpfn-client`, `model_path="v4_default"`) — do not call them offline
  surrogate results. The offline-demo check is a separate labelled artifact.
- Show only repository-defined `test`-split numbers for final metrics; mark validation-only
  values for the deployment gate.
- Show the committed KC Terminal Card PNG/HTML (`results/autofit_progression.*`).
- Never show credentials, tokens, raw cache paths, absolute local paths or `.env` files.

## Checklist

- [x] 137.7 seconds at natural narration pace (within 240 s hard cap), 1080p, readable chart labels
- [x] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [x] Numbers match live `results/metrics.json` and `results/autofit_session_report.json`
- [x] Champion, gate outcome, Brier/BSS/PR-AUC, baseline comparison and limitations shown
- [x] Reproducible generator in repo: `src/record_demo_video.py` checks live metrics and script numbers, renders the six-scene deck with Playwright, synthesizes voice through `../shared/tts_voice.py` (local neural Kokoro TTS, `kokoro-onnx`, voice `af_heart`, speed 1.1, pronunciation normalization), encodes with ffmpeg through `../shared/demo_video.py`, and runs the optional `hex transcribe` check when `hex` is on PATH
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
