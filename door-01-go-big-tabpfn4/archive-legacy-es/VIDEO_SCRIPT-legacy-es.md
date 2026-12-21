# Door 01 — Video Script (~3 minutes, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 01 — Go Big with TabPFN-4 |
| **Target length** | 180 seconds at natural narration pace (hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/scaling_auc_vs_rows.png`, `results/tail_calibration_reliability.png`, interactive `.html` versions, `results/metrics.json`, `results/demo_video.mp4`, `README.md` |

> All numbers below are from `results/metrics.json` in **live TabPFN-4 mode**
> (`live_tabpfn_used: true`, `tabpfn-client` 0.11.2+ with
> `model_path="v4_default"` on the held-out chronological test split,
> repo-defined 70/15/15 session split; dataset is an internal cache export,
> 107,969 rows, max context 74,579 — Track 3 context-scaling study, not a
> 10M-row run; live API fit + predict totalled 71.131 s over 11 calls). The offline-demo
> surrogate check is stored separately in `results/metrics_offline_demo.json`
> and is not used in this script.
>
> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 178.4 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 9.0 MB.
> Scene starts: ≈0:00 title, 0:10 dataset, 0:32 method, 1:05 chart 1,
> 1:58 chart 2, 2:45 decision rule. Generated reproducibly by
> [`src/record_demo_video.py`](src/record_demo_video.py) (local neural Kokoro
> voice `af_heart` from `../shared/tts_voice.py`, speed 1.1, pronunciation
> normalization before synthesis; shared timeline/encoding helpers in
> `../shared/demo_video.py`; optional `hex transcribe` check when `hex` is on
> PATH; no API calls). The voice-over follows the script text and live numbers
> above at a natural narration pace; scene lengths adapt to the spoken
> narration (about 10, 22, 33, 53, 47 and 14 seconds) and stay inside the
> 240-second hard cap.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:10 | Title card: Door 01 — Go Big with TabPFN-4 · `Krupp Capital · Advent of TabPFN-4 2026` | "Can TabPFN-4 scale to seventy-five thousand noisy intraday rows without leaking the future? And what breaks when we shrink the context to ten thousand rows?" |
| 0:10–0:32 | Dataset card: `door01_go_big.parquet` — 107,969 ES RTH bars, 20 point-in-time features, chronological split 74,969 / 16,200 / 16,800. Callout: embargo drops the last train session (390 rows) → 74,579 eligible train rows; test evaluated once (16,800 rows; 44 NY sessions) | "Door 01 has 107,969 ES intraday states with twenty point-in-time features. We drop the final train session — 390 rows — before validation, leaving 74,579 eligible train rows and a clean 16,800-row test split across 44 sessions." |
| 0:32–1:05 | Method card: live TabPFN-4 API (`model_path=v4_default`, 11 calls, 207,033 estimated credits), contexts 2k, 5k, 10k, 25k, 50k, full; recency-weighted arm with half-life chosen on validation; session-cluster bootstrap 1,000 reps; disjoint step=15 check; selective prediction; high-vol stress proxy = top quartile of train-standardized VIX, 60m realized vol and range; 5,608 test rows (33.4%) in the tail slice | "We grow the in-context window from two thousand to all 74,579 eligible rows with live TabPFN-4, cached for reproducibility. On top we test exponential recency weights with half-life picked on validation, a thousand-replicate session-cluster bootstrap, a disjoint every-fifteenth-bar check, and selective prediction. The high-volatility stress slice is the top quartile of a train-only VIX, realized-vol and range composite — 5,608 test rows." |
| 1:05–1:58 | Chart 1 `results/scaling_auc_vs_rows.png` (cyan live TabPFN-4 PR-AUC and dashed BSS, red HistGB, gold 10k markLine) | "The full-context live TabPFN-4 reaches PR-AUC 0.501, Brier 0.2501, Brier Skill Score plus 0.0000 and ECE 0.024, up from PR-AUC 0.496, Brier 0.2544, BSS minus 0.017 and ECE 0.058 at the classic 10k subsample. ROC-AUC rises from 0.506 to 0.529 and beats HistGradientBoosting at 0.504 and Logistic Regression at 0.505. The paired session bootstrap shows the Brier and BSS gains over 10k have confidence intervals excluding zero, while the PR-AUC delta interval is wide." |
| 1:58–2:45 | Chart 2 `results/tail_calibration_reliability.png` (cyan full context close to the gold diagonal, red 10k subsample far off) + honesty callouts | "In the high-volatility tail, full context improves ECE from 0.094 to 0.046 and Brier from 0.257 to 0.253, but the ranking gain is modest — PR-AUC 0.471 to 0.475 — and HistGB actually ranks that slice higher at 0.497 PR-AUC with worse calibration. The validation-selected 90-session recency arm gives ECE 0.0425 but its test deltas versus unweighted full are null within confidence intervals. Selective prediction is also not a free lunch: accuracy goes from 52.1 percent to 53.0 percent at 54 percent coverage, then flattens." |
| 2:45–2:58 | Decision rule card: "Serve unweighted full context (74,579) · reject recency weighting under Brier gate · no selective filter · no trading claim (BSS = 0)" + repo URL `github.com/maxkru92/Advent-of-tabpfn-2026-KC` + `OK — 0 findings` | "Our decision rule: serve the full embargoed context, keep recency weighting out under the Brier gate, skip the confidence filter, and make no trading claim. Code, live metrics, cached predictions and charts are in the repo." |

## On-screen rules

- Label every chart and table as **live TabPFN-4** (`live_tabpfn_used: true`,
  `model_path="v4_default"`); never quote offline-demo surrogate numbers as
  live results.
- Show only held-out `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG
  (`results/scaling_auc_vs_rows.png`, `results/tail_calibration_reliability.png`)
  or the interactive HTML versions (both titles carry the live TabPFN-4 label).
- Always show one baseline (HistGradientBoosting or Logistic Regression) and
  one calibration metric (ECE or Brier) next to ranking metrics.
- Mention the honest caveats: full-context BSS is +0.000016; HistGB has higher
  high-vol PR-AUC (0.4967 vs 0.4755); recency weighting and selective
  prediction do not pass on test; test has 44 sessions and wide cluster
  bootstrap intervals.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [x] Within 240-second hard cap (178.4 s at natural narration pace), 1920×1080, readable chart labels
- [x] Dataset and embargo facts match `README.md` and `results/metrics.json`
- [x] All numbers match live `results/metrics.json`
- [x] Live TabPFN-4 mode stated on screen and in voice-over
- [x] Baseline, calibration metric and both `results/*.png` charts shown
- [x] Reproducible generator in repo: `src/record_demo_video.py` checks live metrics, renders the six-scene deck with Playwright, synthesizes voice through the shared helper `../shared/tts_voice.py` (local neural Kokoro TTS, `kokoro-onnx`, voice `af_heart`, speed 1.1, pronunciation normalization), encodes with ffmpeg through `../shared/demo_video.py`, and runs the optional `hex transcribe` check when `hex` is on PATH
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
