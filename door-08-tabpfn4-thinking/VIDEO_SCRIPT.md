# Door 08 — Video Script (~2 minutes 15 seconds, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 08 — TabPFN-4 Thinking |
| **Target length** | 135 seconds at natural narration pace (hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/pareto_thinking_tradeoff.png`, `results/regime_thinking_delta.png`, `results/*.html`, `results/metrics.json`, `results/timing.json` |
| **Mode note** | All numbers are **live TabPFN-4 API results** (`model_path="v4_default"`, `meta.live_tabpfn_used=true`). Wall-clock timings come from `results/timing.json`; the offline-demo surrogate path is separate and not shown as live. |

> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 134.8 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 6.7 MB.
> Scene starts: ≈0:00 title, 0:11 dataset, 0:29 method, 0:43 chart 1,
> 1:03 chart 2, 1:26 gate, 1:40 timing + ablation, 2:02 failure modes.
> Generated reproducibly by [`src/record_demo_video.py`](src/record_demo_video.py)
> (local neural Kokoro voice `af_heart` from `../shared/tts_voice.py`, speed 1.1,
> pronunciation normalization before synthesis; shared timeline/encoding helpers
> in `../shared/demo_video.py`; optional `hex transcribe` check when `hex` is on
> PATH; no API calls). The voice-over follows the script text above at a natural
> narration pace; scene lengths adapt to the spoken narration (about 10, 18, 14,
> 20, 22, 15, 21 and 13 seconds) and stay inside the 240-second hard cap.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:11 | Title card: Door 08 — TabPFN-4 Thinking · `Krupp Capital · Advent of TabPFN-4 2026` | "Is extra thinking compute worth its latency — and when should a fast path take the routine ticks? This time the numbers are live TabPFN-4 API results." |
| 0:11–0:29 | Dataset card: `door08_tabpfn4_thinking.parquet` — 4,344 rows, 9 PIT contexts, 26 features, 12 always-NaN option-surface features; split 3,042 / 654 / 648 | "Door 08 has 4,344 rows in one internal dataset across nine correlated market contexts with 26 point-in-time features. Twelve are always missing and us10y is all-NaN in train. Splits are 3,042 train, 654 validation, 648 test." |
| 0:29–0:43 | Method card: live hosted TabPFN-4 `v4_default`; Thinking ON pooled with `group_col=context`, `group_time_col=row_order`, `thinking_metric=log_loss`, efforts micro and mini; gate learned on validation only | "OFF is hosted TabPFN-4 v4_default. ON is pooled multi-context thinking at micro and mini effort, using context groups and row-order time hints. The gate and effort choice use validation only." |
| 0:43–1:03 | `results/pareto_thinking_tradeoff.png` (KC Terminal Card): Thinking OFF 3.85 ms, 119.52 ms for Thinking ON (micro), BSS −0.187 vs −0.396; gold 200 ms budget line | "On the held-out test split, Thinking OFF reaches Brier 0.3228 and BSS minus 0.187. Thinking ON micro is worse at Brier 0.3796 and BSS minus 0.396 — at 119.5 amortised milliseconds per test row on our wall-clock proxy — not single-tick latency." |
| 1:03–1:26 | `results/regime_thinking_delta.png`: 0dte +0.006, short_swing +0.092, swing −0.286; call out validation: ON worse on all three horizons | "Test Brier moves plus 0.006 in 0DTE, plus 0.092 in short swing, and minus 0.286 in swing. But validation is consistent against thinking: ON is worse on all three horizons, by 0.016, 0.017 and 0.004 Brier." |
| 1:26–1:40 | Gate card: `enabled_horizons = []`, 0% routed on validation and test, hybrid equals OFF; effort sweep micro 0.2983 vs mini 0.2985 validation Brier; medium skipped by quota cap | "So the validation-derived gate enables no horizon and routes zero percent of ticks to thinking. The hybrid is identical to Thinking OFF. Micro and mini were nearly tied on validation, and medium was skipped to respect the quota cap." |
| 1:40–2:02 | Timing + ablation slide: fit 1.58 s OFF vs 68.46 s ON (43 times); total 2.50 s vs 77.45 s; native NaN 0.3228, Active-13 identical, median-imputed keep-empty 0.3187 test Brier; bootstrap Brier CI OFF [0.295, 0.350] vs ON [0.352, 0.408] | "Live API time tells the cost story: 68 seconds to fit thinking versus 1.6 seconds for OFF. The ablation shows Active-13 is identical to native-26, while median imputation with keep-empty is slightly better on Brier. Cluster-bootstrap intervals stay wide and confirm OFF is better on pooled test." |
| 2:02–2:15 | Failure-mode slide: train positive rate 0.546 → test 0.284; all test BSS negative; test swing Brier 0.288 vs 0.574; repo URL + `OK — 0 findings` | "This is an honest negative result: Thinking ON did not generalize here, label drift is large, and the gate correctly refused it. Code, timing, tests and charts are in the repo with zero security findings." |
| 2:15 | End card (merged into scene 8): `github.com/maxkru92/Advent-of-tabpfn-2026-KC` · Door 08 · `python3 shared/security_scan.py --all` → 0 findings | — |

## On-screen rules

- Show **Live TabPFN-4 API** on screen wherever numbers appear; never imply the live numbers come from the offline surrogates.
- Show only held-out `test`-split numbers (repository-defined 70/15/15 per context) for test claims and label validation numbers as validation.
- Charts shown must be the committed KC Terminal Card PNG (`results/pareto_thinking_tradeoff.png`, `results/regime_thinking_delta.png`) or their `.html` versions — no Matplotlib screenshots.
- Report the negative result honestly: Thinking ON loses to OFF on validation for every horizon, the validation-derived gate enables no horizon (0% routed), and the old 90% gain-capture target is not met.
- Never show credentials, `.env`, raw cache paths, absolute local paths or environment files.

## Checklist

- [x] 134.8 s at natural narration pace (within 240-second hard cap), 1080p, readable chart labels
- [x] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [x] Numbers match live `results/metrics.json` and `results/timing.json`:
      test Brier OFF 0.3228 / ON 0.3796 / Hybrid 0.3228; BSS −0.187 / −0.396 / −0.187;
      test BSS CI OFF [−0.290, −0.082]; Δ Brier OFF−ON point −0.0568, CI [−0.0936, −0.0228];
      test Δ Brier 0dte +0.0064, short_swing +0.0921, swing −0.2863;
      validation ON−OFF Brier +0.0158 / +0.0165 / +0.0039; enabled_horizons [];
      efforts micro val 0.2983 / mini val 0.2985; fit 1.58 s vs 68.46 s; total 2.50 s vs 77.45 s;
      Pareto proxy 3.85 ms vs 119.52 ms; ablation test Brier native 0.3228, Active-13 0.3228
      (Δ 0.0000), imputed keep-empty 0.3187 (Δ −0.0041)
- [x] Baseline, calibration metrics (Brier, BSS, log loss), per-horizon table and `results/*.png` charts shown
- [x] Reproducible generator in repo: `src/record_demo_video.py` validates live metrics + timing, renders the eight-scene deck with both charts, synthesizes voice through `../shared/tts_voice.py` and encodes through `../shared/demo_video.py` (optional `hex transcribe` check when `hex` is on PATH)
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
