# Door 08 — Video Script (105 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 08 — TabPFN-4 Thinking |
| **Target length** | 105 seconds (within 60–120 s) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/pareto_thinking_tradeoff.png`, `results/regime_thinking_delta.png`, `results/*.html`, `results/metrics.json` |
| **Mode note** | All numbers are **offline-demo surrogates** on the official splits, not live TabPFN-4 API results. |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:10 | Title card: Door 08 — TabPFN-4 Thinking · `Krupp Capital · Advent of TabPFN-4 2026` | "Is extra thinking compute worth its latency — and when should a fast path take the routine ticks?" |
| 0:10–0:25 | Dataset card: `door08_tabpfn4_thinking.parquet` — 4,344 rows, 9 PIT contexts, 26 features, 12 always-NaN option-surface features; split 3,042 / 654 / 648 | "Door 08 has 4,344 rows across nine market contexts with 26 point-in-time features. Twelve are always missing. Splits are 3,042 train, 654 validation, 648 test." |
| 0:25–0:40 | Method: Thinking OFF = fast logistic surrogate; Thinking ON = HistGradientBoosting + ExtraTrees + RandomForest; gate = `0dte` uncertainty < 0.04 or effective missingness > 20% | "In this offline demo, OFF is a fast logistic model, ON is a nonlinear ensemble. The gate runs OFF first and escalates uncertain 0DTE ticks or high-missingness rows." |
| 0:40–0:58 | `results/pareto_thinking_tradeoff.png` (KC Terminal Card): OFF 0.74 ms mean, hybrid 4.30 ms, ON 28.71 ms; BSS −0.161, −0.162, −0.050; gold 200 ms budget line | "On the official test split, Thinking ON improves Brier score from 0.316 to 0.285, and Brier Skill Score from −0.161 to −0.050 — at 39 times the mean compute of OFF." |
| 0:58–1:15 | `results/regime_thinking_delta.png`: 0dte +0.005, short_swing −0.007, swing +0.098; call out validation: ON worse than OFF (0.258 vs 0.235) | "But the gain is not where the gate looks. Test improvement is plus 0.098 in swing, plus 0.005 in 0DTE, and minus 0.007 in short swing. Validation actually preferred OFF, 0.235 versus 0.258." |
| 1:15–1:30 | Gate card: margin 0.04 tuned on validation, validation routed 20.8%, test routed 16.5%, capture ratio −0.5% (0.9 target missed); hybrid p99 32.71 ms, ON p99 39.33 ms, OFF p99 0.97 ms — all under 200 ms | "The validation-tuned gate routes 20.8 percent of validation and 16.5 percent of test ticks to ON, about 13 percent extra latency versus always-ON, inside the 25 percent target. But it captures none of the pooled ON test gain: the 0.9 target is not met." |
| 1:30–1:45 | Failure-mode slide: train positive rate 0.546 → test 0.284; test swing positive rate 0.093; native NaN ablation test Brier 0.2929 vs 0.2939; side-by-side repo URL + `OK — 0 findings` | "Label drift is large: test positive rate falls from 0.546 to 0.284. All test Brier Skill Scores are negative, and native NaN handling only beats imputation by 0.0010 Brier. Honest conclusion: re-validate the gate on fresher data. Code, tests and charts are in the public repo." |
| 1:45 | End card: `github.com/maxkru92/Advent-of-tabpfn-2026-KC` · Door 08 · `python3 shared/security_scan.py` → 0 findings | — |

## On-screen rules

- Show **offline-demo** on screen wherever numbers appear; never imply these are live TabPFN-4 API results.
- Show only official `test`-split numbers for test claims and label validation numbers as validation.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Report the negative result honestly: the hybrid gate target (90% gain capture at ~25% extra latency) is not met; latency target is met.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [x] 105 seconds (within 60–120 s), 1080p, readable chart labels
- [x] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [x] Numbers match `src/` outputs and `results/metrics.json` (OFF 0.3157 → ON 0.2854 test Brier; BSS −0.161 → −0.050; hybrid capture −0.5%; routed 20.8% validation / 16.5% test; latencies 0.74 / 4.30 / 28.71 ms mean and 0.97 / 32.71 / 39.33 ms p99; NaN ablation 0.2929 vs 0.2939)
- [x] Baseline, calibration metrics (Brier, BSS, log loss), per-horizon table and `results/*.png` charts shown
- [x] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
