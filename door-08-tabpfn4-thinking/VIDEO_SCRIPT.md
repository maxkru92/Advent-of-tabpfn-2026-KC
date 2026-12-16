# Door 08 — Video Script (60 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 08 — TabPFN-4 Thinking |
| **Target length** | 60 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/*.png` charts, `results/*.html` live demo, `README.md` |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 08 — TabPFN-4 Thinking · `Krupp Capital · Advent of TabPFN-4` | "What happens when the in-context training window is the experiment?" |
| 0:08–0:20 | Dataset card: `door08_tabpfn4_thinking.parquet` — 4,344 rows, 9 PIT contexts, 26 features, 12 fully missing option-surface features | "Door 08 bundles nine point-in-time market contexts with 26 features; twelve are intentionally all-NaN." |
| 0:20–0:38 | Method: context ordering/size experiment, native NaN handling vs fit-on-train imputation, feature-group ablation | "We test context ordering and size, compare native NaN handling with train-only imputation, and ablate feature groups." |
| 0:38–0:52 | Result chart `results/*.png` (KC Terminal Card: per-context Brier bars, cyan TabPFN-4, muted baseline, gold threshold) + macro table | "Across the nine contexts, TabPFN-4 posts a macro Brier score of <Brier> and ROC-AUC of <ROC-AUC>, against <baseline> for the baseline." |
| 0:52–1:00 | Takeaway card + repo URL + `OK — 0 findings` security note | "One sentence: <takeaway>. Code, context splits and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric, context and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Report the macro mean across all nine contexts, not only the best context.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 60 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `src/` outputs and `results/metrics.json`
- [ ] Per-context + macro metrics, baseline and calibration shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
