# Door 01 — Video Script (60 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 01 — Go Big with TabPFN-4 |
| **Target length** | 60 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/*.png` charts, `results/*.html` live demo, `README.md` |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 01 — Go Big with TabPFN-4 · `Krupp Capital · Advent of TabPFN-4 2026` | "Can TabPFN-4 scale to a hundred thousand noisy intraday rows without leaking the future?" |
| 0:08–0:20 | Dataset card: `door01_go_big.parquet` — 107,969 RTH bars, 20 point-in-time features, chronological 70/15/15 split | "Door 01 gives us 107,969 ES intraday states with twenty point-in-time features and a strict chronological split." |
| 0:20–0:38 | Method: `src/` pipeline diagram / notebook — feature list, native NaN handling, train-only fit, baseline | "We train only on the official train split, keep missing values untouched, and compare TabPFN-4 against a <baseline>." |
| 0:38–0:52 | Result chart `results/*.png` (KC Terminal Card: cyan TabPFN-4, muted baseline, gold threshold) + metrics table | "On the official test split, TabPFN-4 reaches <ROC-AUC> ROC-AUC with a Brier score of <Brier>, versus <baseline score> for the baseline." |
| 0:52–1:00 | Takeaway card + repo URL + `OK — 0 findings` security note | "One sentence: <takeaway>. Code, data and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Show the baseline and one calibration metric (Brier or log loss) next to the primary metric.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 60 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `src/` outputs and `results/metrics.json`
- [ ] Baseline, calibration metric and `results/*.png` chart shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
