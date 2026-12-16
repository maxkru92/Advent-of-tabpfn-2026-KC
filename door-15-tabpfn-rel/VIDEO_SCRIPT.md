# Door 15 — Video Script (60 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 15 — TabPFN REL |
| **Target length** | 60 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/*.png` charts, `results/*.html` live demo, `README.md` |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 15 — TabPFN REL · `Krupp Capital · Advent of TabPFN-4` | "A forecast is only as good as its confidence. Door 15 tests exactly that." |
| 0:08–0:20 | Dataset card: `door15_rel_vol_regime.parquet` — 4,164 hourly rows, 21 features, VIX term structure, 25.4% positive rate | "Door 15 is 4,164 hourly volatility-regime observations with 21 features from ES and the VIX term structure." |
| 0:20–0:38 | Method: chronological split, TabPFN-4 reliability pipeline, regime slices, selective prediction | "We predict next-4-hour volatility expansion, tune only on validation, and measure calibration by VIX regime." |
| 0:38–0:52 | Result chart `results/*.png` (KC Terminal Card: reliability curve, cyan TabPFN-4, muted baseline, gold diagonal/threshold) + metrics table | "On the official test split, TabPFN-4 delivers a Brier score of <Brier>, ECE of <ECE> and ROC-AUC of <ROC-AUC>, against <baseline> for the baseline." |
| 0:52–1:00 | Takeaway card + repo URL + `OK — 0 findings` security note | "One sentence: <takeaway>. Code, regime slices and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Show the baseline and at least one calibration metric (Brier, log loss or ECE).
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 60 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `src/` outputs and `results/metrics.json`
- [ ] Baseline, calibration metrics, regime slice and `results/*.png` chart shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
