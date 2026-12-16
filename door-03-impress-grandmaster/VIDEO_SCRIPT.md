# Door 03 — Video Script (60 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 03 — Impress the Grandmaster |
| **Target length** | 60 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/*.png` charts, `results/*.html` live demo, `README.md` |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 03 — Impress the Grandmaster · `Krupp Capital · Advent of TabPFN-4 2026` | "Door 03 is the open-format challenge: one standout, honest TabPFN-4 workflow." |
| 0:08–0:20 | Problem card: dataset and task summary (`<dataset>`, `<rows>` rows, `<features>` features) | "We chose <problem> because <reason>; the pipeline uses only point-in-time features." |
| 0:20–0:38 | Method: `src/` pipeline / key idea (feature engineering, context design, ensembling or interpretability) | "The core idea is <method>; we compare it against <baseline> on the same fixed split." |
| 0:38–0:52 | Result chart `results/*.png` (KC Terminal Card: cyan TabPFN-4, muted baseline, gold threshold) + metrics table | "On the official test split, our method reaches <metric> of <value> versus <baseline value> for the baseline, with a Brier score of <Brier>." |
| 0:52–1:00 | Takeaway card + repo URL + `OK — 0 findings` security note | "One sentence: <takeaway>. Code, charts and the reproducible run are in the public repo." |

## On-screen rules

- Show only official test-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Show the baseline and one calibration metric (Brier or log loss) next to the primary metric.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 60 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset and task facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `src/` outputs and `results/metrics.json`
- [ ] Baseline, calibration metric and `results/*.png` chart shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
