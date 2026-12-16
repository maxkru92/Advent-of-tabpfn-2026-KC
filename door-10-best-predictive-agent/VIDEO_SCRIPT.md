# Door 10 — Video Script (60 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 10 — Best Predictive Agent |
| **Target length** | 60 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/*.png` charts, `results/*.html` live demo, `README.md` |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 10 — Best Predictive Agent · `Krupp Capital · Advent of TabPFN-4` | "Can an agent plan, validate and calibrate a TabPFN-4 forecast on its own?" |
| 0:08–0:20 | Agent flow: plan → feature selection → leakage check → TabPFN-4 fit → calibration report | "Our predictive agent plans the task, selects point-in-time features and checks its own leakage before fitting TabPFN-4." |
| 0:20–0:38 | Dataset and choice card (`<dataset>`, `<rows>` rows) + run cost/runtime summary | "It runs on <dataset>, against <baseline>, in <runtime> with documented model calls." |
| 0:38–0:52 | Result chart `results/*.png` (KC Terminal Card: cyan TabPFN-4 / agent, muted baseline, gold threshold) + metrics table | "On the official test split, the agent reaches <metric> of <value> with a Brier score of <Brier>, versus <baseline value> for the baseline." |
| 0:52–1:00 | Takeaway card + repo URL + `OK — 0 findings` security note | "One sentence: <takeaway>. The redacted run log, code and charts are in the public repo." |

## On-screen rules

- Show only official test-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Show the baseline, one calibration metric and runtime/cost.
- Never show credentials, tokens, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 60 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset and task facts match `README.md` and `shared/datasets/MANIFEST.json`
- [ ] Numbers match `src/` outputs and `results/metrics.json`
- [ ] Baseline, calibration metric, runtime and `results/*.png` chart shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
