# Door 24 — Video Script (60 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 24 — Upcoming (opens 2026-12-24) |
| **Target length** | 60 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/*.png` charts, `results/*.html` live demo, `README.md` |

> Scaffold: replace every `<placeholder>` and scene note on 2026-12-24 using
> [`../shared/DOOR_PROMPT_TEMPLATE.md`](../shared/DOOR_PROMPT_TEMPLATE.md).

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: Door 24 — `<track name>` · `Krupp Capital · Advent of TabPFN-4 2026` | `<hook question>` |
| 0:08–0:20 | Dataset card: `<dataset>` — `<rows>` rows, `<features>` features, splits, positive rate | "Door 24 gives us `<rows>` rows with `<features>` point-in-time features and a strict chronological split." |
| 0:20–0:38 | Method: `src/` pipeline, key idea, baseline | "We train only on the official train split and compare TabPFN-4 against `<baseline>`." |
| 0:38–0:52 | Result chart `results/*.png` (KC Terminal Card: cyan TabPFN-4, muted baseline, gold threshold) + metrics table | "On the official test split, TabPFN-4 reaches `<metric>` of `<value>` with a Brier score of `<Brier>`, versus `<baseline value>` for the baseline." |
| 0:52–1:00 | Takeaway card + repo URL + `OK — 0 findings` security note | "One sentence: `<takeaway>`. Code, data and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/*.png`) or the interactive HTML (`results/*.html`) — no Matplotlib screenshots.
- Show the baseline and one calibration metric (Brier or log loss) next to the primary metric.
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Opening-day checklist

- [ ] Replace all placeholders with the final Door 24 facts (README, root README, manifest)
- [ ] 60 seconds or shorter, 1080p, readable chart labels
- [ ] Numbers match `src/` outputs and `results/metrics.json`
- [ ] Baseline, calibration metric and `results/*.png` chart shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
