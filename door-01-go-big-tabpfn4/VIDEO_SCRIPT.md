# Door 01 — Video Script (90 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 01 — Go Big with TabPFN-4 |
| **Target length** | 90 seconds (hard cap 120) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/scaling_auc_vs_rows.png`, `results/tail_calibration_reliability.png`, interactive `.html` versions, `results/metrics.json`, `README.md` |

> All numbers below are from `results/metrics.json` in **offline-demo mode**
> (deterministic sklearn surrogate for the TabPFN-4 arm on the official test
> split; not a live TabPFN-4 API run). Say "offline-demo surrogate" on screen
> and in the voice-over whenever a TabPFN-4 number is shown.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:10 | Title card: Door 01 — Go Big with TabPFN-4 · `Krupp Capital · Advent of TabPFN-4 2026` | "Can TabPFN-4 scale to a hundred thousand noisy intraday rows without leaking the future? And what breaks when we shrink the context to ten thousand rows?" |
| 0:10–0:25 | Dataset card: `door01_go_big.parquet` — 107,969 ES RTH bars, 20 point-in-time features, chronological split 74,969 / 16,200 / 16,800. Callout: embargo drops the last train session (390 rows) → 74,579 eligible train rows; test evaluated once (16,800 rows) | "Door 01 has 107,969 ES intraday states with twenty point-in-time features. We drop the final train session — 390 rows — before validation, leaving 74,579 eligible train rows and a clean 16,800-row test split." |
| 0:25–0:45 | Method diagram: contexts 2k, 5k, 10k, 25k, 50k, full; three arms (TabPFN-4 · offline demo surrogate, HistGradientBoosting, Logistic Regression); high-vol stress proxy = top quartile of train-standardized VIX, 60m realized vol and range; 5,608 test rows (33.4%) in the tail slice | "We grow the in-context window from two thousand to all 74,579 eligible rows, always using the most recent rows in chronological order. The TabPFN-4 arm is an offline-demo surrogate in this run; baselines are gradient boosting and logistic regression. The high-vol stress slice is the top quartile of a train-only VIX, realized-vol and range composite — 5,608 test rows." |
| 0:45–1:05 | Chart 1 `results/scaling_auc_vs_rows.png` (cyan TabPFN-4 PR-AUC and dashed BSS, red HistGB, gold 10k markLine) | "The full-context surrogate reaches PR-AUC 0.501 and a Brier Skill Score of -0.002, up from 0.486 and -0.099 at the classic 10k subsample. HistGradientBoosting ends at 0.493 PR-AUC and -0.012 BSS; ECE improves from 0.124 at 10k to 0.030 at full context." |
| 1:05–1:25 | Chart 2 `results/tail_calibration_reliability.png` (cyan full context close to the gold diagonal, red 10k subsample far off) + tail table | "The killer result is in the high-volatility tail: at 10k rows the surrogate has ECE 0.182 and Brier 0.292; at full context ECE drops to 0.044 and Brier to 0.251, while PR-AUC rises from 0.464 to 0.508 and BSS from -0.171 to -0.004. Same pattern for both baselines." |
| 1:25–1:35 | Decision rule card: "Serve full context (74,579) · reject 10k–50k for high-vol tail · no trading claim (BSS ≈ 0)" + repo URL `github.com/maxkru92/Advent-of-tabpfn-2026-KC` + `OK — 0 findings` | "Our decision rule: serve the full embargoed context and reject 10k to 50k windows for tail decisions without recalibration. Overall skill is near zero, so this is a calibration benchmark, not a trading claim. Code, metrics and charts are in the public repo." |

## On-screen rules

- Label every chart and table as **offline-demo surrogate** (TabPFN-4 arm);
  never present offline numbers as live TabPFN-4 API results.
- Show only official `test`-split numbers; label the metric and split on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/scaling_auc_vs_rows.png`,
  `results/tail_calibration_reliability.png`) or the interactive HTML versions.
- Always show one baseline (HistGradientBoosting or Logistic Regression) and
  one calibration metric (ECE or Brier) next to ranking metrics.
- Mention the honest caveat: full-context BSS is -0.002, and Logistic
  Regression has slightly lower ECE (0.024 vs 0.030).
- Never show credentials, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 90 seconds or shorter (hard cap 120), 1080p, readable chart labels
- [ ] Dataset and embargo facts match `README.md` and `results/metrics.json`
- [ ] All numbers match `results/metrics.json`
- [ ] Offline-demo mode stated on screen and in voice-over
- [ ] Baseline, calibration metric and both `results/*.png` charts shown
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
