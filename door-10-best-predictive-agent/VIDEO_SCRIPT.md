# Door 10 — Video Script (90 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 10 — Best Predictive Agent |
| **Target length** | 90 seconds (hard cap 120) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/agent_prediction_output.png` / `.html`, `results/demo_transcript.json`, `src/demo_cli.py --demo --offline-demo`, `README.md` |
| **Mode** | Offline-demo verified (`tabpfn4_offline_surrogate`); live TabPFN-4 path implemented and fails closed without backend/key |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:10 | Title card: Door 10 — Best Predictive Agent · `KRUPP CAPITAL · ADVENT OF TABPFN-4` | "Can an agent route a quant question, guard against leakage, and return a calibrated, explainable prediction — without a single hallucinated number?" |
| 0:10–0:25 | Architecture diagram: deterministic Router → LOOKUP / PREDICTION / AMBIGUOUS → Preflight Guardrail → TabPFN-4 tool → LOFO explanation | "Stage one routes the question. Lookups go to exact pandas aggregations. Predictions pass a fail-closed preflight: row and feature limits, target validity, shuffled timestamps and split leakage are rejected before any model call." |
| 0:25–0:40 | Terminal: `python3 -m src.demo_cli --demo --offline-demo` — queries 1 and 2 | "A lookup of the maximum VIX in the door15 test split returns 22.32 across 624 rows — identical to pandas. A 0DTE prediction scores 225 official test rows through the offline-demo surrogate." |
| 0:40–0:58 | Chart `results/agent_prediction_output.png` (KC Terminal Card: cyan calibrated probability, 90% CI band, gold threshold 0.58) | "Two of fifteen 0DTE windows clear the 0.58 action threshold: SPY 0DTE W2 at P equals 0.62 with a 90% interval of 0.42 to 0.83, and SPY 0DTE W1 at 0.61. The interval overlaps the threshold — that is a research flag, not a trade signal." |
| 0:58–1:15 | Results table: AUC 0.5734, PR-AUC 0.5238, Brier 0.2657, BSS −0.0702, ECE 0.1458 vs Logistic Regression AUC 0.4606 / Brier 0.2721, climatology Brier 0.2483; LOFO drivers rv_30m, hy_corr, vix | "On the official 0dte test slice the offline-demo surrogate beats Logistic Regression and uncalibrated gradient boosting on ROC-AUC, PR-AUC and Brier — 0.5734 AUC and 0.5238 PR-AUC. But Brier is 0.2657, worse than the 0.2483 climatology: Brier Skill Score is minus 0.07 and ECE 0.146. Validation prevalence drifted from 0.587 to 0.458 in test, so calibration does not hold out of sample." |
| 1:15–1:30 | Demo trace for the ambiguous query, then closing card with repo URL + `22 tests passed · OK — 0 findings` | "Vague questions like 'How does the market look right now?' get a clarifying question with concrete schema suggestions instead of a guess. Router accuracy is 13 of 13. All results are offline-demo mode; the live TabPFN-4 path is implemented and fails closed without a backend or key. Code, metrics and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric, split and **offline-demo mode** on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/agent_prediction_output.png`) or the interactive HTML (`results/agent_prediction_output.html`) — no Matplotlib screenshots.
- Show the baseline, Brier / BSS / ECE and the negative-BSS limitation; never imply the threshold flags are trading edge.
- Never show credentials, the `TABPFN_API_KEY` value, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 90 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json` (225 test rows, 26 features, 12 all-NaN)
- [ ] Numbers match `results/metrics.json` and `results/demo_transcript.json`
- [ ] All four demo queries shown (1 LOOKUP, 2 PREDICTION, 1 AMBIGUOUS) with routing trace
- [ ] Baseline, calibration metrics and `results/agent_prediction_output.png` chart shown
- [ ] Offline-demo mode and negative-BSS limitation stated honestly
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
