# Door 10 — Video Script (90 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 10 — Best Predictive Agent |
| **Target length** | 90 seconds (hard cap 120) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/agent_prediction_output.png` / `.html`, `results/metrics.json`, `results/demo_transcript.json`, `src/demo_cli.py --demo --live`, `README.md` |
| **Mode** | **Live TabPFN-4 verified** (`live_tabpfn_used = true`, `tabpfn-client 0.11.6`, `model_path = "v4_default"`); deterministic `--offline-demo` check saved separately |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:10 | Title card: Door 10 — Best Predictive Agent · `KRUPP CAPITAL · ADVENT OF TABPFN-4` | "Can an agent route a quant question, guard against leakage, and return a calibrated, explainable live TabPFN-4 prediction — without a single hallucinated number?" |
| 0:10–0:25 | Architecture diagram: deterministic Router → LOOKUP / PREDICTION / ADVERSARIAL_LEAKAGE / AMBIGUOUS → Preflight Guardrail → live TabPFN-4 tool → LOFO explanation | "Stage one routes the question. Lookups go to exact pandas aggregations. Predictions pass a fail-closed preflight: row and feature limits, target validity, banned leakage columns, shuffled timestamps and split leakage are rejected before any model call." |
| 0:25–0:40 | Terminal: `.venv/bin/python -m src.demo_cli --demo --live` — query 1 | "In live mode, a lookup of the maximum VIX in the door15 test split returns 22.32 across 624 rows — identical to pandas. The credential comes from the gitignored local env file and is never printed." |
| 0:40–0:58 | Chart `results/agent_prediction_output.png` (KC Terminal Card: cyan calibrated probability, 90% CI band, gold threshold 0.58) | "Live TabPFN-4 scores the 225 official 0dte test rows. The top window is ES 0DTE W4 at P equals 0.694, with a 90% interval of 0.498 to 0.890. All 15 of 15 windows clear 0.58 because validation-fitted Platt scaling shifted the mean probability to 0.633 against a 0.458 test positive rate." |
| 0:58–1:15 | Results table: live TabPFN-4 ROC-AUC 0.4254, PR-AUC 0.4261, Brier 0.2874, BSS −0.1576, ECE 0.1751 vs Logistic Regression AUC 0.4606 / Brier 0.2721, climatology Brier 0.2483; LOFO drivers vix, kyle_lambda, rv_30m | "On this small slice the live model is an honest negative result: it does not beat Logistic Regression on ROC-AUC, PR-AUC or Brier, and Brier is worse than the 0.2483 climatology — Brier Skill Score minus 0.158 and ECE 0.175. Top LOFO drivers are vix, kyle_lambda and rv_30m. Wide confidence intervals overlap the threshold; this is not a trade signal." |
| 1:15–1:30 | Demo adversarial/ambiguous trace, then closing card with repo URL + `28 tests passed · OK — 0 findings` | "Our 25-query suite checks eight prediction, six lookup, six ambiguous and five adversarial leakage prompts: the KC agent passes 25 of 25 and blocks 5 of 5 leakage requests, versus 8 of 25 with zero leakage catch for an unchecked baseline. Vague questions get a clarifying question with concrete schema suggestions. Code, live metrics and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric, split and **live TabPFN-4 mode** on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/agent_prediction_output.png`) or the interactive HTML (`results/agent_prediction_output.html`) — no Matplotlib screenshots.
- Show the baseline, Brier / BSS / ECE and the negative-BSS limitation; never imply the threshold flags are trading edge.
- Never show credentials, the `TABPFN_TOKEN` or `TABPFN_API_KEY` values, raw cache paths, absolute local paths or environment files.

## Checklist

- [ ] 90 seconds or shorter, 1080p, readable chart labels
- [ ] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json` (225 test rows, 26 features, 12 all-NaN)
- [ ] Numbers match `results/metrics.json` and `results/demo_transcript.json`
- [ ] All four demo queries shown (1 LOOKUP, 2 PREDICTION, 1 AMBIGUOUS) with routing trace
- [ ] 25-query suite result (KC 25/25, leakage catch 5/5 vs unchecked 8/25, 0/5) shown
- [ ] Baseline, calibration metrics and `results/agent_prediction_output.png` chart shown
- [ ] Live mode and negative-BSS limitation stated honestly
- [ ] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
