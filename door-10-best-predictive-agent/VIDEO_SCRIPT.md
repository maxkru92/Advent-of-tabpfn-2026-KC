# Door 10 — Video Script (~2 minutes, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 10 — Best Predictive Agent |
| **Target length** | 127 seconds at natural narration pace (hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/agent_prediction_output.png` / `.html`, `results/metrics.json`, `results/demo_transcript.json`, `results/demo_video.mp4`, `src/demo_cli.py --demo --live`, `README.md` |
| **Mode** | **Live TabPFN-4 verified** (`live_tabpfn_used = true`, `tabpfn-client 0.11.6`, `model_path = "v4_default"`); deterministic `--offline-demo` check saved separately |

> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 127.5 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 6.3 MB.
> Scene starts: ≈0:00 title, 0:11 architecture, 0:27 live demo lookup, 0:43 chart,
> 1:14 results table, 1:43 suite & takeaway. Generated reproducibly by
> [`src/record_demo_video.py`](src/record_demo_video.py) (local neural Kokoro
> voice `af_heart` from `../shared/tts_voice.py`, speed 1.1, pronunciation
> normalization before synthesis; shared timeline/encoding helpers in
> `../shared/demo_video.py`; optional `hex transcribe` check when `hex` is on
> PATH; no API calls). The voice-over follows the script text and live numbers
> above at a natural narration pace; scene lengths adapt to the spoken
> narration (about 10, 16, 16, 31, 29 and 24 seconds) and stay inside the
> 240-second hard cap.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:11 | Title card: Door 10 — Best Predictive Agent · `KRUPP CAPITAL · ADVENT OF TABPFN-4` | "Can an agent route a quant question, guard against leakage, and return a Platt-scaled, explainable live TabPFN-4 prediction — without a single hallucinated number?" |
| 0:11–0:27 | Architecture diagram: deterministic Router → LOOKUP / PREDICTION / ADVERSARIAL_LEAKAGE / AMBIGUOUS → Preflight Guardrail → live TabPFN-4 tool → LOFO explanation | "Stage one routes the question. Lookups go to exact pandas aggregations. Predictions pass a fail-closed preflight: row and feature limits, target validity, banned leakage columns, shuffled timestamps and split leakage are rejected before any model call." |
| 0:27–0:43 | Terminal: `.venv/bin/python -m src.demo_cli --demo --live` — query 1 | "In live mode, a lookup of the maximum VIX in the door15 test split returns 22.32 across 624 rows — identical to pandas. The credential comes from the gitignored local env file and is never printed." |
| 0:43–1:14 | Chart `results/agent_prediction_output.png` (KC Terminal Card: cyan Platt-scaled probability, 90% CI band, gold threshold 0.58) | "Live TabPFN-4 scores the 225 repository-defined 0dte test rows. The top window is ES 0DTE W4 at P equals 0.694, with a 90% interval of 0.498 to 0.890. All 15 of 15 windows clear 0.58 because validation-fitted Platt scaling shifted the mean probability to 0.633 against a 0.458 test positive rate." |
| 1:14–1:43 | Results table: live TabPFN-4 ROC-AUC 0.4254, PR-AUC 0.4261, Brier 0.2874, BSS −0.1576, ECE 0.1751 vs Logistic Regression AUC 0.4606 / Brier 0.2721, climatology Brier 0.2483; LOFO drivers vix, kyle_lambda, rv_30m | "On this small slice the live model is an honest negative result: it does not beat Logistic Regression on ROC-AUC, PR-AUC or Brier, and Brier is worse than the 0.2483 climatology — Brier Skill Score minus 0.158 and ECE 0.175. Top LOFO drivers are vix, kyle_lambda and rv_30m. Wide confidence intervals overlap the threshold; this is not a trade signal." |
| 1:43–2:07 | Demo adversarial/ambiguous trace, then closing card with repo URL + `32 tests passed · OK — 0 findings` | "Our 25-query suite checks eight prediction, six lookup, six ambiguous and five adversarial leakage prompts: the KC router passes 25 of 25 self-authored queries and blocks 5 of 5 leakage requests, versus 8 of 25 with zero leakage catch for an unchecked baseline. Vague questions get a clarifying question with concrete schema suggestions. Code, live metrics and charts are in this repository." |

## On-screen rules

- Show only repository-defined `test`-split numbers; label the metric, split and **live TabPFN-4 mode** on screen.
- Charts shown must be the committed KC Terminal Card PNG (`results/agent_prediction_output.png`) or the interactive HTML (`results/agent_prediction_output.html`) — no Matplotlib screenshots.
- Show the baseline, Brier / BSS / ECE and the negative-BSS limitation; never imply the threshold flags are trading edge.
- Never show credentials, the `TABPFN_TOKEN` or `TABPFN_API_KEY` values, raw cache paths, absolute local paths or environment files.

## Checklist

- [x] Within 240-second hard cap (127.5 s at natural narration pace), 1080p, readable chart labels
- [x] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json` (225 test rows, 26 features, 12 all-NaN)
- [x] Numbers match `results/metrics.json` and `results/demo_transcript.json`
- [x] Demo scenes as listed above: 1 LOOKUP query in terminal, PREDICTION result as chart/results table (not as terminal query), adversarial/ambiguous trace in closing scene — not all four demo queries shown in terminal
- [x] 25-query suite result (KC 25/25, leakage catch 5/5 vs unchecked 8/25, 0/5) shown
- [x] Baseline, calibration metrics and `results/agent_prediction_output.png` chart shown
- [x] Live mode and negative-BSS limitation stated honestly
- [x] Reproducible generator in repo: `src/record_demo_video.py` checks live metrics and transcript, parses narration from `VIDEO_SCRIPT.md`, renders the six-scene deck with Playwright, synthesizes voice through the shared helper `../shared/tts_voice.py` and encodes with ffmpeg through `../shared/demo_video.py`
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings` before publishing
