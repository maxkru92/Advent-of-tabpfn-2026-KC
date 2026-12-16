# Door 03 — Video Script (100 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 03 — Impress the Grandmaster · Track B "In the Wild" |
| **Target length** | 100 seconds (hard cap 120) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/autofit_progression.png`, `results/autofit_progression.html`, `results/autofit_session_report.json`, dry-run briefing terminal |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:10 | Title card: Door 03 — Impress the Grandmaster · Track B "In the Wild" · `Krupp Capital · Advent of TabPFN-4 2026` | "Door 03 Track B: a modelling loop that has to survive the wild — with a fail-closed data gate and an out-of-sample deployment gate." |
| 0:10–0:28 | Dataset cards: Door 15 primary (4,164 hourly rows, 21 PIT features, split 2,915 / 625 / 624) and Door 08 supporting (4,344 rows, 26 features, twelve fully missing contract features) | "We model next-four-hour volatility expansion on 4,164 hourly ES observations and use Door 08's native-NaN contract as a supporting pre-flight check." |
| 0:28–0:52 | Terminal: `python3 src/autofit_pipeline.py --offline-demo`; show rounds R0 → R4 and the gate column. Call out: "offline demo surrogate — live path implemented, not live API numbers." | "Every run first passes schema, NaN-drift and PIT-timestamp checks. Then five rounds run: naive logistic, raw TabPFN-4 path, domain features, native-NaN ablation, and a calibrated ensemble. A round is deployed only if validation Brier falls and validation PR-AUC rises." |
| 0:52–1:14 | Chart `results/autofit_progression.png` (KC Terminal Card: cyan/green BSS bars, violet/blue ROC-AUC lines, gold gate floor) + metrics table | "R1 and R2 pass the gate; R2 becomes champion with validation BSS 0.108 versus 0.090 for R0. R3 improves validation Brier slightly but loses PR-AUC, so the gate blocks it. R4 posts the best test BSS, 0.090, yet is not promoted. On the official test split the champion scores ROC-AUC 0.664, PR-AUC 0.411, Brier 0.169, BSS plus 0.071." |
| 1:14–1:28 | Terminal: `python3 src/telegram_dispatcher.py --dry-run` shows `[DRY-RUN]`, regime probability 0.3350, threshold 0.2647, ELEVATED VOL EXPANSION RISK, audit SHA-256 0bf4faed… | "The same model produces a deterministic pre-market briefing: probability 0.335 against a validation threshold of 0.265, regime call elevated, top drivers led by the IV/RV ratio, and a SHA-256 audit hash. Dry-run only, no tokens." |
| 1:28–1:40 | Limitations slide + repo URL + `OK — 0 findings` | "Honest limits: these are offline surrogate results, the validation split is 625 rows, and prevalence shifts across splits. Code, report and tests are in the public repo." |

## Numbers used (from `results/metrics.json`)

- Execution mode: `offline-demo`; engine label `TabPFN-4 · offline demo`
  (`tabpfn4_offline_surrogate`); `live_tabpfn_used: false`.
- Champion: **R2 — Domain Feature Engineering** (validation Brier 0.1755,
  validation PR-AUC 0.4858, validation BSS +0.1080).
- Test snapshot (champion): ROC-AUC 0.6641 · PR-AUC 0.4115 · Brier 0.1691 ·
  BSS +0.0710 · Log-Loss 0.5185 · ECE 0.0435.
- Gate: R1 PASS vs R0 (ΔBrier −0.0030, ΔPR-AUC +0.0402); R2 PASS vs R1
  (ΔBrier −0.0006, ΔPR-AUC +0.0130); R3 FAIL vs R2 (ΔBrier −0.0002,
  ΔPR-AUC −0.0072); R4 FAIL vs R2 (ΔBrier +0.0003, ΔPR-AUC −0.0231).
- Latest signal: 2026-09-18 16:00 UTC, probability 0.3350 vs threshold 0.2647 →
  ELEVATED VOL EXPANSION RISK; briefing audit hash
  `0bf4faedbf334de1e3c13560546169e67b22a0e51d02064cab411cde130dd0bd`.

## On-screen rules

- Label every chart and metric as **offline demo** (sklearn surrogate) — never
  claim live TabPFN-4 API results.
- Show only official `test`-split numbers for final metrics; mark validation-only
  values for the deployment gate.
- Show the committed KC Terminal Card PNG/HTML (`results/autofit_progression.*`).
- Never show credentials, tokens, raw cache paths, absolute local paths or `.env` files.

## Checklist

- [x] 100 seconds (within 60–120 s), 1080p, readable chart labels
- [x] Dataset facts match `README.md` and `shared/datasets/MANIFEST.json`
- [x] Numbers match `results/metrics.json` and `results/autofit_session_report.json`
- [x] Champion, gate outcome, Brier/BSS/PR-AUC, baseline comparison and limitations shown
- [x] `python3 shared/security_scan.py` → `OK — 0 findings` before publishing
