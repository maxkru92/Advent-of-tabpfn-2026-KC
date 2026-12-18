# Door 17 — Video Script (90 seconds)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 17 — Give Tabby Limbs |
| **Target length** | 90 seconds (hard cap 90) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/tabby_quadruped_control.gif`, `results/sim_surface_adaptation.png` + `.html`, `results/fall_warning_calibration.png` + `.html`, `README.md` |

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:08 | Title card: **Door 17 — Give Tabby Limbs** · Krupp Capital · Advent of TabPFN-4 2026 | "Door 17 gives a simulated quadruped limbs on ice — with TabPFN-4 in the loop." |
| 0:08–0:20 | Dataset card: 3,685 rows · 30 sensor channels · 8 joint torques · 45 MuJoCo Ant-v5 episodes; episode-disjoint splits train 1,516 / validation 988 / test 1,181 rows | "The self-contained sensor log has thirty channels: eighteen core states, eight joint velocities and four foot contacts. Sixteen icy test episodes are held out." |
| 0:20–0:36 | Method diagram: 30 sensors → 8 torques in ONE predict call; 400 dry + 200 ice context rows → 4,800 long-format rows; `fit_mode="fit_with_cache"`; 0.5 s warning gate; `z_future_5` TRAP crossed out; footnote: one guarded live run (3 fits · 254 predicts · 341.3 s) after fail-closed quota interruption | "TabPFN-4 predicts all eight torques in one call from a two-hundred-row icy context, with no gradient retraining. A calibrated fall warning gates a half-second crouch, and the leaky future sensor trap is excluded." |
| 0:36–0:54 | `results/sim_surface_adaptation.png` (KC Terminal Card: six bars, amber fall-rate line, gold 90-step target) | "On the held-out icy test split, the decision-rule winner is Ridge baseline (dry + k=200 ice): 62.75 mean episode reward, 80.1 survival steps and a 31.2 percent fall rate. The unadapted MLP falls 50.0 percent of episodes. The red leaky trap is excluded." |
| 0:54–1:10 | `results/fall_warning_calibration.png` (calibration bars + latency bars); metric strip: Brier 0.031 · BSS +0.363 · ECE-10 0.015 · cold fit 2.79 s · warm cached step mean 1365 ms | "The calibrated 0.5 s fall warning reaches a Brier score of 0.031, a Brier Skill Score of +0.363 and ECE-10 of 0.015. The few-shot cold fit takes 2.79 seconds; a warm cached step averages 1365 ms, including network round-trip and request pacing — not 20 Hz real-time serving." |
| 1:10–1:22 | `results/tabby_quadruped_control.gif`: unadapted policy slips on ice (falls at step 34) vs TabPFN-4 few-shot with live P_fall gauge (no gate trigger in this episode; max P_fall 0.054) (survives 100 steps) | "Replay from the live cache: episode test_gust_3100, icy_gust_perturbation. The unadapted policy falls after 34 steps; the adapted controller survives 100." |
| 1:22–1:30 | Takeaway card: Leaky TRAP excluded · verified live · 29 tests · `OK — 0 findings` · repo URL | "Few-shot TabPFN-4 adapts torque control from 200 icy rows, the guardrail excludes the leaky TRAP, and all code, data and charts are in the public repo." |

## On-screen rules

- Show only official `test`-split numbers; label the metric and split on screen.
- Show the committed KC Terminal Card PNG (`results/sim_surface_adaptation.png`, `results/fall_warning_calibration.png`) or the interactive HTML — no Matplotlib screenshots.
- Show the baseline and calibration metrics (Brier, BSS, ECE-10) next to the control metrics.
- Never show credentials, `.env`, raw cache paths or absolute local paths.
- State the timing caveat on screen: warm step includes network and 1.15 s request pacing; it is not 20 Hz real-time serving.
- Show the live-run provenance on the method card: one guarded live run after a fail-closed quota interruption; 3 fits, 254 predicts, 341.3 s; charts say "verified live" only when `meta.verified_live` is true.

## Final checks

- [x] 90 seconds or shorter, 1080p, readable chart labels
- [x] Numbers match `results/metrics.json`, `results/timing.json` and `results/live_cache_meta.json`
- [x] Baseline, calibration metric and both `results/*.png` charts shown
- [x] Leaky TRAP labelled and excluded
- [x] `python3 shared/security_scan.py --all` → `OK — 0 findings`
