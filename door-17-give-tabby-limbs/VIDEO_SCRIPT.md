# Door 17 — Video Script (~100 seconds, natural narration pace)

**Krupp Capital · Advent of TabPFN-4 2026**

| | |
| --- | --- |
| **Door** | 17 — Give Tabby Limbs |
| **Target length** | ~100 seconds at natural narration pace (hard cap 240) |
| **Format** | Screen recording (16:9, 1080p) + voice-over |
| **Assets** | `results/tabby_quadruped_control.gif`, `results/sim_surface_adaptation.png` + `.html`, `results/fall_warning_calibration.png` + `.html`, `results/demo_video.mp4`, `README.md` |

> **Recorded demo:** [`results/demo_video.mp4`](results/demo_video.mp4) —
> 99.6 s, 1920×1080 (16:9), H.264 video + AAC stereo voice-over, 5.6 MB.
> Scene starts: ≈0:00 title, 0:06 dataset, 0:16 method, 0:30 chart 1,
> 0:52 chart 2, 1:17 replay, 1:29 takeaway. Generated reproducibly by
> [`src/record_demo_video.py`](src/record_demo_video.py) (local neural Kokoro
> voice `af_heart` from `../shared/tts_voice.py`, speed 1.1, pronunciation
> normalization before synthesis; shared timeline/encoding helpers in
> `../shared/demo_video.py`; optional `hex transcribe` check when `hex` is on
> PATH; no API calls). The voice-over reads the scene-plan narration below at
> a natural pace; scene lengths adapt to the spoken narration (about 6, 10,
> 14, 21, 25, 12 and 11 seconds) and stay inside the 240-second hard cap.

## Scene plan

| Time | Visual | Voice-over |
| --- | --- | --- |
| 0:00–0:06 | Title card: **Door 17 — Give Tabby Limbs** · Krupp Capital · Advent of TabPFN-4 2026 | "Door 17 gives a simulated quadruped limbs on ice — with TabPFN-4 in the loop." |
| 0:06–0:16 | Dataset card: 3,685 rows · 30 sensor channels · 8 joint torques · 45 MuJoCo Ant-v5 episodes; episode-disjoint splits train 1,516 / validation 988 / test 1,181 rows | "The self-contained sensor log has thirty channels: eighteen core states, eight joint velocities and four foot contacts. Sixteen icy test episodes are held out." |
| 0:16–0:30 | Method diagram: 30 sensors → 8 torques in ONE predict call; 400 dry + 200 ice context rows → 4,800 long-format rows; `fit_mode="fit_with_cache"`; 0.5 s warning gate; `z_future_5` TRAP crossed out; footnote: one guarded live run (3 fits · 254 predicts · 341.3 s) after fail-closed quota interruption | "TabPFN-4 predicts all eight torques in one batched call — active episodes times eight joints, the sim waits on the API — from four hundred dry plus two hundred icy context rows, six hundred sensor rows or forty-eight hundred long-format rows, with no gradient retraining. A calibrated fall warning gates a half-second crouch, and the leaky future sensor trap is excluded." |
| 0:30–0:52 | `results/sim_surface_adaptation.png` (KC Terminal Card: six bars, amber fall-rate line, gold 90-step target) | "On the held-out icy test split, the decision-rule winner is Ridge baseline (dry + k=200 ice): 62.75 mean episode reward, 80.1 survival steps and a 31.2 percent fall rate. The unadapted MLP falls 50.0 percent of episodes. The red leaky trap is excluded." |
| 0:52–1:17 | `results/fall_warning_calibration.png` (calibration bars + latency bars); metric strip: Brier 0.031 · BSS +0.363 · ECE-10 0.015 · cold fit 2.79 s · warm cached step mean 1365 ms | "The calibrated 0.5 s fall warning reaches Brier 0.031 and BSS +0.363 — post-calibration: raw, it is Brier 0.060 and BSS minus 0.222, and the gate fired once in sixteen episodes with no reward gain, 59.17 gated versus 59.26 ungated. A warm cached step averages 1365 ms, median 1156, max 12,103 — about twenty-seven times the fifty-millisecond budget, not real-time serving." |
| 1:17–1:29 | `results/tabby_quadruped_control.gif`: unadapted policy slips on ice (falls at step 34) vs TabPFN-4 few-shot with live P_fall gauge (no gate trigger in this episode; max P_fall 0.054) (survives 100 steps) | "Replay of cached actions, one selected episode, test_gust_3100, zero gate triggers, max fall probability 0.054: the unadapted policy falls after 34 steps, the adapted controller survives 100. Across all sixteen episodes the means are 75.2 steps and 43.8 percent falls for few-shot versus 79.6 steps and 50 percent for the MLP, and Ridge wins reward, 62.75 to 59.26." |
| 1:29–1:40 | Takeaway card: Leaky TRAP excluded · verified live · 29 tests · `OK — 0 findings` · repo URL | "Few-shot TabPFN-4 adapts torque control from 200 icy rows, the guardrail excludes the leaky TRAP, and all code, data and charts are in the public repo." |

## On-screen rules

- Show only self-generated, episode-disjoint held-out `test`-split numbers; label the metric and split on screen. Never call the split "official".
- Show the committed KC Terminal Card PNG (`results/sim_surface_adaptation.png`, `results/fall_warning_calibration.png`) or the interactive HTML — no Matplotlib screenshots.
- Show the baseline and calibration metrics (Brier, BSS, ECE-10) next to the control metrics.
- Never show credentials, `.env`, raw cache paths or absolute local paths.
- State the timing caveat on screen: warm step includes network and 1.15 s request pacing; it is not 20 Hz real-time serving.
- Show the live-run provenance on the method card: one guarded live run after a fail-closed quota interruption; 3 fits, 254 predicts, 341.3 s; charts say "verified live" only when `meta.verified_live` is true.

## Final checks

- [x] ~100 seconds at natural narration pace (99.6 s, within the 240-second hard cap), 1080p, readable chart labels
- [x] Numbers match `results/metrics.json`, `results/timing.json` and `results/live_cache_meta.json`
- [x] Baseline, calibration metric and both `results/*.png` charts shown
- [x] Leaky TRAP labelled and excluded
- [x] Reproducible generator in repo: `src/record_demo_video.py` validates live metrics/timing, reads narration from this script, renders the seven-scene deck with Playwright, synthesizes voice through `../shared/tts_voice.py` (Kokoro, `af_heart`, speed 1.1, pronunciation normalization), encodes with ffmpeg through `../shared/demo_video.py` and runs the optional `hex transcribe` check when `hex` is on PATH
- [x] 29 tests in `tests/test_door17.py` plus demo-video tests in `tests/test_record_demo_video.py` pass; `python3 shared/security_scan.py --all` → `OK — 0 findings`
