# Door 10 — Best Predictive Agent

| | |
| --- | --- |
| **Deadline** | 2026-12-31 (31 December 2026) |
| **Status** | Open — scaffold, track brief pending |
| **Dataset** | Agent's choice from `shared/datasets/` or a clean, secret-free dataset added by the team |
| **Task** | Agentic predictive workflow built around TabPFN-4 |
| **Primary metrics** | Defined with the submission; must include calibration, a naive baseline and reproducibility |

## Objective

Build the best **predictive agent**: an agentic workflow that plans a
forecasting task, selects and validates features, builds in-context datasets,
runs TabPFN-4 (plus tool calls where useful), checks its own leakage and
calibration, and reports honest out-of-sample metrics.

This folder is an honest placeholder: the detailed agent track brief is still
being finalized. Shared datasets from Doors 01, 08 and 15 are available now if
the brief allows them.

## Example directions

- A tool-using agent that chooses between the shared datasets and produces a calibrated forecast report.
- A self-checking pipeline: leakage detector → feature builder → TabPFN-4 fit → calibration report.
- An agent that explains its context-window and feature-selection decisions.

## Guardrails

1. **No credential leakage:** the agent never prints or stores API keys; `.env` stays ignored; `python3 shared/security_scan.py` must report `0 findings`.
2. **No look-ahead:** every feature must be point-in-time; targets may only use future data for evaluation.
3. **Reproducible runs:** fixed seeds, pinned dependencies and a run log without secrets or local paths.
4. **Honest reporting:** report failed runs and calibration gaps; do not select hyperparameters on test.
5. **Cost and latency:** document runtime, token usage and model calls per run.

## Submission layout

```text
door-10-best-predictive-agent/
├── README.md
├── submission/            # agent code, config example (placeholders only), run instructions
└── results/               # metrics.json + benchmark.png + run_log.md (redacted)
```

**Status note:** Scaffold only; the benchmark contract and dataset link will
be published before the deadline.
