# Door 17 — Opening-Day Playbook

**Krupp Capital · Advent of TabPFN-4 2026** · Opening day: **2026-12-17**

This playbook is executable before the official brief exists. The brief, dataset,
target, metrics, and deadline are **not invented here**: resolve every `<...>`
placeholder from the official Door 17 brief first, then execute top to bottom.

## 0. Preflight (5 minutes)

- [ ] Read the official brief and record: deadline, task type, dataset path,
      rows, features, target, positive rate, official split, primary metric(s),
      baseline requirement, submission format.
- [ ] Confirm the door folder is `door-17-upcoming/` or rename it to the final
      track slug; update `pyproject.toml`, `src/__init__.py`, and the root
      `README.md` row (Status Open, opens, deadline, dataset).
- [ ] Confirm the ignored repo-root `.env` or process environment provides
      `TABPFN_TOKEN` without printing its value; confirm `.env` stays gitignored.
- [ ] Confirm the shared renderer works: `python3 shared/kc_echarts_renderer.py`.
- [ ] Do **not** start a live API call until the protocol and data gate pass.

## 1. Brief intake checklist

Fill `README.md` (Objective, Dataset, Protocol, status table) and
`VIDEO_SCRIPT.md` from the brief only. Record these facts in a short note:

| Field | Source | Value |
| --- | --- | --- |
| Deadline / submission format | official brief | `<...>` |
| Task / label definition | official brief | `<...>` |
| Official dataset & provenance | brief + `shared/datasets/MANIFEST.json` | `<...>` |
| Rows / features / positive rate | dataset + manifest | `<...>` |
| Official split policy | brief / manifest | `<...>` |
| Primary metric(s) | brief | `<...>` |
| Required baseline / calibration | brief | `<...>` |

If the brief is silent on a field, mark it and choose the conservative default
under "Mandatory protocol" below; never guess task facts silently.

## 2. Select and gate the local KC dataset

List available manifest datasets with the reusable skeleton:

```bash
.venv/bin/python door-17-upcoming/src/data_gate.py --list-candidates
```

Current local candidates in `shared/datasets/MANIFEST.json` (use only if the
official brief matches; do not assume Door 17 uses any of them):

| Dataset id | Rows | Features | Split policy (manifest) | Target |
| --- | ---: | ---: | --- | --- |
| `door01_go_big` | 107,969 | 20 | chronological 70/15/15 by ET session date | binary |
| `door08_tabpfn4_thinking` | 4,344 | 26 | chronological 70/15/15 by row order per context (9 contexts) | binary |
| `door15_rel_vol_regime` | 4,164 | 21 | chronological 70/15/15 by timestamp | binary |

Read-only local caches listed in the manifest (inventory only, never commit raw
data): `MDQO_v3_Complete` (`bars_*.jsonl.gz`, `context_*.npz`, snapshot parquet),
`trading suite v12` (hourly GEX/VIX CSVs), `Data-Warehouse-KC` (schema reference
only), `orderflow-terminal` (no local parquet/duckdb cache).

Rules:

- Prefer the official dataset named in the brief. If it comes from a local cache,
  document source path, transformations, point-in-time rules, missingness, row
  count, and SHA-256 in `shared/datasets/MANIFEST.json`; use the existing export
  pattern in `shared/extract_clean_datasets.py`; never commit raw caches.
- If the brief supplies a new dataset, add its manifest entry and parquet under
  `shared/datasets/` (or document why it stays local and how to fetch it).
- Copy the manifest contract into `src/data_gate.py` and make it fail-closed
  before any modeling:

```bash
.venv/bin/python door-17-upcoming/src/data_gate.py --validate door15_rel_vol_regime
```

The gate must reject missing/unexpected columns, non-numeric features, non-binary
or NaN targets, split labels other than `train/validation/test`, empty splits,
feature names with target/future tokens (`target`, `label`, `future`, `forward`,
`leak`, `lookahead`), duplicate row ids when `row_id_column` is configured (or
when `row_id` / `id` appears in `meta_columns`), and non-chronological split
blocks. For timestamp data use `time_column="ts_utc"`; for per-context row-order
data use `order_column="row_order"` with `group_column="context"`.

## 3. Mandatory protocol

1. **Chronological split only.** Train earliest, validation next, test latest;
   never shuffle or random-split; never tune on test. For timestamp panels require
   monotonic timestamps per block and `max(train) < min(validation)` plus
   `max(validation) < min(test)`. For grouped row-order panels require
   contiguous `0..n-1` orders per group and chronological split blocks per group.
   Use an embargo only if the brief or label horizon requires it, and document it.
2. **Naive + GBDT baselines on the same split.** At minimum: one naive baseline
   (for example training-prevalence/constant predictor, or the brief's baseline)
   and one gradient-boosted tree baseline (`HistGradientBoostingClassifier` with
   native NaN handling or LightGBM, fixed seed). Report all arms on the exact same
   official test rows.
3. **Proper scoring rules.** Always report **Brier**, **BSS** (against training
   prevalence climatology: `1 - Brier_model / Brier_climatology`), and **ECE**
   (reliability bins), plus the brief's primary metric and **ROC-AUC / PR-AUC**
   where applicable. Use fixed seeds and bootstrap confidence intervals if the
   brief allows; keep wall-clock timings out of `metrics.json`.
4. **Red-team Leaky-Control.** Build one deliberately leaky negative control
   (for example a target-derived feature, future value, or naive row-order join)
   to show how much leakage inflates the score. Report it separately, mark it
   `leaky_control: true`, and **exclude it from the clean decision rule/winner**.
   Production features must still pass the data gate; never ship the leaky
   column in the clean contract.
5. **Live TabPFN-4 path.** Use hosted `tabpfn-client>=0.11.2` (Python >= 3.10),
   `model_path="v4_default"`, credential from `TABPFN_TOKEN` in the environment
   or the ignored repo-root `.env` (never log/commit it). `--live` is fail-closed:
   a missing token or client raises and produces **no** live result. Record live
   probabilities in `results/live_cache.npz` (atomic write, with metadata JSON)
   and per-call wall-clock timings in `results/timing.json`; record
   `live_tabpfn_used: true` and `execution_mode: "live"` in `metrics.json`.
   Run `src/live_client.py --offline-demo` first for a deterministic surrogate
   smoke check; `--offline-demo` fits a tiny labelled smoke surrogate, writes a
   clearly marked `skeleton_smoke_only` artifact to
   `results/metrics_offline_demo.json` when live `results/metrics.json` exists
   (otherwise `results/metrics.json`), and never overwrites live artifacts
   (`metrics.json`, `live_cache.npz`, `timing.json`). Do not re-run cached live
   calls unnecessarily.
6. **KC ECharts charts only.** Build options from measured `metrics.json` /
   `timing.json` with `src/plot_template.py`, which calls
   `render_kc_chart(...)` from `../shared/kc_echarts_renderer.py` and follows
   `../shared/CHART_GUIDELINES.md`. Commit a deterministic 2× Retina
   **1400×820 PNG** plus standalone **HTML** in `results/` for every chart.
   Bottom legend must list every series; TabPFN-4 is cyan (`#00e5ff`), baseline
   muted/red, thresholds gold dashed; include takeaway and
   `source · rows · metric` provenance. Embed PNGs with relative paths in
   `README.md`; visually inspect titles, labels, legend, and mode labels. No
   Matplotlib/Seaborn.
7. **Final gates.** Run from the repo root:

```bash
.venv/bin/python -m pytest -q tests door-01-go-big-tabpfn4/tests door-03-impress-grandmaster/tests door-08-tabpfn4-thinking/tests door-10-best-predictive-agent/tests door-15-tabpfn-rel/tests door-17-upcoming/tests
python3 shared/security_scan.py --all
.venv/bin/python door-17-upcoming/src/data_gate.py --validate <dataset_id>
```

`pytest` must stay green (existing 106 tests + skeleton tests), the security scan
must print `OK — 0 findings`, and no secrets, raw caches, `.env`, or absolute
local paths may be committed.

## 4. Opening-day execution order (suggested)

1. **T+0–15 min:** Brief intake; fill README placeholders; update folder/package
   and root README; register dataset contract in `MANIFEST.json` if needed.
2. **T+15–30 min:** Freeze `DatasetSchema`; run the data gate; confirm split
   counts, positive rate, missingness, and point-in-time timestamps.
3. **T+30–60 min:** Implement the benchmark entrypoint in `src/` (use the
   skeleton modules); run naive + GBDT baselines and the leaky control; write
   clean `results/metrics.json` without wall-clock fields.
4. **T+60–90 min:** Run live TabPFN-4 once with cache/timing; verify
   `results/live_cache.npz`, `results/timing.json`, and live flags in
   `results/metrics.json`; run `--offline-demo` to confirm it writes
   `metrics_offline_demo.json` when live metrics exist.
5. **T+90–120 min:** Render all charts via `src/plot_template.py` (1400×820 PNG
   + HTML), inspect PNGs visually, embed them in `README.md`.
6. **T+120–150 min:** Update `VIDEO_SCRIPT.md` with final 60-second scenes and
   numbers; run full pytest + `security_scan.py --all`; commit and push to
   `origin main`.

## 5. Acceptance checklist

- [ ] Official brief captured in `README.md` (Status Open, deadline, dataset,
      task, primary metrics) and `VIDEO_SCRIPT.md`; no invented facts.
- [ ] `shared/datasets/MANIFEST.json` contains the official dataset contract
      (schema, target, split, provenance, missingness) or documents the local
      fetch path; no raw data committed.
- [ ] `src/data_gate.py` validates schema, chronological split, and leakage
      guards fail-closed; run it on the final dataset.
- [ ] Naive + GBDT baselines, Brier/BSS/ECE, primary metric, and separate
      leaky-control results are in `results/metrics.json`; clean winner excludes
      leaky control; test split is never used for tuning.
- [ ] Live TabPFN-4 run uses `tabpfn-client` `v4_default`, is fail-closed
      without `TABPFN_TOKEN`, and leaves `live_cache.npz` + `timing.json`;
      offline demo cannot overwrite live artifacts and is labelled offline.
- [ ] Every chart is a deterministic 1400×820 PNG + HTML rendered via
      `render_kc_chart`; bottom legend, cyan TabPFN-4, gold threshold, takeaway,
      and provenance are visible; PNGs are embedded in README.
- [ ] Full `pytest` green; `python3 shared/security_scan.py --all` prints
      `OK — 0 findings`; commit and push on `main` are clean.
