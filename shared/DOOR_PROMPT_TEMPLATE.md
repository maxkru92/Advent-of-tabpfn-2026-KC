# Door Prompt Template — Advent of TabPFN-4 2026

**Krupp Capital · Advent of TabPFN-4 2026**

Copy this template into a new agent session when a door opens (17, 22 or 24
December 2026). Replace every `{{PLACEHOLDER}}` and keep all binding paths
and rules. The door folder is already scaffolded — only the task brief and
the submission are missing.

Binding shared files (relative to the door folder):

- Renderer: [`../shared/kc_echarts_renderer.py`](../shared/kc_echarts_renderer.py)
- Chart spec: [`../shared/CHART_GUIDELINES.md`](../shared/CHART_GUIDELINES.md)
- Security gate: [`../shared/security_scan.py`](../shared/security_scan.py)
- Dataset manifest: [`../shared/datasets/MANIFEST.json`](../shared/datasets/MANIFEST.json)

---

## Copy-paste prompt

```text
AUFGABE: Door {{DOOR_NUMBER}} — {{TRACK_NAME}} (Advent of TabPFN-4 2026, Krupp Capital)

Kontext
- Monorepo: Advent-of-tabpfn-2026-KC (public, reproducible TabPFN-4 benchmarks).
- Door {{DOOR_NUMBER}} opens on {{OPEN_DATE}} ({{OPEN_DATE_LONG}}); deadline {{DEADLINE}}
  ({{DEADLINE_LONG}}).
- Folder: door-{{DOOR_NUMBER}}-{{SLUG}}/ (rename door-{{DOOR_NUMBER}}-upcoming/
  if it is still the placeholder folder, and update the root README.md table,
  shared/datasets links and pyproject.toml name accordingly).
- The folder already has the uniform scaffold: README.md, pyproject.toml,
  src/__init__.py, data/.gitkeep, results/.gitkeep, VIDEO_SCRIPT.md.
- Verbindliche Shared-Dateien (relativ zum Door-Ordner):
  ../shared/kc_echarts_renderer.py, ../shared/CHART_GUIDELINES.md,
  ../shared/security_scan.py (vom Repo-Root: python3 shared/security_scan.py).

Fachliche Aufgabe
{{TASK_BRIEF}}

- Dataset: {{DATASET}} (source, rows, features, target, splits, positive rate,
  missingness policy, provenance from shared/datasets/MANIFEST.json).
- Primary metrics: {{PRIMARY_METRICS}}.
- Baselines: {{BASELINES}}.
- Evaluation protocol: official split only (train / validation / test); no
  look-ahead, no test-set tuning, fixed seeds, report calibration.

Verbindliche Regeln
1. Ersetze im Door-README alle Platzhalter (Status "Upcoming" -> "Open",
   Opens/Dataset/Task/Primary metrics, Objective, Results placeholder) durch
   den finalen Brief. Behalte das einheitliche Krupp-Capital-Header-Format,
   die Setup-Sektion, die Chart-Sektion und den results/*.png-Platzhalter bei.
2. Alle Charts werden ausschliesslich mit Apache ECharts 5.6+ ueber
   ../shared/kc_echarts_renderer.py (render_kc_chart(...)) im KC Orderflow
   Terminal Design erstellt. Verbindliche Spezifikation:
   ../shared/CHART_GUIDELINES.md (Tokens, Farbsemantik: #00e5ff TabPFN-4,
   #00ffbb Gains/Best, #ff0055 Baseline-Loss/Tail-Risk, #d4af37
   Schwellen/Kumulativ, Bottom-Legende, Takeaway, Provenance).
   Kein Matplotlib, kein Seaborn, keine nackten ECharts-Canvas.
3. Jedes Chart wird deterministisch als 2x-Retina-PNG (z. B. 1400x820 px) und
   als interaktive HTML-Datei (Tooltip rgba(6,12,17,0.95)) in results/
   abgelegt und im Door-README per relativem Pfad (results/...png) eingebettet.
4. Schreibe den reproduzierbaren Code nach src/ (feste Seeds, keine Secrets,
   keine absoluten Pfade, keine Rohdaten in data/ committen); Ergebnisse
   (metrics.json, results/*.png, results/*.html) nach results/.
5. Aktualisiere VIDEO_SCRIPT.md mit dem finalen 60-Sekunden-Skript (Hook,
   Dataset, Methode, Ergebnis, Takeaway) und der Nennung von Baseline und
   Kalibrierungsmetrik.
6. Sicherheitsgate vor jedem Commit:
   python3 shared/security_scan.py  ->  "OK — 0 findings"
   Keine .env-Dateien, Tokens, Schluessel, internen IPs oder Rohdaten.

Verifikation
- python3 shared/kc_echarts_renderer.py                 # shared sample chart
- python3 shared/security_scan.py                       # 0 findings
- Chart-Ausgaben in results/ pruefen: 2x-PNG-Groesse, HTML-Tooltip,
  Bottom-Legende mit allen Serien, Ein-Satz-Takeaway, source · rows · metric.
- README, pyproject.toml, src/__init__.py, data/.gitkeep, results/.gitkeep
  und VIDEO_SCRIPT.md vorhanden; Struktur identisch zu den anderen 7 Doors.

Git
- Sauber auf main committen (nur Dateien dieses Doors + ggf. Root-README,
  shared/datasets/MANIFEST.json) und auf origin main pushen.
```

---

## Placeholder reference

| Placeholder | Example (Door 17) |
| --- | --- |
| `{{DOOR_NUMBER}}` | `17` |
| `{{SLUG}}` | lowercase track slug for the folder, e.g. `regime-map` |
| `{{TRACK_NAME}}` | short track title shown in README + banner |
| `{{OPEN_DATE}}` / `{{OPEN_DATE_LONG}}` | `2026-12-17` / `17 December 2026` |
| `{{DEADLINE}}` / `{{DEADLINE_LONG}}` | door deadline, e.g. `2026-12-29` / `29 December 2026` |
| `{{TASK_BRIEF}}` | 1–3 paragraphs: problem, why TabPFN-4, what to build |
| `{{DATASET}}` | path + description, or "derived from shared/datasets/…" |
| `{{PRIMARY_METRICS}}` | e.g. ROC-AUC, Brier, log loss, ECE + reliability |
| `{{BASELINES}}` | at least one naive baseline on the same split |

## Opening-day file checklist

Run from the door folder (paths are relative to it):

- [ ] `README.md` — Upcoming placeholders replaced; status **Open**, opens and
      deadline dates, dataset/task/metrics filled in; header, Setup, Charts
      (links to `../shared/kc_echarts_renderer.py` and
      `../shared/CHART_GUIDELINES.md`) and the `results/*.png` placeholder kept.
- [ ] `pyproject.toml` — package name/description updated for the final folder
      name; dependencies stay free of Matplotlib/Seaborn.
- [ ] `src/__init__.py` — docstring updated; submission code in `src/`.
- [ ] `data/.gitkeep` and `results/.gitkeep` — still present; raw data stays local.
- [ ] `VIDEO_SCRIPT.md` — final scene plan for the opened door.
- [ ] `results/*.png` + `results/*.html` — once results exist, rendered via
      `render_kc_chart(...)` (default 700×410 CSS → 1400×820 px PNG).
- [ ] Root `README.md` — door row updated (Status Open, deadline, link, dataset).
- [ ] `python3 shared/security_scan.py` → `OK — 0 findings`.

## Non-negotiable quality bar

1. **Official split only.** Train on `train`, tune on `validation`, report on
   `test`; no test leakage, no future bars, no target-derived features.
2. **Baseline + calibration.** Every benchmark number is paired with a naive
   baseline and a proper scoring rule (Brier or log loss).
3. **KC Terminal design.** Every chart is a KC Terminal Card with the bottom
   legend, one-sentence takeaway and `source · rows · metric` provenance.
4. **Deterministic outputs.** Same code and inputs → byte-identical PNG/HTML
   and `metrics.json`.
5. **Zero secrets.** No credentials, tokens, private IPs, raw caches or local
   absolute paths in code, docs, logs or `results/`.
