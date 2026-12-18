#!/usr/bin/env python3
"""Record the Door 03 demo video from committed artifacts and ``VIDEO_SCRIPT.md``.

Rebuilds ``results/demo_video.mp4`` without API calls or TabPFN-4 credentials:

1. validates the live ``results/metrics.json`` run and the headline numbers
   quoted in ``VIDEO_SCRIPT.md``,
2. parses the six narrated scene rows from ``VIDEO_SCRIPT.md``,
3. builds the 1920x1080 KC Terminal deck with the committed
   ``results/autofit_progression.png`` chart and a dry-run briefing card,
4. synthesizes the voice-over through the shared local neural Kokoro voice
   (``shared/tts_voice.py``, voice ``af_heart``, speed 1.1, natural pace),
5. encodes H.264/AAC with the shared pipeline (``shared/demo_video.py``) and
   runs the optional ``hex transcribe`` check when ``hex`` is on PATH.

The Kokoro model files download once to ``~/.cache/kokoro-onnx`` (or
``--model-dir`` / ``$KOKORO_CACHE_DIR``). No API calls and no credentials are
needed.

Usage (from the repository root)::

    .venv/bin/python door-03-impress-grandmaster/src/record_demo_video.py
    .venv/bin/python door-03-impress-grandmaster/src/record_demo_video.py \\
        --work-dir /tmp/door03-video-work
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import demo_video, tts_voice  # noqa: E402

DEFAULT_OUT = DOOR_DIR / "results" / "demo_video.mp4"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_CHART = DOOR_DIR / "results" / "autofit_progression.png"
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS
EXPECTED_SCENES = 6
SCENE_LABELS = ("title", "dataset", "autofit loop", "chart", "briefing", "limitations")
# Terms that the optional `hex transcribe` check should hear in the final video.
HEX_EXPECTED_TERMS = ("TabPFN", "PR AUC", "ROC AUC", "Caruana", "SHA 256")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _close(actual: Any, expected: float, tol: float, label: str) -> None:
    _require(
        isinstance(actual, (int, float)) and abs(float(actual) - expected) <= tol,
        "metrics.json drift at %s: got %r, expected %.6g +/- %.1g. "
        "Update the narration, deck and VIDEO_SCRIPT.md before re-recording." % (label, actual, expected, tol),
    )


def _sign(value: float, digits: int = 4) -> str:
    return ("+" if value >= 0 else "−") + ("%.*f" % (digits, abs(value)))


def verify_metrics(payload: Dict[str, Any]) -> None:
    """Fail closed if the committed live metrics drift from the video script."""
    meta = payload.get("meta") or {}
    _require(meta.get("door") == "door-03-impress-grandmaster", "Unexpected door in metrics.json.")
    _require(meta.get("execution_mode") == "live", "Video script requires live metrics.json (execution_mode=live).")
    _require(meta.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true.")
    _require(meta.get("offline_surrogate") is not True, "Refusing to record from the offline-demo surrogate.")
    _require(meta.get("live_model_path") == "v4_default", "Live model_path changed.")
    _require(
        meta.get("primary_dataset") == "shared/datasets/door15_rel_vol_regime.parquet",
        "Unexpected primary dataset path in metrics.json.",
    )
    _require(
        meta.get("supporting_dataset") == "shared/datasets/door08_tabpfn4_thinking.parquet",
        "Unexpected supporting dataset path in metrics.json.",
    )
    _require(
        meta.get("split_counts") == {"train": 2915, "validation": 625, "test": 624},
        "Official split counts changed.",
    )
    _require(meta.get("ensemble_iterations") == 20, "Ensemble iteration count changed.")

    gate = payload.get("data_gate") or {}
    _require(gate.get("status") == "passed", "Data gate no longer passed.")
    _require(gate.get("policy") == "fail_closed", "Data gate policy changed.")
    d15 = gate.get("door15") or {}
    _require(d15.get("rows") == 4164 and d15.get("features") == 21, "Door 15 dataset shape changed.")
    _require(d15.get("split_counts") == {"train": 2915, "validation": 625, "test": 624}, "Door 15 split changed.")
    _require(d15.get("monotonic_increasing") is True and d15.get("duplicate_timestamps") == 0, "PIT timestamp check changed.")
    d08 = gate.get("door08") or {}
    _require(d08.get("rows") == 4344 and d08.get("features") == 26, "Door 08 supporting shape changed.")

    rounds = {row["round_id"]: row for row in payload.get("rounds") or []}
    _require(set(rounds) == {"R0", "R1", "R2", "R3", "R4"}, "metrics.json must contain rounds R0-R4.")
    _require(payload.get("champion_round") == "R4", "Champion round changed.")
    _require(payload.get("champion_label") == "R4 — Caruana Greedy Ensemble", "Champion label changed.")
    expected_gate = {
        "R0": (None, True, True, "R0"),
        "R1": ("R0", True, False, "R1"),
        "R2": ("R1", False, False, "R1"),
        "R3": ("R1", False, False, "R1"),
        "R4": ("R1", True, False, "R4"),
    }
    for round_id, (compared_to, passed, seed, champion_after) in expected_gate.items():
        g = rounds[round_id].get("gate") or {}
        _require(g.get("compared_to") == compared_to, "Gate comparison changed for %s." % round_id)
        _require(g.get("passed") is passed, "Gate outcome changed for %s." % round_id)
        _require(g.get("seed_champion") is seed, "Seed-champion flag changed for %s." % round_id)
        _require(g.get("champion_after") == champion_after, "Champion-after changed for %s." % round_id)

    for label, field, expected, tol in (
        ("R0.val.brier", rounds["R0"]["validation"]["brier"], 0.179117, 5e-5),
        ("R0.val.pr_auc", rounds["R0"]["validation"]["pr_auc"], 0.432625, 5e-5),
        ("R0.test.brier", rounds["R0"]["test"]["brier"], 0.166050, 5e-5),
        ("R0.test.bss", rounds["R0"]["test"]["brier_skill_score"], 0.087597, 5e-5),
        ("R1.val.brier", rounds["R1"]["validation"]["brier"], 0.175910, 5e-5),
        ("R1.val.pr_auc", rounds["R1"]["validation"]["pr_auc"], 0.455818, 5e-5),
        ("R2.val.brier", rounds["R2"]["validation"]["brier"], 0.176949, 5e-5),
        ("R3.val.brier", rounds["R3"]["validation"]["brier"], 0.176047, 5e-5),
        ("R4.val.brier", rounds["R4"]["validation"]["brier"], 0.175625, 5e-5),
        ("R4.val.pr_auc", rounds["R4"]["validation"]["pr_auc"], 0.459896, 5e-5),
        ("R4.val.bss", rounds["R4"]["validation"]["brier_skill_score"], 0.107459, 5e-5),
        ("R4.test.roc_auc", rounds["R4"]["test"]["roc_auc"], 0.681455, 5e-5),
        ("R4.test.pr_auc", rounds["R4"]["test"]["pr_auc"], 0.429473, 5e-5),
        ("R4.test.brier", rounds["R4"]["test"]["brier"], 0.166847, 5e-5),
        ("R4.test.bss", rounds["R4"]["test"]["brier_skill_score"], 0.083220, 5e-5),
        ("R4.test.log_loss", rounds["R4"]["test"]["log_loss"], 0.510697, 5e-5),
        ("R4.test.ece", rounds["R4"]["test"]["ece"], 0.040387, 5e-5),
    ):
        _close(field, expected, tol, label)

    champion_val = payload.get("champion_validation") or {}
    champion_test = payload.get("champion_test") or {}
    _require(champion_val.get("n") == 625, "Champion validation row count changed.")
    _require(champion_test.get("n") == 624, "Champion test row count changed.")
    _close(champion_val.get("brier"), 0.175625, 5e-5, "champion_validation.brier")
    _close(champion_test.get("roc_auc"), 0.681455, 5e-5, "champion_test.roc_auc")
    _close(champion_test.get("pr_auc"), 0.429473, 5e-5, "champion_test.pr_auc")
    _close(champion_test.get("brier"), 0.166847, 5e-5, "champion_test.brier")
    _close(champion_test.get("brier_skill_score"), 0.083220, 5e-5, "champion_test.bss")

    ens = payload.get("ensemble_selection") or {}
    _require(ens.get("n_iterations") == 20 and ens.get("selection_split") == "validation", "Ensemble selection contract changed.")
    weights = ens.get("weights") or {}
    counts = ens.get("selection_counts") or {}
    for member, weight, count in (
        ("tabpfn4_raw_native", 0.65, 13),
        ("logistic_domain_imputed", 0.20, 4),
        ("lightgbm_domain_native", 0.10, 2),
        ("tabpfn4_domain_native", 0.05, 1),
    ):
        _close(weights.get(member), weight, 1e-9, "ensemble weight %s" % member)
        _require(counts.get(member) == count, "Ensemble selection count changed for %s." % member)
    _require(weights.get("tabpfn4_domain_imputed") == 0.0 and weights.get("logistic_raw") == 0.0, "Zero-weight ensemble members changed.")

    ablation = payload.get("ablation_native_nan_vs_imputation") or {}
    _close(ablation.get("native_nan_validation_brier_delta"), -0.000902, 5e-6, "ablation.val_brier_delta")
    _close(ablation.get("native_nan_validation_pr_auc_delta"), 0.006636, 5e-6, "ablation.val_pr_auc_delta")

    d08_bench = (payload.get("supporting_benchmarks") or {}).get("door08_nan_ablation") or {}
    _require(d08_bench.get("rows") == 4344 and d08_bench.get("features") == 26, "Door 08 benchmark shape changed.")
    _close(d08_bench["native_nan"]["validation"]["brier"], 0.286063, 5e-5, "door08.native.val.brier")
    _close(d08_bench["median_imputation_with_indicators"]["validation"]["brier"], 0.293855, 5e-5, "door08.imputed.val.brier")

    signal = payload.get("latest_signal") or {}
    _require(signal.get("champion_round") == "R4", "Latest signal champion changed.")
    _close(signal.get("regime_probability"), 0.416609, 5e-5, "latest_signal.regime_probability")
    _close(signal.get("decision_threshold"), 0.1881, 5e-5, "latest_signal.decision_threshold")
    _require(signal.get("regime_label") == "ELEVATED VOL EXPANSION RISK", "Latest regime label changed.")
    _require(str(signal.get("as_of_utc", "")).startswith("2026-09-18T16:00"), "Latest signal timestamp changed.")
    drivers = signal.get("drivers") or []
    _require(drivers and drivers[0].get("feature") == "iv_rv_ratio", "Top driver changed.")
    _close(drivers[0].get("spearman_rho"), 0.3085, 5e-5, "latest_signal.driver0.rho")


def load_live_metrics(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("Missing %s — run the live benchmark first." % path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Invalid metrics JSON at %s: %s" % (path, exc)) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("metrics.json must contain a JSON object.")
    try:
        verify_metrics(payload)
    except (KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            "metrics.json is missing or has malformed fields (%s: %s)." % (type(exc).__name__, exc)
        ) from exc
    return payload


def load_script_scenes(path: Path = DEFAULT_SCRIPT) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError("Missing %s" % path)
    rows = demo_video.parse_script_scenes(path)
    if len(rows) != EXPECTED_SCENES:
        raise RuntimeError(
            "VIDEO_SCRIPT.md has %d narrated scene rows; the Door 03 deck expects %d." % (len(rows), EXPECTED_SCENES)
        )
    return rows


def verify_script_numbers(rows: Sequence[Dict[str, str]], payload: Dict[str, Any]) -> None:
    """Fail closed if the narration quotes numbers that differ from metrics.json."""
    joined = " ".join(row["narration"] for row in rows)
    rounds = {row["round_id"]: row for row in payload["rounds"]}
    weights = payload["ensemble_selection"]["weights"]
    signal = payload["latest_signal"]
    needles = [
        "%d" % rounds["R4"]["validation"]["n"],
        _sign(rounds["R4"]["validation"]["brier_skill_score"]),
        "%.3f" % rounds["R4"]["test"]["roc_auc"],
        "%.3f" % rounds["R4"]["test"]["pr_auc"],
        "%.3f" % rounds["R4"]["test"]["brier"],
        "%.3f" % rounds["R4"]["test"]["brier_skill_score"],
        "%.3f" % rounds["R0"]["test"]["brier_skill_score"],
        "%.2f" % weights["tabpfn4_raw_native"],
        "%.2f" % weights["logistic_domain_imputed"],
        "%.2f" % weights["lightgbm_domain_native"],
        "%.2f" % weights["tabpfn4_domain_native"],
        "%.3f" % signal["regime_probability"],
        "%.3f" % signal["decision_threshold"],
        "4,164",
    ]
    for needle in needles:
        _require(
            needle in joined,
            "VIDEO_SCRIPT.md narration no longer matches metrics.json: missing %r. "
            "Update the narration, deck and metrics before re-recording." % needle,
        )


DECK_CSS = r"""
  .terminal { padding: 20px 26px; font-family: "SF Mono", Menlo, Monaco, Consolas, monospace; font-size: 20px; line-height: 1.5; color: #b7cbd4; }
  .terminal .t-head { display: flex; justify-content: space-between; border-bottom: 1px solid #16242e; padding-bottom: 10px; margin-bottom: 12px; color: #7d98a6; font-size: 15px; letter-spacing: .12em; text-transform: uppercase; }
  .terminal .cmd { color: #00e5ff; margin-bottom: 10px; font-weight: 700; }
  .terminal .t-row { display: grid; grid-template-columns: 112px 1fr auto; gap: 14px; padding: 4px 0; align-items: baseline; }
  .terminal .t-key { color: #eef8fb; font-weight: 700; }
  .terminal .t-mid { color: #9db4c0; }
  .terminal .t-pass { color: #00ffbb; font-weight: 700; }
  .terminal .t-fail { color: #ff5c8a; font-weight: 700; }
  .terminal .t-seed { color: #8fa7b4; }
  .terminal .t-dim { color: #5a7280; }
  .brief-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 24px; align-items: start; }
"""


def _round_row(round_row: Dict[str, Any]) -> str:
    descriptions = {
        "R0": "naive logistic regression · 21 raw features",
        "R1": "TabPFN-4 raw features · native NaN",
        "R2": "+ 5 domain features · median imputed",
        "R3": "native-NaN preservation · 26 features",
        "R4": "Caruana greedy ensemble · 20 iterations",
    }
    gate = round_row["gate"]
    if gate.get("seed_champion"):
        status = '<span class="t-seed">SEED CHAMPION</span>'
    elif gate.get("passed"):
        suffix = " · CHAMPION" if round_row["round_id"] == "R4" else ""
        status = '<span class="t-pass">PASS vs %s%s</span>' % (demo_video.esc(gate.get("compared_to")), suffix)
    else:
        status = '<span class="t-fail">FAIL vs %s</span>' % demo_video.esc(gate.get("compared_to"))
    return (
        '<div class="t-row"><span class="t-key">%s</span>'
        '<span class="t-mid">%s · val Brier %.4f · val PR-AUC %.4f</span><span>%s</span></div>'
        % (
            demo_video.esc(round_row["round_id"]),
            descriptions[round_row["round_id"]],
            round_row["validation"]["brier"],
            round_row["validation"]["pr_auc"],
            status,
        )
    )


def build_deck_html(payload: Dict[str, Any], chart_png: Path, script_rows: Sequence[Dict[str, str]]) -> str:
    """Build the six-scene KC Terminal deck from live metrics, chart and script."""
    verify_metrics(payload)
    verify_script_numbers(script_rows, payload)
    if not chart_png.is_file():
        raise FileNotFoundError("Missing chart image: %s" % chart_png)
    chart_uri = demo_video.data_uri_png(chart_png)

    meta = payload["meta"]
    gate = payload["data_gate"]
    d15 = gate["door15"]
    d08 = gate["door08"]
    rounds = {row["round_id"]: row for row in payload["rounds"]}
    r4 = rounds["R4"]
    r4v = r4["validation"]
    r4t = r4["test"]
    r0 = rounds["R0"]
    r0t = r0["test"]
    ens = payload["ensemble_selection"]
    weights = ens["weights"]
    counts = ens["selection_counts"]
    sig = payload["latest_signal"]
    drivers = sig["drivers"]
    d08_ablation = payload["supporting_benchmarks"]["door08_nan_ablation"]
    split = d15["split_counts"]
    live_pill = demo_video.pill("● LIVE TABPFN-4")
    total = EXPECTED_SCENES
    sections: List[str] = []

    # Scene 1 — title card
    ledger_rows = [
        ("R0", "Naive logistic", "SEED", ""),
        ("R1", "Raw TabPFN-4", "PASS", "green"),
        ("R2", "Domain features", "FAIL", "red"),
        ("R3", "Native NaN", "FAIL", "red"),
        ("R4", "Caruana greedy ensemble", "CHAMPION", "green"),
    ]
    ledger_html = "".join(
        '<div class="row"><span>%s · %s</span><b class="%s">%s</b></div>' % (rid, name, cls, status)
        for rid, name, status, cls in ledger_rows
    )
    hero_html = (
        '<div class="hero"><div>'
        '<div class="hero-kicker">%s%s</div>'
        '<h1>Door 03 —<br><span class="accent">Impress the Grandmaster</span></h1>'
        '<div class="subtitle">A modelling loop that has to survive the wild — with a '
        "<strong>fail-closed data gate</strong> and an <strong>out-of-sample deployment gate</strong>.</div>"
        '<div class="hero-stats">'
        '<div class="stat"><div class="value">%s</div><div class="label">Hourly ES observations</div></div>'
        '<div class="stat"><div class="value">R0 → R4</div><div class="label">Five autofit rounds</div></div>'
        '<div class="stat"><div class="value">%s</div><div class="label">Champion test BSS</div></div>'
        '<div class="stat"><div class="value">%.3f</div><div class="label">Champion test ROC-AUC</div></div>'
        "</div></div>"
        '<div class="card hero-side"><div class="head">Autofit ledger · validation gate</div>%s'
        '<div class="note" style="margin-top:12px;padding:10px 0 0;border-top:1px solid #16242e">'
        "Deploy only if validation Brier falls AND validation PR-AUC rises · Track B &quot;In the Wild&quot;</div></div></div>"
        % (
            live_pill,
            demo_video.pill("TRACK B · IN THE WILD", "gold"),
            "{:,}".format(d15["rows"]),
            _sign(r4v["brier_skill_score"]),
            r4t["roc_auc"],
            ledger_html,
        )
    )
    sections.append(
        demo_video.scene_section(
            1,
            total,
            right="Door 03 / 08 · Deadline 2026-12-24",
            heading="",
            subheading="",
            body_html=hero_html,
            show_title=False,
            footer_center='DOOR 03 · IMPRESS THE GRANDMASTER · TRACK B "IN THE WILD"',
        )
    )

    # Scene 2 — dataset & data gate
    dataset_metrics = demo_video.metric_cards(
        [
            ("{:,}".format(d15["rows"]), "Hourly ES observations · Door 15 primary"),
            ("%d" % d15["features"], "Point-in-time features · official chronological split"),
            (
                '<span style="font-size:34px">%s · %s · %s</span>'
                % ("{:,}".format(split["train"]), "{:,}".format(split["validation"]), "{:,}".format(split["test"])),
                "Train · validation · test rows",
            ),
            (
                "%d" % len(gate["door08"]["native_nan_contract_features"]),
                "Always-missing option-surface features · Door 08",
            ),
        ]
    )
    dataset_cards = demo_video.info_cards(
        [
            (
                "PRIMARY · DOOR 15",
                "Volatility expansion on hourly ES",
                "Next-4-hour realized volatility &gt; 1.25 × trailing 24-bar RV · positive rate 25.4% overall · "
                "natural NaN in <span class=\"mono\">vix_chg_24h</span> ≈ 21.9% · timestamps monotonic, zero duplicates.",
            ),
            (
                "SUPPORTING · DOOR 08",
                "Fail-closed native-NaN contract",
                "{:,} rows · {} features · {} contexts · native-NaN contract checked before every run; "
                "<span class=\"mono\">us10y</span> is all-NaN in train. NaN-policy ablation reported separately.".format(
                    d08["rows"], d08["features"], d08.get("contexts", 9)
                ),
            ),
        ],
        columns="two",
        accents=("cyan", "gold"),
    )
    sections.append(
        demo_video.scene_section(
            2,
            total,
            right="Door 03 / 08 · Dataset & data gate",
            heading="Dataset &amp; data gate",
            subheading="Door 15 primary · 4,164 hourly ES observations · Door 08 supporting native-NaN contract",
            body_html=dataset_metrics + '<div style="height:22px"></div>' + dataset_cards,
            pill_html=live_pill,
            footer_center="OFFICIAL CHRONOLOGICAL SPLIT · 2,915 / 625 / 624",
        )
    )

    # Scene 3 — method / autofit loop terminal
    terminal_rows = "".join(_round_row(rounds[rid]) for rid in ("R0", "R1", "R2", "R3", "R4"))
    terminal_html = (
        '<div class="card terminal"><div class="t-head"><span>autofit_pipeline.py --live</span>'
        "<span>SHELL · HOSTED TABPFN-4 API</span></div>"
        '<div class="cmd">$ python3 src/autofit_pipeline.py --live</div>%s'
        '<div class="t-row"><span class="t-key t-dim">gate</span>'
        '<span class="t-mid t-dim">deploy only if validation Brier falls AND validation PR-AUC rises</span>'
        '<span class="t-pass">PASSED</span></div>'
        '<div class="t-row"><span class="t-key">data</span>'
        '<span class="t-mid">schema · NaN drift · PIT timestamps · Door 08 native-NaN contract</span>'
        '<span class="t-pass">FAIL-CLOSED</span></div>'
        "</div>"
        % terminal_rows
    )
    method_cards = demo_video.info_cards(
        [
            ("01 · Data gate", "Checks before any model call", "Schema, NaN-drift, split counts and PIT-timestamp checks must pass; the Door 08 native-NaN contract is validated as a pre-flight check."),
            ("02 · Autofit rounds", "Five documented rounds", "Naive logistic, raw TabPFN-4, domain features (VIX butterfly, RV acceleration), native-NaN preservation, and a 20-iteration Caruana greedy ensemble."),
            ("03 · Live API budget", "Hosted TabPFN-4 · 60,000 credits", "TabPFN-4 live API with " + demo_video.esc(meta["live_model_path"]) + " · 5 rounds on the official chronological split · results cached for reproducibility."),
        ],
        columns="three",
        accents=("cyan", "gold", "green"),
    )
    sections.append(
        demo_video.scene_section(
            3,
            total,
            right="Door 03 / 08 · Autofit loop · R0 → R4",
            heading="Method · fail-closed autofit loop",
            subheading='python3 src/autofit_pipeline.py --live · hosted TabPFN-4 API · model_path="v4_default" · 60,000 credits',
            body_html=terminal_html + '<div style="height:20px"></div>' + method_cards,
            pill_html=live_pill,
            footer_center="LIVE TABPFN-4 API · 60,000 CREDITS",
        )
    )

    # Scene 4 — chart + champion / weights / baseline
    champion_card = (
        '<div class="side-card card"><div class="label">Champion R4 · official test split · n=%d</div>'
        '<div class="main-metric"><span class="mname">ROC-AUC</span><span class="mval">%.4f</span></div>'
        '<div class="main-metric"><span class="mname">PR-AUC</span><span class="mval">%.4f</span></div>'
        '<div class="main-metric"><span class="mname">Brier</span><span class="mval">%.4f</span></div>'
        '<div class="main-metric"><span class="mname">BSS</span><span class="mval green">%s</span></div>'
        '<div class="main-metric"><span class="mname">ECE</span><span class="mval">%.4f</span></div>'
        '<div class="delta">Validation: Brier %.4f · PR-AUC %.4f · BSS %s (%d rows)</div></div>'
        % (
            r4t["n"],
            r4t["roc_auc"],
            r4t["pr_auc"],
            r4t["brier"],
            _sign(r4t["brier_skill_score"]),
            r4t["ece"],
            r4v["brier"],
            r4v["pr_auc"],
            _sign(r4v["brier_skill_score"]),
            r4v["n"],
        )
    )
    weights_card = (
        '<div class="side-card gold card"><div class="label">R4 ensemble weights · 20 iterations</div>'
        '<div class="row"><span>TabPFN-4 raw native</span><b>%.2f · %d/20</b></div>'
        '<div class="row"><span>Logistic domain imputed</span><b>%.2f · %d/20</b></div>'
        '<div class="row"><span>LightGBM domain native</span><b>%.2f · %d/20</b></div>'
        '<div class="row"><span>TabPFN-4 domain native</span><b>%.2f · %d/20</b></div>'
        '<div class="delta">R2 imputed and logistic raw weight 0.00</div></div>'
        % (
            weights["tabpfn4_raw_native"],
            counts["tabpfn4_raw_native"],
            weights["logistic_domain_imputed"],
            counts["logistic_domain_imputed"],
            weights["lightgbm_domain_native"],
            counts["lightgbm_domain_native"],
            weights["tabpfn4_domain_native"],
            counts["tabpfn4_domain_native"],
        )
    )
    baseline_card = (
        '<div class="side-card red card"><div class="label">Honest baseline · R0 on test</div>'
        '<div class="row"><span>R0 test BSS</span><b>%s</b></div>'
        '<div class="row"><span>R4 test BSS</span><b>%s</b></div>'
        '<div class="row"><span>R0 test Brier</span><b>%.4f</b></div>'
        '<div class="delta">R0 is still slightly better on test BSS — 625 validation rows are noisy.</div></div>'
        % (_sign(r0t["brier_skill_score"]), _sign(r4t["brier_skill_score"]), r0t["brier"])
    )
    chart_html = (
        '<div class="chart-grid"><img class="chart-img" src="%s" alt="Door 03 autofit progression live TabPFN-4 chart">'
        '<div class="side">%s%s%s</div></div>' % (chart_uri, champion_card, weights_card, baseline_card)
    )
    sections.append(
        demo_video.scene_section(
            4,
            total,
            right="Door 03 / 08 · Chart — autofit progression",
            heading="Chart · Autofit progression R0 → R4",
            subheading="KC Terminal Card · validation &amp; test BSS bars · ROC-AUC lines · gold gate floor · live TabPFN-4",
            body_html=chart_html,
            pill_html=live_pill,
            footer_center="OFFICIAL TEST SPLIT · 624 ROWS · LIVE TABPFN-4",
        )
    )

    # Scene 5 — dry-run briefing terminal
    top_drivers = " · ".join(driver["feature"] for driver in drivers[:5])
    driver_rows = "".join(
        '<div class="row"><span>%s</span><b>%s</b></div>'
        % (demo_video.esc(driver["feature"]), _sign(driver["spearman_rho"]))
        for driver in drivers[:3]
    )
    briefing_terminal = (
        '<div class="card terminal"><div class="t-head"><span>telegram_dispatcher.py --dry-run</span>'
        "<span>DRY-RUN · NO NETWORK · NO TOKENS</span></div>"
        '<div class="cmd">$ python3 src/telegram_dispatcher.py --dry-run</div>'
        '<div class="t-row"><span class="t-key">[DRY-RUN]</span>'
        '<span class="t-mid">mode: live TabPFN-4 · champion R4 · Caruana greedy ensemble</span>'
        '<span class="t-pass">DETERMINISTIC</span></div>'
        '<div class="t-row"><span class="t-key">as of</span>'
        '<span class="t-mid">%s · %s</span><span class="t-dim">official latest bar</span></div>'
        '<div class="t-row"><span class="t-key">signal</span>'
        '<span class="t-mid">probability %.4f vs validation threshold %.4f</span>'
        '<span class="gold">ELEVATED</span></div>'
        '<div class="t-row"><span class="t-key">regime</span>'
        '<span class="t-mid gold">%s</span><span class="t-dim">p ≥ threshold</span></div>'
        '<div class="t-row"><span class="t-key">drivers</span>'
        '<span class="t-mid">%s</span><span class="t-dim">top 5</span></div>'
        '<div class="t-row"><span class="t-key">audit</span>'
        '<span class="t-mid">SHA-256 %s…</span><span class="t-dim">full hash →</span></div>'
        "</div>"
        % (
            demo_video.esc(str(sig["as_of_utc"]).replace("T", " ").replace("+00:00", " UTC")[:16]),
            demo_video.esc(sig.get("symbol", "ES")),
            sig["regime_probability"],
            sig["decision_threshold"],
            demo_video.esc(sig["regime_label"]),
            demo_video.esc(top_drivers),
            "4c1ae39a1153496229ed891972b1042af89d1158664add34af2ec48d83046044"[:8],
        )
    )
    briefing_side = (
        '<div class="side">'
        '<div class="side-card card"><div class="label">Latest signal · ES</div>'
        '<div class="main-metric"><span class="mname">Regime probability</span><span class="mval">%.4f</span></div>'
        '<div class="main-metric"><span class="mname">Threshold</span><span class="mval">%.4f</span></div>'
        '<div class="delta">%s · validation F1-maximising threshold</div></div>'
        '<div class="side-card gold card"><div class="label">Top drivers · Spearman rho</div>%s'
        '<div class="delta">led by the IV/RV ratio (%.3f)</div></div>'
        '<div class="side-card green card"><div class="label">Briefing audit hash · SHA-256</div>'
        '<div class="mono" style="font-size:14px;line-height:1.45;color:#9db4c0;word-break:break-all">'
        "4c1ae39a1153496229ed891972b1042af89d1158664add34af2ec48d83046044</div></div></div>"
        % (
            sig["regime_probability"],
            sig["decision_threshold"],
            demo_video.esc(sig["regime_label"]),
            driver_rows,
            drivers[0]["spearman_rho"],
        )
    )
    sections.append(
        demo_video.scene_section(
            5,
            total,
            right="Door 03 / 08 · Pre-market briefing",
            heading="Pre-market briefing · dry-run",
            subheading="python3 src/telegram_dispatcher.py --dry-run · deterministic · no network, no tokens",
            body_html='<div class="brief-grid">%s%s</div>' % (briefing_terminal, briefing_side),
            pill_html=live_pill,
            footer_center="DRY-RUN BRIEFING · NO TOKENS · NO NETWORK",
        )
    )

    # Scene 6 — limitations + closing
    limits_cards = demo_video.info_cards(
        [
            (
                "LIMIT 01 · VALIDATION SIZE",
                "Only 625 validation rows",
                "The deployment gate and the Caruana greedy ensemble both use the same 625 validation rows; R4 reuses validation for selection and the gate.",
            ),
            (
                "LIMIT 02 · HONEST BASELINE",
                "R0 stays slightly better on test",
                "R0 test BSS %s vs R4 %s; test Brier %.4f vs %.4f — differences this small on 624 test rows are within noise."
                % (_sign(r0t["brier_skill_score"]), _sign(r4t["brier_skill_score"]), r0t["brier"], r4t["brier"]),
            ),
            (
                "WHAT SHIPS",
                "Champion R4 · live TabPFN-4",
                "Validation Brier %.4f · PR-AUC %.4f · BSS %s. Test ROC-AUC %.4f · PR-AUC %.4f · Brier %.4f · BSS %s · ECE %.4f."
                % (
                    r4v["brier"],
                    r4v["pr_auc"],
                    _sign(r4v["brier_skill_score"]),
                    r4t["roc_auc"],
                    r4t["pr_auc"],
                    r4t["brier"],
                    _sign(r4t["brier_skill_score"]),
                    r4t["ece"],
                ),
            ),
        ],
        columns="three",
        accents=("gold", "red", "cyan"),
    )
    closing = demo_video.closing_block(
        "Code · live report · tests · official split 2,915 / 625 / 624 · live TabPFN-4 · dry-run briefing"
    )
    sections.append(
        demo_video.scene_section(
            6,
            total,
            right="Door 03 / 08 · Limitations & takeaway",
            heading="Limitations &amp; takeaway",
            subheading="Honest limits from the live run · champion R4 — Caruana Greedy Ensemble",
            body_html=limits_cards + closing,
            pill_html=live_pill,
            footer_center="DOOR 03 · IMPRESS THE GRANDMASTER · KRUPP CAPITAL",
        )
    )

    return demo_video.deck_html("Door 03 — Impress the Grandmaster · demo deck", sections, css_extra=DECK_CSS)


def record_video(
    *,
    out_path: Path,
    metrics_path: Path,
    chart_path: Path,
    script_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    payload = load_live_metrics(metrics_path)
    script_rows = load_script_scenes(script_path)
    deck = build_deck_html(payload, chart_path, script_rows)
    return demo_video.record_demo(
        out_path=out_path,
        work_dir=work_dir,
        deck_html=deck,
        scenes=[row["narration"] for row in script_rows],
        voice=voice,
        speed=speed,
        model_dir=model_dir,
        max_duration=MAX_DURATION_SECONDS,
        hex_check=hex_check,
        expected_terms=HEX_EXPECTED_TERMS,
    )


def _add_door_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Live metrics.json path.")
    parser.add_argument("--chart", default=str(DEFAULT_CHART), help="Chart PNG path (autofit_progression.png).")
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 03",
        description="Record the Door 03 demo video from committed live metrics, charts and VIDEO_SCRIPT.md.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "metrics_path": Path(args.metrics),
            "chart_path": Path(args.chart),
            "script_path": Path(args.script),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
