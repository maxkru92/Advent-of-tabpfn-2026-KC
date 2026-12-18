#!/usr/bin/env python3
"""Record the Door 15 demo video from committed artifacts and VIDEO_SCRIPT.md.

The narration is parsed from the quoted scene-plan rows of ``VIDEO_SCRIPT.md``
so it stays in sync with the written script. The seven-scene 1920x1080 deck
uses the shared KC Terminal scene kit, embeds the committed
``results/rel_vs_flattened_gbdt.png`` chart, and is narrated through the shared
local neural Kokoro voice (``shared/tts_voice.py``, voice ``af_heart``,
speed 1.1). The shared pipeline (``shared/demo_video.py``) renders Playwright
screenshots, encodes H.264/AAC with ffmpeg and runs an optional
``hex transcribe`` transcript check when ``hex`` is on PATH.

The generator fails closed if ``results/metrics.json`` is not the committed
live run, if headline numbers drift from the narration, if the chart is
missing, or if narration would exceed the 240-second hard cap.

Usage (from the repository root)::

    .venv/bin/python door-15-tabpfn-rel/src/record_demo_video.py
    .venv/bin/python door-15-tabpfn-rel/src/record_demo_video.py \
        --work-dir /tmp/door15-video-work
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
DEFAULT_SCRIPT = DOOR_DIR / "VIDEO_SCRIPT.md"
DEFAULT_METRICS = DOOR_DIR / "results" / "metrics.json"
DEFAULT_CHART = DOOR_DIR / "results" / "rel_vs_flattened_gbdt.png"

DEFAULT_VOICE = tts_voice.DEFAULT_VOICE
DEFAULT_SPEED = tts_voice.DEFAULT_SPEED
MAX_DURATION_SECONDS = demo_video.MAX_DURATION_SECONDS

EXPECTED_SCENES = 7
SCENE_LABELS = (
    "title",
    "dataset",
    "relational schema",
    "pipeline & arms",
    "result chart",
    "leaky trap & calibration",
    "takeaway",
)
HEX_EXPECTED_TERMS = ("TabPFN", "PR AUC", "ROC AUC", "RPI", "GEX")
LIVE_TEXT = "● LIVE HOSTED TABPFN-4 · TABPFN-REL LIVE RPI"


# ---------------------------------------------------------------------------
# Fail-closed live metrics validation
# ---------------------------------------------------------------------------


def _close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(float(actual) - expected) > tol:
        raise RuntimeError(
            "metrics.json no longer matches the recorded video script at %s: got %r, expected %.6g +/- %.1g. "
            "Update the narration, deck and VIDEO_SCRIPT.md before re-recording."
            % (label, actual, expected, tol)
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_metrics(payload: Dict[str, Any]) -> None:
    """Fail closed if the committed live metrics drift from the video script."""
    meta = payload.get("meta") or {}
    _require(meta.get("execution_mode") == "live", "Video script requires live metrics.json (execution_mode=live).")
    _require(meta.get("live_tabpfn_used") is True, "Video script requires live_tabpfn_used=true.")
    _require(meta.get("surrogate_engine") is None, "Refusing to record from the offline-demo surrogate.")
    _require(
        {"manual_flattening_tabpfn4", "tabpfn_rel"} <= set(meta.get("live_arms") or []),
        "Expected live arms manual_flattening_tabpfn4 and tabpfn_rel in metrics.json.",
    )

    dataset = payload.get("dataset") or {}
    _require(dataset.get("rows") == 4164, "Dataset row count changed.")
    _require(dataset.get("features") == 21, "Feature count changed.")
    _require(dataset.get("splits") == {"train": 2915, "validation": 625, "test": 624}, "Split counts changed.")
    _require(dataset.get("path") == "shared/datasets/door15_rel_vol_regime.parquet", "Unexpected dataset path.")

    schema = payload.get("relational_schema") or {}
    _require(
        schema.get("row_counts")
        == {"market_sessions": 601, "es_hourly_bars": 4164, "vix_term_structure": 4164, "gex_microstructure": 4164},
        "Relational table row counts changed.",
    )
    _require(len(schema.get("gex_proxy_columns") or []) == 3, "GEX proxy column disclosure changed.")
    _require(
        "no raw dealer-gamma" in str(schema.get("gex_proxy_disclosure", "")).lower(),
        "GEX proxy disclosure text changed.",
    )

    arms = payload.get("arms") or {}
    _require(set(arms) >= {"manual_flattening_tabpfn4", "manual_flattening_gbdt", "tabpfn_rel", "single_table", "leaky_naive_join"}, "Missing benchmark arms.")
    for arm in ("manual_flattening_tabpfn4", "manual_flattening_gbdt", "tabpfn_rel"):
        _require(arms[arm].get("is_leaky_control") is False, "Unexpected leaky flag on clean arm %s." % arm)
        _require(arms[arm].get("eligible_for_decision") is True, "Clean arm %s is not eligible for decision." % arm)
    leaky = arms["leaky_naive_join"]
    _require(leaky.get("is_leaky_control") is True, "leaky_naive_join must stay marked as leaky control.")
    _require(leaky.get("eligible_for_decision") is False, "Leaky control must stay excluded from the decision rule.")

    for label, arm, metric, expected, tol in (
        ("tabpfn4.pr_auc", "manual_flattening_tabpfn4", "pr_auc", 0.422279, 5e-5),
        ("tabpfn4.brier_skill_score", "manual_flattening_tabpfn4", "brier_skill_score", 0.081505, 5e-5),
        ("tabpfn4.ece", "manual_flattening_tabpfn4", "ece", 0.036315, 5e-5),
        ("tabpfn4.brier", "manual_flattening_tabpfn4", "brier", 0.167159, 5e-5),
        ("gbdt.pr_auc", "manual_flattening_gbdt", "pr_auc", 0.417389, 5e-5),
        ("gbdt.brier_skill_score", "manual_flattening_gbdt", "brier_skill_score", 0.087032, 5e-5),
        ("gbdt.ece", "manual_flattening_gbdt", "ece", 0.045551, 5e-5),
        ("gbdt.roc_auc", "manual_flattening_gbdt", "roc_auc", 0.695302, 5e-5),
        ("rel.pr_auc", "tabpfn_rel", "pr_auc", 0.354528, 5e-5),
        ("rel.brier_skill_score", "tabpfn_rel", "brier_skill_score", 0.013289, 5e-5),
        ("rel.ece", "tabpfn_rel", "ece", 0.087055, 5e-5),
        ("rel.brier", "tabpfn_rel", "brier", 0.179574, 5e-5),
        ("single_table.ece", "single_table", "ece", 0.018976, 5e-5),
        ("leaky.roc_auc", "leaky_naive_join", "roc_auc", 0.82344, 5e-5),
        ("leaky.pr_auc", "leaky_naive_join", "pr_auc", 0.704321, 5e-5),
    ):
        _close(arms[arm]["metrics"][metric], expected, tol, label)

    inflation = payload.get("leakage_inflation") or {}
    _close(inflation.get("roc_auc_delta"), 0.128138, 5e-5, "leakage_inflation.roc_auc_delta")
    _close(inflation.get("pr_auc_delta"), 0.286932, 5e-5, "leakage_inflation.pr_auc_delta")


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


def load_script_scenes(script_path: Path) -> List[str]:
    rows = demo_video.parse_script_scenes(script_path)
    if len(rows) != EXPECTED_SCENES:
        raise RuntimeError(
            "VIDEO_SCRIPT.md has %d narrated scene rows; the Door 15 deck has %d scenes."
            % (len(rows), EXPECTED_SCENES)
        )
    return [row["narration"] for row in rows]


# ---------------------------------------------------------------------------
# Deck HTML (KC Terminal scene kit)
# ---------------------------------------------------------------------------

CUSTOM_CSS = r"""
  .cards-grid.four { grid-template-columns: repeat(4, 1fr); gap: 16px; }
  .cards-grid.four .info-card { padding: 18px 20px; min-height: 150px; }
  .cards-grid.four .info-card h3 { font-size: 23px; margin: 10px 0 6px; }
  .cards-grid.four .info-card p { font-size: 16px; line-height: 1.38; }
  .schema-key { margin-top: 8px; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 13px; color: #7d98a6; line-height: 1.4; }
  .calib-grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 22px; align-items: start; }
  .callout-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 18px; }
"""


def build_deck_html(chart_png: Path) -> str:
    chart_uri = demo_video.data_uri_png(chart_png)
    total = EXPECTED_SCENES

    # Scene 1 — title
    title_body = (
        '<div class="hero">'
        "<div>"
        '<div class="hero-kicker">'
        + demo_video.pill("● LIVE TABPFN-4")
        + demo_video.pill("TABPFN-REL LIVE RPI", "gold")
        + demo_video.pill("4-TABLE PIT STAR SCHEMA")
        + "</div>"
        "<h1>Door 15 —<br><span class=\"accent\">TabPFN REL</span></h1>"
        '<div class="subtitle">A forecast is only as good as its <strong>confidence</strong> — and a relational '
        "pipeline is only as good as its <strong>leakage discipline</strong>.</div>"
        '<div class="hero-stats">'
        '<div class="stat"><div class="value">4,164</div><div class="label">Hourly ES rows</div></div>'
        '<div class="stat"><div class="value">21</div><div class="label">Point-in-time features</div></div>'
        '<div class="stat"><div class="value">601</div><div class="label">Market sessions</div></div>'
        '<div class="stat"><div class="value">4</div><div class="label">Linked schema tables</div></div>'
        "</div></div>"
        '<div class="card hero-side"><div class="head">Benchmark at a glance · official test split</div>'
        '<div class="row"><span>Official test rows</span><b>624 · 23.9% positive</b></div>'
        '<div class="row"><span>Live hosted arms</span><b>TabPFN-4 · TabPFN-Rel</b></div>'
        '<div class="row"><span>Clean arms</span><b>5 models, 1 leaky control</b></div>'
        '<div class="row"><span>Decision metric</span><b>PR-AUC · BSS · ECE</b></div>'
        '<div class="note" style="margin-top:12px;padding:12px 14px">'
        "Live hosted TabPFN-4 via <b>tabpfn-client</b> and TabPFN-Rel via "
        "<b>TabPFNRel(model=\"client\")</b> on a point-in-time RPI star schema.</div>"
        "</div></div>"
    )
    s1 = demo_video.scene_section(
        1,
        total,
        right="Door 15 / 08 · Deadline 2027-01-05",
        heading="Door 15 — TabPFN REL",
        subheading="",
        body_html=title_body,
        pill_html="",
        footer_center="LIVE TABPFN-4 + TABPFN-REL · 624 TEST ROWS",
        live_text=LIVE_TEXT,
        show_title=False,
    )

    # Scene 2 — dataset
    s2_body = (
        demo_video.metric_cards(
            [
                ("4,164", "Hourly volatility-regime observations"),
                ("21", "Point-in-time features · ES OHLCV + VIX term structure"),
                ("601", "Session dates · session_id = SYYYY-MM-DD"),
                ("624", "Official test rows · 149 positives (23.9%)"),
            ]
        )
        + "<div style=\"height:18px\"></div>"
        + demo_video.info_cards(
            [
                ("Train · chronological", "2,915 rows", "Official 70/15/15 timestamp split. Target: next-4-hour realized vol exceeds 1.25× trailing 24-bar RV."),
                ("Validation", "625 rows", "Untouched by model fitting; live arms predict it in the same hosted run."),
                ("Test · evaluated once", "624 rows", "Official test split · 23.9% positive. NaN preserved, no imputation or zero-filling."),
            ],
            accents=("cyan", "gold", "green"),
        )
        + '<div class="note card"><strong>Asset:</strong> '
        "<span class=\"mono\">door15_rel_vol_regime.parquet</span> · 4,164 rows · 21 features · "
        "positive rate 0.254 · 2024-04-26 → 2026-09-18 UTC · shared dataset, no duplication.</div>"
    )
    s2 = demo_video.scene_section(
        2,
        total,
        right="Door 15 / 08 · Dataset",
        heading="Dataset · hourly volatility regime",
        subheading="door15_rel_vol_regime.parquet · 4,164 hourly rows · official chronological 70/15/15 split",
        body_html=s2_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="OFFICIAL CHRONOLOGICAL SPLIT · 2,915 / 625 / 624",
        live_text=LIVE_TEXT,
    )

    # Scene 3 — relational schema
    s3_body = (
        '<div class="cards-grid four">'
        '<div class="info-card card cyan"><div class="idx">Dimension</div><h3>market_sessions</h3>'
        '<p><b>601 rows</b> · PK <span class="mono">session_id</span></p>'
        '<div class="schema-key">weekday · n_hours · vix_open · vix_regime_code</div></div>'
        '<div class="info-card card"><div class="idx">Fact table</div><h3>es_hourly_bars</h3>'
        '<p><b>4,164 rows</b> · PK <span class="mono">session_id, ts_utc</span></p>'
        '<div class="schema-key">returns · RV · range · volume_z · target · split</div></div>'
        '<div class="info-card card green"><div class="idx">1:1 on bar key</div><h3>vix_term_structure</h3>'
        '<p><b>4,164 rows</b> · PK <span class="mono">session_id, ts_utc</span></p>'
        '<div class="schema-key">vix · vix9d · vix3m · contango · z-120 · iv_rv_ratio</div></div>'
        '<div class="info-card card gold"><div class="idx">1:1 · PIT proxies</div><h3>gex_microstructure</h3>'
        '<p><b>4,164 rows</b> · PK <span class="mono">session_id, ts_utc</span></p>'
        '<div class="schema-key">gamma_exposure_proxy · flip_distance_proxy · flow_imbalance_proxy</div></div>'
        "</div>"
        '<div class="note card" style="margin-top:20px">'
        "<strong>Live RPI star schema:</strong> hosted TabPFN-Rel receives the four-table point-in-time schema "
        "with a <strong>one-second post-close anchor</strong> (<span class=\"mono\">at_timestamp</span> cutoff: "
        "2026-09-18 16:00:01 UTC); RelBench DFS aggregates rows strictly before the anchor.</div>"
        '<div class="note card"><strong>GEX proxy disclosure:</strong> the shared dataset has <strong>no raw '
        "dealer-gamma or options-flow fields</strong>. <span class=\"mono\">gex_microstructure</span> holds three "
        "documented PIT proxy columns derived only from current-row features — descriptive proxies, not "
        "exchange-grade GEX.</div>"
    )
    s3 = demo_video.scene_section(
        3,
        total,
        right="Door 15 / 08 · Relational schema",
        heading="Relational schema · 4 linked tables",
        subheading="Sessions 1 → N bars · VIX and GEX proxy tables 1:1 on bar key · RPI view for the live run",
        body_html=s3_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="4-TABLE PIT STAR SCHEMA · 601 SESSIONS · 4,164 BARS",
        live_text=LIVE_TEXT,
    )

    # Scene 4 — pipeline & arms
    s4_body = (
        demo_video.info_cards(
            [
                (
                    "Live arm 1 · hosted",
                    "Manual PIT + TabPFN-4",
                    "Manual PK/FK merges plus 18 handcrafted point-in-time features; hosted "
                    "<span class=\"mono\">tabpfn-client</span> on <span class=\"mono\">model_path=\"v4_default\"</span>.",
                ),
                (
                    "Live arm 2 · hosted RPI",
                    "TabPFN-Rel live RPI",
                    "Hosted <span class=\"mono\">TabPFNRel(model=\"client\")</span> auto-joins the four-table schema "
                    "with an <span class=\"mono\">at_timestamp</span> cutoff; zero handcrafted features.",
                ),
                (
                    "Red-team control · excluded",
                    "Leaky-Naive-SQL-Join",
                    "Same tables, grouped by session <b>without</b> a temporal cutoff; deliberately leaks future "
                    "within-session aggregates and next-bar values. Excluded from the decision rule.",
                ),
            ],
            accents=("cyan", "green", "red"),
        )
        + '<div class="note card" style="margin-top:22px">'
        "<strong>Walkthrough:</strong> <span class=\"mono\">run_relational_benchmark.py --live</span> · "
        "<span class=\"mono\">manual_flattening.py</span> (manual merges + 18 features) · "
        "<span class=\"mono\">live_backends.py</span> (hosted TabPFN-4 + TabPFN-Rel RPI context) · "
        "<span class=\"mono\">leaky_join.py</span> (future-leakage trap).</div>"
        '<div class="note card"><strong>No test tuning:</strong> all arms fit on train (2,915 rows) and are '
        "evaluated once on the official test split (624 rows).</div>"
    )
    s4 = demo_video.scene_section(
        4,
        total,
        right="Door 15 / 08 · Pipeline & arms",
        heading="Pipeline · two live arms + leaky trap",
        subheading="Manual flattened TabPFN-4 vs relational TabPFN-Rel vs red-team leaky join",
        body_html=s4_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="LIVE HOSTED ARMS · OFFICIAL TEST SPLIT · 624 ROWS",
        live_text=LIVE_TEXT,
    )

    # Scene 5 — result chart
    s5_body = (
        '<div class="chart-grid">'
        '<img class="chart-img" src="%s" alt="Door 15 five-arm relational comparison chart, live hosted TabPFN-4 and TabPFN-Rel">'
        '<div class="side">'
        '<div class="side-card card"><div class="label">Live Manual PIT + TabPFN-4 · test</div>'
        '<div class="main-metric"><span class="mname">PR-AUC</span><span class="mval cyan">0.4223</span></div>'
        '<div class="main-metric"><span class="mname">BSS</span><span class="mval green">+0.0815</span></div>'
        '<div class="delta">Brier 0.1672 · ECE 0.0363 · wins clean PR-AUC</div></div>'
        '<div class="side-card gold card"><div class="label">Manual Flattening + GBDT · test</div>'
        '<div class="row"><span>PR-AUC</span><b>0.4174</b></div>'
        '<div class="row"><span>BSS</span><b>+0.0870</b></div>'
        '<div class="delta">just behind on PR-AUC; slightly higher BSS · ECE 0.0456</div></div>'
        '<div class="side-card violet card"><div class="label">Live TabPFN-Rel · 4-table RPI · test</div>'
        '<div class="row"><span>PR-AUC</span><b>0.3545</b></div>'
        '<div class="row"><span>BSS</span><b>+0.0133</b></div>'
        '<div class="delta">honest negative result on this bar-keyed schema · ECE 0.0871</div></div>'
        "</div></div>" % chart_uri
    )
    s5 = demo_video.scene_section(
        5,
        total,
        right="Door 15 / 08 · Chart — five arms",
        heading="Result chart · clean arms vs leaky trap",
        subheading="Official test split · 624 rows · live hosted TabPFN-4 + TabPFN-Rel live RPI",
        body_html=s5_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="OFFICIAL TEST SPLIT · 624 ROWS · live_tabpfn_used: true",
        live_text=LIVE_TEXT,
    )

    # Scene 6 — leaky trap + calibration
    s6_body = (
        '<div class="calib-grid">'
        '<div class="side-card red card">'
        '<div class="label">Red-team trap · Leaky-Naive-SQL-Join</div>'
        '<div class="row"><span>ROC-AUC</span><b>0.8234 <span class="muted">vs 0.6953 clean</span></b></div>'
        '<div class="row"><span>Δ ROC-AUC</span><b class="red">+0.1281</b></div>'
        '<div class="row"><span>PR-AUC</span><b>0.7043 <span class="muted">vs 0.4174 clean</span></b></div>'
        '<div class="row"><span>Δ PR-AUC</span><b class="red">+0.2869</b></div>'
        '<div class="row"><span>Brier / BSS</span><b>0.1229 / +0.3246</b></div>'
        '<div class="delta">62 leakage features · no ts_utc cutoff · excluded from the decision rule</div>'
        '<div class="delta" style="color:#ff5c8a"><b>TRAP: future leakage, not skill.</b></div>'
        "</div>"
        '<div>'
        '<table class="metric-table"><thead><tr><th>Arm · clean comparison</th><th>ECE</th><th>Brier</th><th>BSS</th></tr></thead><tbody>'
        '<tr><td>Single-Table (HistGB)</td><td class="num green">0.0190</td><td class="num">0.1699</td><td class="num">+0.0666</td></tr>'
        '<tr class="hi"><td>Manual PIT + TabPFN-4 · live</td><td class="num">0.0363</td><td class="num">0.1672</td><td class="num">+0.0815</td></tr>'
        '<tr><td>Manual Flattening + GBDT</td><td class="num">0.0456</td><td class="num">0.1662</td><td class="num">+0.0870</td></tr>'
        '<tr><td>TabPFN-Rel · live RPI</td><td class="num red">0.0871</td><td class="num">0.1796</td><td class="num">+0.0133</td></tr>'
        '<tr><td>Climatology (test ECE shown)</td><td class="num">0.0151</td><td class="num">0.1820</td><td class="num">0.0000</td></tr>'
        "</tbody></table>"
        '<div class="note card" style="margin-top:18px">'
        "<strong>Calibration:</strong> single-table has the best ECE at 0.019, while TabPFN-Rel live is badly "
        "calibrated at 0.087. <strong>Decision rule:</strong> leaky join excluded; live Manual PIT + TabPFN-4 wins "
        "clean PR-AUC; TabPFN-Rel live stays an honest negative result.</div>"
        "</div></div>"
    )
    s6 = demo_video.scene_section(
        6,
        total,
        right="Door 15 / 08 · Leaky trap & calibration",
        heading="Leaky trap & calibration honesty",
        subheading="Future-leakage inflation exposed and excluded · ECE across clean arms · official test split",
        body_html=s6_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="GEX = PIT PROXIES, NOT EXCHANGE-GRADE DATA · 624 TEST ROWS",
        live_text=LIVE_TEXT,
    )

    # Scene 7 — takeaway + closing
    s7_body = (
        demo_video.info_cards(
            [
                (
                    "Winner · clean PR-AUC",
                    "Live TabPFN-4 0.4223",
                    "Manual PIT + TabPFN-4 just ahead of manual GBDT (0.4174) on the official test split, with "
                    "BSS +0.0815 and ECE 0.0363.",
                ),
                (
                    "Honest negative",
                    "TabPFN-Rel live 0.3545",
                    "Relational RPI auto-join reaches 0.3545 PR-AUC and +0.0133 BSS with ECE 0.0871 — a real "
                    "result, not a win, on this bar-keyed schema.",
                ),
                (
                    "Exposed & rejected",
                    "Leaky SQL join = TRAP",
                    "No temporal cutoff inflates ROC-AUC by +0.128 and PR-AUC by +0.287; excluded from the "
                    "decision rule and never presented as skill.",
                ),
            ],
            accents=("cyan", "gold", "red"),
        )
        + "<div style=\"height:14px\"></div>"
        + demo_video.closing_block(
            "Live hosted TabPFN-4 · TabPFN-Rel live RPI · official test split 624 rows · GEX proxies disclosed"
        )
    )
    s7 = demo_video.scene_section(
        7,
        total,
        right="Door 15 / 08 · Takeaway",
        heading="Takeaway · discipline and honest negatives",
        subheading="Point-in-time joins and honest negative results belong in the same benchmark",
        body_html=s7_body,
        pill_html=demo_video.pill("● LIVE TABPFN-4"),
        footer_center="DOOR 15 · TABPFN REL · KRUPP CAPITAL",
        live_text=LIVE_TEXT,
    )

    return demo_video.deck_html("Door 15 — TabPFN REL demo video", [s1, s2, s3, s4, s5, s6, s7], css_extra=CUSTOM_CSS)


# ---------------------------------------------------------------------------
# Recording pipeline + CLI
# ---------------------------------------------------------------------------


def record_video(
    *,
    out_path: Path,
    script_path: Path,
    metrics_path: Path,
    chart_path: Path,
    voice: str,
    speed: float,
    work_dir: Path,
    model_dir: Optional[Path] = None,
    hex_check: bool = True,
) -> Dict[str, Any]:
    load_live_metrics(metrics_path)
    scenes = load_script_scenes(script_path)
    if not chart_path.is_file():
        raise FileNotFoundError("Missing chart image: %s" % chart_path)
    deck = build_deck_html(chart_path)
    return demo_video.record_demo(
        out_path=out_path,
        work_dir=work_dir,
        deck_html=deck,
        scenes=scenes,
        voice=voice,
        speed=speed,
        model_dir=model_dir,
        max_duration=MAX_DURATION_SECONDS,
        hex_check=hex_check,
        expected_terms=HEX_EXPECTED_TERMS,
    )


def _add_door_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT), help="VIDEO_SCRIPT.md path (narration source).")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS), help="Live metrics.json path.")
    parser.add_argument("--chart", default=str(DEFAULT_CHART), help="Committed KC Terminal chart PNG (rel_vs_flattened_gbdt.png).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return demo_video.run_video_cli(
        door_label="Door 15",
        description="Record the Door 15 demo video from committed live metrics, chart and VIDEO_SCRIPT.md.",
        default_out=DEFAULT_OUT,
        scene_labels=SCENE_LABELS,
        record_fn=record_video,
        door_arguments=_add_door_arguments,
        door_kwargs=lambda args: {
            "script_path": Path(args.script),
            "metrics_path": Path(args.metrics),
            "chart_path": Path(args.chart),
        },
        argv=argv,
    )


if __name__ == "__main__":
    sys.exit(main())
