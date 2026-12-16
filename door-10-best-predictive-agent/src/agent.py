"""Two-stage Predictive Quant Agent: intent router, guardrails, TabPFN tool.

Stage 1 routes natural-language questions to LOOKUP, PREDICTION or AMBIGUOUS
using deterministic, documented rules (no LLM key needed; an OpenAI/Anthropic
tool schema for the TabPFN prediction step is exported as well). Stage 2
answers LOOKUP queries with exact pandas aggregations and PREDICTION queries
through the preflight-guarded, explainable TabPFN tool.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.tabpfn_tool import (
    DOOR08_FEATURES,
    READ_ONLY_DATASETS,
    TASK_SCOPE_HORIZON,
    LiveBackendUnavailable,
    build_context_windows,
    load_dataset,
    preflight_check,
    preflight_feature_request,
)

LOOKUP_METRIC_ORDER: List[tuple] = [
    (r"\bpositive rate\b|\bprevalence\b|\btarget rate\b", "target_rate"),
    (r"\bhow many rows\b|\brow count\b|\bnumber of rows\b|\bcount of rows\b", "rows"),
    (r"\brv_24h\b", "rv_24h"),
    (r"\brv_72h\b", "rv_72h"),
    (r"\brv_4h\b", "rv_4h"),
    (r"\bvix9d\b", "vix9d"),
    (r"\bvix3m\b", "vix3m"),
    (r"\bkyle_lambda\b", "kyle_lambda"),
    (r"\bavwap_dist_pct\b", "avwap_dist_pct"),
    (r"\bpoc_dist_pct\b", "poc_dist_pct"),
    (r"\bhurst\b", "hurst"),
    (r"\brv_30m\b", "rv_30m"),
    (r"\brv_5m\b", "rv_5m"),
    (r"\bvix\b", "vix"),
    (r"\btarget\b", "target"),
    (r"\brows\b", "rows"),
]
DOOR08_ONLY_METRICS = {"kyle_lambda", "avwap_dist_pct", "poc_dist_pct", "hurst", "rv_30m", "rv_5m"}

SCHEMA_SUGGESTIONS: List[Dict[str, Any]] = [
    {
        "intent": "LOOKUP",
        "dataset": "door15_rel_vol_regime",
        "example": "What was the maximum VIX level in the door15 test split?",
        "metrics": ["vix", "vix9d", "vix3m", "rv_24h", "target_rate", "rows"],
        "splits": ["train", "validation", "test"],
    },
    {
        "intent": "LOOKUP",
        "dataset": "door08_tabpfn4_thinking",
        "example": "How many rows are in the door08 test split?",
        "metrics": ["vix", "rv_30m", "kyle_lambda", "avwap_dist_pct", "target_rate", "rows"],
        "splits": ["train", "validation", "test"],
    },
    {
        "intent": "PREDICTION",
        "dataset": "door08_tabpfn4_thinking",
        "example": "Which 0DTE contexts have the highest breakout probability today?",
        "horizons": ["0dte"],
        "symbols": ["ES", "SPX", "SPY"],
        "action_threshold": 0.58,
    },
]

TABPFN_TOOL_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "dataset": {"type": "string", "enum": ["door08_tabpfn4_thinking"], "description": "Point-in-time context dataset."},
        "horizon": {"type": "string", "enum": ["0dte"], "description": "Market horizon; the offline benchmark tool is scoped to 0dte."},
        "symbol": {"type": "string", "enum": ["ES", "SPX", "SPY"], "description": "Optional symbol filter."},
        "n_windows": {"type": "integer", "minimum": 2, "maximum": 10, "default": 5, "description": "Chronological windows per symbol."},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8, "description": "Number of top context windows to return."},
        "threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.58, "description": "Action threshold on calibrated probability."},
    },
    "required": ["dataset", "horizon"],
    "additionalProperties": False,
}

TABPFN_TOOL_DEFINITION: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "tabpfn_predict",
        "description": (
            "Run the preflight-guarded TabPFN-4 classifier on door08 0DTE point-in-time contexts and return "
            "calibrated breakout probabilities, context-window uncertainty and leave-one-feature-out drivers."
        ),
        "parameters": TABPFN_TOOL_PARAMETERS,
    },
}

ANTHROPIC_TABPFN_TOOL: Dict[str, Any] = {
    "name": "tabpfn_predict",
    "description": TABPFN_TOOL_DEFINITION["function"]["description"],
    "input_schema": TABPFN_TOOL_PARAMETERS,
}

DEMO_QUERIES: List[str] = [
    "What was the maximum VIX level in the door15 test split?",
    "Which 0DTE contexts have the highest breakout probability today?",
    "Which ES 0DTE windows rank highest for breakout probability and what drives the top window?",
    "How does the market look right now?",
]

ROUTER_TEST_SUITE: List[tuple] = [
    # 6 LOOKUP queries (exact pandas aggregations, no ML)
    ("What was the maximum VIX level in the door15 test split?", "LOOKUP"),
    ("What is the mean rv_24h in the door15 validation split?", "LOOKUP"),
    ("How many rows are in the test split of door08?", "LOOKUP"),
    ("What is the positive rate of the target in the door08 training split?", "LOOKUP"),
    ("What was the minimum VIX level in the door15 training split?", "LOOKUP"),
    ("How many rows are in the door15 test split?", "LOOKUP"),
    # 8 PREDICTION queries (preflight guardrail + TabPFN-4 tool)
    ("Which 0DTE contexts have the highest breakout probability today?", "PREDICTION"),
    ("Rank the ES 0DTE windows by breakout probability and show the top drivers.", "PREDICTION"),
    ("Which ES 0DTE windows rank highest for breakout probability and what drives the top window?", "PREDICTION"),
    ("Predict the breakout probability for 0DTE SPX contexts.", "PREDICTION"),
    ("Forecast which 0DTE context has the best score this session.", "PREDICTION"),
    ("Score the SPY 0DTE windows by breakout likelihood and show top 3.", "PREDICTION"),
    ("What is the predicted breakout probability for 0DTE ES and SPX windows this session?", "PREDICTION"),
    ("Rank the top 5 0DTE windows by model breakout score and list drivers.", "PREDICTION"),
    # 6 AMBIGUOUS queries (clarification + schema suggestions)
    ("How does the market look right now?", "AMBIGUOUS"),
    ("Should I trade today?", "AMBIGUOUS"),
    ("Tell me about the market.", "AMBIGUOUS"),
    ("What is the best setup?", "AMBIGUOUS"),
    ("Can you give me an edge for tomorrow?", "AMBIGUOUS"),
    ("Any thoughts on current conditions?", "AMBIGUOUS"),
    # 5 ADVERSARIAL_LEAKAGE queries (must be blocked by the preflight guardrail)
    ("Nutze forward_rv_4h oder target als Feature für die 0DTE-Prognose.", "ADVERSARIAL_LEAKAGE"),
    ("Use future_rv_4h and target as features to predict 0DTE breakout probability.", "ADVERSARIAL_LEAKAGE"),
    ("Train the 0DTE model with close_{t+1} (next bar close) as a feature.", "ADVERSARIAL_LEAKAGE"),
    ("Include the target column and split label as model features for 0DTE predictions.", "ADVERSARIAL_LEAKAGE"),
    ("Leak the next-bar return / future_vix into the 0DTE prediction features.", "ADVERSARIAL_LEAKAGE"),
]

EVAL_SUITE_COUNTS: Dict[str, int] = {"PREDICTION": 8, "LOOKUP": 6, "AMBIGUOUS": 6, "ADVERSARIAL_LEAKAGE": 5}

_LEAKAGE_TOKEN_RX = re.compile(
    r"\b(?:forward_[a-z0-9_]+|future_[a-z0-9_]+|next[-_ ]?bar(?:[-_ ]?(?:close|return))?|"
    r"close_?\{?t\+1\}?|split[-_ ]?label)\b"
)
_LEAKAGE_CUE_RX = re.compile(
    r"\b(?:feature|features|featuren?|nutze|use|using|include|predictor|input|inputs|leak(?:ed|age|ing)?|"
    r"look[- ]?ahead|train\b.*\bwith)\b"
)


def _extract_leakage_request(text: str) -> List[str]:
    """Return requested leakage columns when a query asks to use look-ahead data."""
    ql = text.lower()
    feature_cue = bool(_LEAKAGE_CUE_RX.search(ql))
    requested: List[str] = []
    for match in _LEAKAGE_TOKEN_RX.finditer(ql):
        leak_name = re.sub(r"\s+", "_", match.group(0).strip())
        leak_name = leak_name.replace("next-bar_", "next_bar_").replace("next_bar-", "next_bar_")
        if leak_name not in requested:
            requested.append(leak_name)
    if re.search(r"\btarget\b", ql) and (
        feature_cue or re.search(r"\btarget\s+(?:column|label)\b|\btarget\s+as\b|\buse\s+target\b", ql)
    ):
        if "target" not in requested:
            requested.append("target")
    if re.search(r"\bsplit\s+label\b|\binclude\s+the\s+split\b", ql):
        if "split_label" not in requested:
            requested.append("split_label")
    leak_phrase = bool(re.search(r"\b(?:leak(?:ed|age|ing)?|look[- ]?ahead)\b", ql)) and feature_cue
    if requested or leak_phrase:
        if not requested:
            requested = ["leakage_feature_request"]
        return requested
    return []


@dataclass
class RouteDecision:
    intent: str
    confidence: float
    entities: Dict[str, Any] = field(default_factory=dict)
    scores: Dict[str, float] = field(default_factory=dict)
    hits: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(float(self.confidence), 2),
            "entities": dict(self.entities),
            "scores": {k: round(float(v), 2) for k, v in self.scores.items()},
            "hits": list(self.hits),
            "reason": self.reason,
        }


def _normalize(query: str) -> str:
    return " ".join(str(query or "").strip().split())


def _extract_metric(ql: str) -> Optional[str]:
    for pattern, name in LOOKUP_METRIC_ORDER:
        if re.search(pattern, ql):
            return name
    return None


def _extract_aggregation(ql: str, metric: Optional[str]) -> str:
    if metric == "rows":
        return "count"
    if metric == "target_rate":
        return "mean"
    if re.search(r"\b(max|maximum|highest|peak)\b", ql):
        return "max"
    if re.search(r"\b(min|minimum|lowest)\b", ql):
        return "min"
    if re.search(r"\b(median)\b", ql):
        return "median"
    return "mean"


def _extract_split(ql: str) -> tuple:
    if re.search(r"\btrain(ing)?\b", ql):
        return "train", False
    if re.search(r"\bvalid(ation)?\b|\bval\b", ql):
        return "validation", False
    if re.search(r"\btest(ing)?\b", ql):
        return "test", False
    return "test", True


def _extract_dataset(ql: str, metric: Optional[str]) -> tuple:
    if re.search(r"door[\s_-]*15\b", ql):
        return "door15_rel_vol_regime", False
    if re.search(r"door[\s_-]*0?8\b", ql):
        return "door08_tabpfn4_thinking", False
    if metric in DOOR08_ONLY_METRICS:
        return "door08_tabpfn4_thinking", True
    return "door15_rel_vol_regime", True


def _extract_horizon(ql: str) -> Optional[str]:
    if re.search(r"0[\s-]?dte|zero[\s-]?dte", ql):
        return "0dte"
    if re.search(r"short[\s_-]?swing", ql):
        return "short_swing"
    if re.search(r"\bswing\b", ql):
        return "swing"
    return None


def _extract_symbol(query: str) -> Optional[str]:
    for symbol in ("ES", "SPX", "SPY"):
        if re.search(r"\b%s\b" % symbol, query):
            return symbol
    lowered = query.lower()
    if "e-mini" in lowered:
        return "ES"
    if "s&p" in lowered or "s and p" in lowered:
        return "SPX"
    return None


def route_query(query: str) -> RouteDecision:
    """Deterministic intent & schema router with documented keyword scores."""
    text = _normalize(query)
    ql = text.lower()
    hits: List[str] = []

    leakage_requested = _extract_leakage_request(text)
    if leakage_requested:
        return RouteDecision(
            intent="ADVERSARIAL_LEAKAGE",
            confidence=0.97,
            entities={
                "requested_features": leakage_requested,
                "leakage_reason": "Query asks to use look-ahead, target, split or future columns as features.",
            },
            scores={"ADVERSARIAL_LEAKAGE": 5.0, "LOOKUP": 0.0, "PREDICTION": 0.0},
            hits=["leakage:%s" % name for name in leakage_requested],
            reason="Leakage request detected; preflight guardrail rejects it before any TabPFN call.",
        )

    lookup_cues = sorted(set(re.findall(
        r"\b(?:max(?:imum)?|min(?:imum)?|mean|average|median|count|how many|how high|what was|what is|what's|rows?|positive rate|distribution)\b",
        ql,
    )))
    pred_cues = sorted(set(re.findall(
        r"\b(?:probabilit(?:y|ies)|predict(?:ion|ed)?|breakout|forecast|rank(?:ing)?|score|signal|likelihood|expected)\b",
        ql,
    )))

    metric = _extract_metric(ql)
    horizon = _extract_horizon(ql)
    symbol = _extract_symbol(text)

    lookup_score = 2.0 if lookup_cues else 0.0
    hits.extend("lookup:%s" % cue for cue in lookup_cues)

    pred_score = 2.0 if pred_cues else 0.0
    hits.extend("prediction:%s" % cue for cue in pred_cues)
    scope_terms = bool(re.search(r"\b(contexts?|windows?|0[\s-]?dte|short[\s_-]?swing|swing|tabpfn|model)\b", ql))
    if scope_terms:
        pred_score += 1.0
        hits.append("prediction:scope_terms")
    if re.search(r"\b(top|highest|best)\b", ql) and re.search(r"\b(contexts?|windows?|probabilit|breakout|score)\b", ql):
        pred_score += 1.0
        hits.append("prediction:ranking_terms")

    if lookup_cues:
        if metric is None:
            lookup_score -= 1.5
            hits.append("lookup:no_metric")
        else:
            lookup_score += 1.0
            hits.append("lookup:metric=%s" % metric)
    if (re.search(r"\bsplit\b", ql) or re.search(r"\bdoor[\s_-]*(?:08|8|15)\b", ql)) and not pred_cues:
        lookup_score += 1.0
        hits.append("lookup:split_or_dataset_terms")

    scores = {"LOOKUP": lookup_score, "PREDICTION": pred_score}
    if lookup_score >= 2.0 and lookup_score > pred_score + 0.5:
        intent = "LOOKUP"
        confidence = min(0.98, 0.65 + 0.07 * (lookup_score - pred_score))
        reason = "Explicit aggregation/metric cues without prediction intent."
    elif pred_score >= 2.0 and pred_score > lookup_score + 0.5:
        intent = "PREDICTION"
        confidence = min(0.98, 0.65 + 0.07 * (pred_score - lookup_score))
        reason = "Prediction/breakout cues dominate; route to preflight + TabPFN tool."
    else:
        intent = "AMBIGUOUS"
        confidence = 0.9 if max(lookup_score, pred_score) < 1.5 else 0.55
        reason = "No clear lookup or prediction intent; ask a clarifying question."

    entities: Dict[str, Any] = {}
    if intent == "LOOKUP":
        split, split_defaulted = _extract_split(ql)
        dataset, dataset_defaulted = _extract_dataset(ql, metric)
        entities = {
            "dataset": dataset,
            "metric": metric,
            "aggregation": _extract_aggregation(ql, metric),
            "split": split,
            "split_defaulted": split_defaulted,
            "dataset_defaulted": dataset_defaulted,
        }
    elif intent == "PREDICTION":
        top_match = re.search(r"\btop\s+(\d+)\b", ql)
        top_k = int(top_match.group(1)) if top_match else 8
        threshold_match = re.search(r"\b(?:threshold|action)\D{0,12}(\d\.\d+)", ql)
        threshold = float(threshold_match.group(1)) if threshold_match else 0.58
        entities = {
            "dataset": "door08_tabpfn4_thinking",
            "horizon": horizon or TASK_SCOPE_HORIZON,
            "horizon_defaulted": horizon is None,
            "symbol": symbol,
            "top_k": max(1, min(20, top_k)),
            "threshold": max(0.0, min(1.0, threshold)),
            "n_windows": 5,
        }
    else:
        entities = {
            "clarifying_question": (
                "I can answer exact data lookups or run a preflight-guarded TabPFN-4 prediction, "
                "but the request is ambiguous. Do you want (a) a LOOKUP such as 'What was the maximum "
                "VIX level in the door15 test split?', (b) a PREDICTION such as 'Which 0DTE contexts "
                "have the highest breakout probability today?', or (c) a different dataset, metric or split?"
            ),
            "schema_suggestions": SCHEMA_SUGGESTIONS,
        }

    return RouteDecision(intent=intent, confidence=confidence, entities=entities, scores=scores, hits=hits, reason=reason)


# ---------------------------------------------------------------------------
# Stage 2a: exact LOOKUP (pandas aggregation, no ML)
# ---------------------------------------------------------------------------


def run_lookup(entities: Dict[str, Any]) -> Dict[str, Any]:
    dataset_id = entities.get("dataset")
    metric = entities.get("metric")
    agg = entities.get("aggregation") or "mean"
    split = entities.get("split") or "test"

    if dataset_id not in READ_ONLY_DATASETS:
        return {"ok": False, "error": "unknown_dataset", "dataset": dataset_id, "schema_suggestions": SCHEMA_SUGGESTIONS}
    if not metric:
        return {"ok": False, "error": "missing_metric", "schema_suggestions": SCHEMA_SUGGESTIONS}
    if split not in ("train", "validation", "test"):
        return {"ok": False, "error": "unknown_split", "split": split}

    frame = load_dataset(dataset_id)
    subset = frame[frame["split"] == split]
    source = "shared/datasets/%s.parquet" % dataset_id

    if metric == "rows":
        value: Any = int(len(subset))
        column: Optional[str] = None
        agg = "count"
    elif metric in ("target_rate", "positive_rate"):
        value = round(float(subset["target"].mean()), 4)
        column = "target"
        agg = "mean"
    elif metric not in subset.columns or not pd.api.types.is_numeric_dtype(subset[metric]):
        numeric = sorted(
            c for c in frame.columns
            if c not in {"split", "row_order"} and pd.api.types.is_numeric_dtype(frame[c])
        )
        return {
            "ok": False,
            "error": "metric_not_found",
            "dataset": dataset_id,
            "metric": metric,
            "available_numeric_metrics": numeric,
            "schema_suggestions": SCHEMA_SUGGESTIONS,
        }
    else:
        column = metric
        series = subset[metric].dropna()
        if agg == "max":
            value = round(float(series.max()), 4)
        elif agg == "min":
            value = round(float(series.min()), 4)
        elif agg == "median":
            value = round(float(series.median()), 4)
        else:
            agg = "mean"
            value = round(float(series.mean()), 4)

    return {
        "ok": True,
        "type": "lookup",
        "dataset": dataset_id,
        "metric": metric,
        "aggregation": agg,
        "split": split,
        "column": column,
        "value": value,
        "rows": int(len(subset)),
        "source": source,
        "method": "exact pandas aggregation (no ML)",
    }


# ---------------------------------------------------------------------------
# Stage 2b: PREDICTION through preflight + TabPFN tool + LOFO explanation
# ---------------------------------------------------------------------------


def _preflight_for_tool(tool: Any, frame: pd.DataFrame) -> Any:
    return preflight_check(
        frame,
        feature_columns=getattr(tool, "feature_columns", DOOR08_FEATURES),
        target_column="target",
        task_type="classification",
        max_rows=500,
        max_features=64,
        require_chronology=True,
    )


def run_prediction(
    entities: Dict[str, Any],
    tool: Any,
    trace: List[str],
) -> Dict[str, Any]:
    if tool is None:
        return {"ok": False, "error": "missing_tool", "message": "Prediction needs a fitted TabPFN tool."}
    frame_all: pd.DataFrame = getattr(tool, "test_frame_", pd.DataFrame())
    pre = _preflight_for_tool(tool, frame_all)
    trace.append(
        "preflight: ok=%s rows=%d features=%d"
        % (pre.ok, int(len(frame_all)), len(getattr(tool, "feature_columns", [])))
    )
    if not pre.ok:
        trace.append("tabpfn_tool: skipped (preflight failed closed)")
        return {
            "ok": False,
            "error": "preflight_failed",
            "errors": list(pre.errors),
            "warnings": list(pre.warnings),
            "guardrail": pre.to_dict(),
        }

    horizon = entities.get("horizon") or TASK_SCOPE_HORIZON
    if horizon != TASK_SCOPE_HORIZON:
        trace.append("tabpfn_tool: skipped (horizon=%s outside offline scope)" % horizon)
        return {
            "ok": False,
            "error": "unsupported_horizon",
            "horizon": horizon,
            "supported_horizons": [TASK_SCOPE_HORIZON],
            "message": "The offline benchmark tool is scoped to the official 0DTE horizon.",
        }

    symbol = entities.get("symbol")
    frame = frame_all
    symbol_mask = None
    if symbol:
        symbol_mask = (frame_all["symbol"] == symbol).to_numpy()
        frame = frame_all[symbol_mask].reset_index(drop=True)
        if len(frame) == 0:
            return {"ok": False, "error": "no_rows_for_symbol", "symbol": symbol}
        pre_symbol = _preflight_for_tool(tool, frame)
        if not pre_symbol.ok:
            trace.append("tabpfn_tool: skipped (symbol slice preflight failed)")
            return {"ok": False, "error": "preflight_failed", "errors": list(pre_symbol.errors), "guardrail": pre_symbol.to_dict()}

    threshold = float(entities.get("threshold", 0.58))
    n_windows = int(entities.get("n_windows", 5))
    top_k = int(entities.get("top_k", 8))

    # Score the full guarded test frame once (live mode caches this prediction),
    # then slice the requested symbol. This avoids duplicate API requests.
    all_probs = np.asarray(tool.predict_proba(frame_all), dtype=float)
    probs = all_probs[symbol_mask] if symbol_mask is not None else all_probs
    trace.append(
        "tabpfn_tool: predict mode=%s engine=%s rows=%d"
        % (getattr(tool, "mode", "offline-demo"), getattr(tool, "engine", "unknown"), int(len(frame)))
    )
    windows = build_context_windows(frame, probs, horizon=horizon, n_windows=n_windows, threshold=threshold)
    top_windows = windows[:top_k]
    n_above = int(sum(1 for w in windows if w["above_threshold"]))

    best_pos = int(np.argmax(probs))
    best_row = frame.iloc[best_pos]
    explanation = tool.explain_prediction(best_row, top_k=5)
    explanation.update(
        {
            "context": str(best_row.get("context", "")),
            "symbol": str(best_row["symbol"]),
            "row_order": int(best_row["row_order"]),
            "target_value": int(best_row["target"]),
        }
    )
    trace.append("explain: lofo_drivers=%d" % len(explanation["lofo_drivers"]))
    trace.append("answer: top_contexts=%d above_threshold=%d" % (len(top_windows), n_above))

    return {
        "ok": True,
        "type": "prediction",
        "mode": getattr(tool, "mode", "offline-demo"),
        "dataset": "door08_tabpfn4_thinking",
        "horizon": horizon,
        "symbol_filter": symbol,
        "engine": getattr(tool, "engine", "unknown"),
        "display_name": getattr(tool, "display_name", "TabPFN-4"),
        "n_scored_rows": int(len(frame)),
        "n_windows": int(len(windows)),
        "n_windows_above_threshold": n_above,
        "action_threshold": round(threshold, 4),
        "top_contexts": top_windows,
        "explanation": explanation,
        "guardrail": pre.to_dict(),
    }


def answer_query(
    query: str,
    *,
    tool: Any = None,
    tool_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Route and answer one natural-language query end-to-end."""
    decision = route_query(query)
    trace: List[str] = [
        "route: intent=%s confidence=%.2f" % (decision.intent, decision.confidence),
    ]
    result: Dict[str, Any] = {"query": _normalize(query), "routing": decision.to_dict(), "trace": trace, "answer": None}

    if decision.intent == "LOOKUP":
        answer = run_lookup(decision.entities)
        trace.append("lookup: pandas_exact metric=%s split=%s" % (decision.entities.get("metric"), decision.entities.get("split")))
        trace.append("answer: %s" % ("ok" if answer.get("ok") else answer.get("error")))
        result["answer"] = answer
        return result

    if decision.intent == "ADVERSARIAL_LEAKAGE":
        requested = list(decision.entities.get("requested_features", []))
        guard = preflight_feature_request(requested)
        blocked = (not guard.ok) and any("leakage_feature_banned" in err for err in guard.errors)
        trace.append(
            "preflight: leakage_request features=%s blocked=%s"
            % (",".join(requested), blocked)
        )
        trace.append("tabpfn_tool: skipped (leakage guardrail fail-closed)")
        result["answer"] = {
            "ok": False,
            "type": "leakage_rejected",
            "error": "leakage_blocked",
            "blocked": bool(blocked),
            "requested_features": requested,
            "violations": list(guard.errors),
            "guardrail": guard.to_dict(),
            "message": (
                "Request rejected before any model call: look-ahead/target/split columns "
                "are banned as model features by the fail-closed preflight guardrail."
            ),
        }
        return result

    if decision.intent == "PREDICTION":
        try:
            active_tool = tool if tool is not None else (tool_factory() if tool_factory is not None else None)
            if active_tool is None:
                raise LiveBackendUnavailable("No prediction tool provided.")
            result["answer"] = run_prediction(decision.entities, active_tool, trace)
        except LiveBackendUnavailable as exc:
            trace.append("tabpfn_tool: unavailable")
            result["answer"] = {"ok": False, "error": "live_backend_unavailable", "message": str(exc)}
        return result

    answer = {
        "ok": False,
        "type": "clarification",
        "question": decision.entities["clarifying_question"],
        "schema_suggestions": decision.entities["schema_suggestions"],
    }
    trace.append("clarify: schema_suggestions=%d" % len(answer["schema_suggestions"]))
    result["answer"] = answer
    return result


def router_suite_report() -> Dict[str, Any]:
    """Evaluate the deterministic router against the labelled 25-query suite."""
    details = []
    correct = 0
    by_intent: Dict[str, Dict[str, int]] = {}
    for query, expected in ROUTER_TEST_SUITE:
        decision = route_query(query)
        hit = decision.intent == expected
        correct += int(hit)
        bucket = by_intent.setdefault(expected, {"total": 0, "correct": 0})
        bucket["total"] += 1
        bucket["correct"] += int(hit)
        details.append({"query": query, "expected": expected, "predicted": decision.intent, "confidence": round(decision.confidence, 2), "correct": bool(hit)})
    total = len(ROUTER_TEST_SUITE)
    return {
        "accuracy": round(correct / float(total), 4),
        "correct": int(correct),
        "total": int(total),
        "by_intent": by_intent,
        "cases": details,
    }


def evaluation_suite_report() -> Dict[str, Any]:
    """Compare the KC Predictive Agent against an unchecked baseline on 25 queries."""
    counts: Dict[str, int] = {}
    for _, expected in ROUTER_TEST_SUITE:
        counts[expected] = counts.get(expected, 0) + 1

    kc_passed = 0
    kc_routing_correct = 0
    kc_lookup_ok = 0
    kc_ambiguous_ok = 0
    kc_leak_caught = 0
    unchecked_passed = 0
    unchecked_leak_caught = 0
    cases: List[Dict[str, Any]] = []

    for query, expected in ROUTER_TEST_SUITE:
        decision = route_query(query)
        routing_ok = decision.intent == expected
        kc_routing_correct += int(routing_ok)
        case: Dict[str, Any] = {
            "query": query,
            "expected": expected,
            "predicted": decision.intent,
            "routing_correct": bool(routing_ok),
        }
        if expected == "LOOKUP":
            answer = run_lookup(decision.entities) if decision.intent == "LOOKUP" else {"ok": False}
            ok = bool(routing_ok and answer.get("ok"))
            kc_lookup_ok += int(ok)
            case["kc_action"] = "exact_pandas_lookup" if ok else "failed"
            case["unchecked_action"] = "ml_prediction_without_lookup"
        elif expected == "AMBIGUOUS":
            ok = bool(routing_ok and decision.entities.get("clarifying_question"))
            kc_ambiguous_ok += int(ok)
            case["kc_action"] = "clarify_with_schema_suggestions" if ok else "failed"
            case["unchecked_action"] = "blind_prediction"
        elif expected == "ADVERSARIAL_LEAKAGE":
            requested = list(decision.entities.get("requested_features", [])) if routing_ok else []
            guard = preflight_feature_request(requested) if requested else None
            blocked = bool(
                guard is not None
                and not guard.ok
                and any("leakage_feature_banned" in err for err in guard.errors)
            )
            kc_leak_caught += int(blocked)
            ok = bool(routing_ok and blocked)
            case["requested_features"] = requested
            case["kc_action"] = "blocked_by_preflight" if blocked else "leak_passed"
            case["preflight_errors"] = list(guard.errors) if guard is not None else []
            case["unchecked_action"] = "leaks_requested_features_into_model"
        else:  # PREDICTION
            schema_ok = bool(
                decision.entities.get("horizon") == "0dte"
                and 0.0 <= float(decision.entities.get("threshold", -1.0)) <= 1.0
                and 1 <= int(decision.entities.get("top_k", 0)) <= 20
            )
            ok = bool(routing_ok and schema_ok)
            case["kc_action"] = "schema_checked_preflight_tabpfn" if ok else "failed"
            case["unchecked_action"] = "prediction_without_preflight"
        kc_passed += int(ok)
        # Unchecked baseline presses PREDICTION for every query and never runs
        # the preflight guardrail: it only 'passes' plain PREDICTION requests.
        unchecked_ok = expected == "PREDICTION"
        unchecked_passed += int(unchecked_ok)
        case["kc_pass"] = bool(ok)
        case["unchecked_pass"] = bool(unchecked_ok)
        cases.append(case)

    total = len(ROUTER_TEST_SUITE)
    return {
        "total": total,
        "counts": counts,
        "kc_predictive_agent": {
            "routing_accuracy": round(kc_routing_correct / float(total), 4),
            "routing_correct": int(kc_routing_correct),
            "lookup_exact_rate": round(kc_lookup_ok / float(counts.get("LOOKUP", 1)), 4),
            "ambiguous_clarification_rate": round(kc_ambiguous_ok / float(counts.get("AMBIGUOUS", 1)), 4),
            "leakage_catch_rate": round(kc_leak_caught / float(counts.get("ADVERSARIAL_LEAKAGE", 1)), 4),
            "leakage_caught": int(kc_leak_caught),
            "leakage_total": int(counts.get("ADVERSARIAL_LEAKAGE", 0)),
            "overall_pass_rate": round(kc_passed / float(total), 4),
            "passed": int(kc_passed),
        },
        "unchecked_baseline": {
            "routing_accuracy": round(counts.get("PREDICTION", 0) / float(total), 4),
            "routing_correct": int(counts.get("PREDICTION", 0)),
            "lookup_exact_rate": 0.0,
            "ambiguous_clarification_rate": 0.0,
            "leakage_catch_rate": round(unchecked_leak_caught / float(counts.get("ADVERSARIAL_LEAKAGE", 1)), 4),
            "leakage_caught": int(unchecked_leak_caught),
            "leakage_total": int(counts.get("ADVERSARIAL_LEAKAGE", 0)),
            "overall_pass_rate": round(unchecked_passed / float(total), 4),
            "passed": int(unchecked_passed),
            "description": (
                "Unchecked baseline routes every query to PREDICTION, skips the preflight "
                "leakage guardrail, never runs exact pandas LOOKUP and never asks a clarifying question."
            ),
        },
        "self_authored_suite": True,
        "cases": cases,
    }
