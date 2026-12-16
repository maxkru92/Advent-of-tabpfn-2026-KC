"""Generic PK/FK relational auto-joiner for the Door 15 star schema.

The TabPFN-Rel arm uses this loader: it reads the declared schema, discovers
primary/foreign keys and joins the four tables into a single feature frame
without hand-written per-feature flattening code.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from relational_schema import load_relational_tables, load_schema  # noqa: E402

NON_FEATURE_COLUMNS = {"session_id", "ts_utc", "target", "split", "symbol", "session_date", "vix_regime"}
BASE_TABLE = "es_hourly_bars"


class RelationalJoinError(RuntimeError):
    """Raised when the schema-driven join would change row cardinality."""


def _join_columns(left: str, right: str, schema: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Find the declared join keys between two tables (either direction)."""
    for rel in schema.get("relationships", []):
        if rel["left_table"] == left and rel["right_table"] == right:
            return list(rel["left_columns"]), list(rel["right_columns"])
        if rel["left_table"] == right and rel["right_table"] == left:
            return list(rel["right_columns"]), list(rel["left_columns"])
    raise RelationalJoinError("No declared relationship between %s and %s" % (left, right))


def auto_join_relational(
    tables: Dict[str, pd.DataFrame],
    schema: Dict[str, Any],
    base_table: str = BASE_TABLE,
) -> Tuple[pd.DataFrame, List[str], List[Dict[str, Any]]]:
    """Join all tables onto the fact table via the declared PK/FK graph.

    Returns ``(joined_frame, feature_columns, join_trace)``. The base row
    count and order are preserved; one-to-one / many-to-one uniqueness of the
    right-hand join keys is enforced. Non-key column collisions are prefixed
    with the source table name.
    """
    if base_table not in tables:
        raise RelationalJoinError("Base table %r is missing" % base_table)
    joined = tables[base_table].copy().reset_index(drop=True)
    base_rows = len(joined)
    trace: List[Dict[str, Any]] = []
    joined_tables = {base_table}
    pending = [name for name in schema["tables"] if name != base_table]
    # Join single-key dimensions first (market_sessions), then timestamped ones.
    pending.sort(key=lambda n: (len(schema["tables"][n]["primary_key"]), n))

    while pending:
        progressed = False
        for table_name in list(pending):
            right = tables[table_name]
            target = None
            for already in joined_tables:
                try:
                    left_keys, right_keys = _join_columns(already, table_name, schema)
                except RelationalJoinError:
                    continue
                target = (already, left_keys, right_keys)
                break
            if target is None:
                continue
            _, left_keys, right_keys = target
            if right.duplicated(subset=right_keys).any():
                raise RelationalJoinError(
                    "Right-hand keys %s in %s are not unique" % (right_keys, table_name)
                )
            overlap = [c for c in right.columns if c in joined.columns and c not in right_keys]
            renamed = {}
            for col in overlap:
                renamed[col] = "%s__%s" % (table_name, col)
            right_renamed = right.rename(columns=renamed)
            before = len(joined)
            joined = joined.merge(
                right_renamed,
                left_on=left_keys,
                right_on=right_keys,
                how="left",
                sort=False,
                validate="many_to_one",
            )
            if len(joined) != before or len(joined) != base_rows:
                raise RelationalJoinError(
                    "Join with %s changed row count from %d to %d" % (table_name, before, len(joined))
                )
            add_cols = [renamed.get(c, c) for c in right.columns if c not in right_keys]
            trace.append(
                {
                    "table": table_name,
                    "joined_on": left_keys,
                    "rows_before": int(before),
                    "rows_after": int(len(joined)),
                    "columns_added": len(add_cols),
                }
            )
            joined_tables.add(table_name)
            pending.remove(table_name)
            progressed = True
            break
        if not progressed:
            raise RelationalJoinError("Cannot join remaining tables: %s" % ", ".join(pending))

    key_columns = set()
    for table_name in (base_table, "market_sessions"):
        key_columns.update(schema["tables"][table_name]["primary_key"])
    feature_columns: List[str] = []
    for col in joined.columns:
        if col in key_columns or col in NON_FEATURE_COLUMNS:
            continue
        if not pd.api.types.is_numeric_dtype(joined[col]):
            continue
        feature_columns.append(col)
    if "target" in feature_columns or "split" in feature_columns:
        raise RelationalJoinError("Target/split leaked into the relational feature set")
    return joined, feature_columns, trace


def load_auto_joined(
    rel_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, List[str], List[Dict[str, Any]], Dict[str, Any]]:
    """Load parquet tables + schema and return the auto-joined feature frame."""
    tables, schema = load_relational_tables(out_dir=rel_dir)
    joined, feature_columns, trace = auto_join_relational(tables, schema)
    return joined, feature_columns, trace, schema
