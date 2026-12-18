#!/usr/bin/env python3
"""Submission consistency check for the Advent-of-TabPFN-2026-KC doors.

For every ``door-*`` directory, checks:

* **Mandatory files** — README.md, VIDEO_SCRIPT.md, pyproject.toml, src/, tests/,
  data/, results/. Doors that are not marked ``Upcoming`` in their README
  (live submissions) must also ship ``results/metrics.json``.
* **Internal links** — relative Markdown links (``[text](path)``) and
  path-shaped inline code (``src/…``, ``results/…``, ``shared/…``, ``../…``,
  ``door-…/…``) must resolve to an existing file or directory. Bare filenames
  such as ``metrics.json`` or ``.html`` are ambiguous mentions and are skipped.
* **README numbers vs. metrics.json** — every number in the README that is
  printed with 3 or more decimals (tables and prose, outside fenced code
  blocks) must match a value in ``results/metrics.json``. Committed companion
  artifacts (``results/*.json``, ``results/*.npz``), ``shared/datasets/
  MANIFEST.json`` and sibling door metrics for cross-door references are also
  accepted; derived deltas between two metrics match when they equal a
  candidate difference. ``Size`` rows are checked against committed Parquet
  file sizes in MiB. Percentage cells are compared with the metric multiplied
  by 100. An explicitly labelled offline-demo surrogate number is skipped when
  the door has no committed ``results/metrics_offline_demo.json``. Reports
  with no ``metrics.json`` (scaffold doors) skip this check.
* **Current test counts** — the door's pytest collection count must match the
  "N tests pass(ing)" / "pytest N passed" claims in its README (when present).
  Collection runs with ``--collect-only`` and no live credentials.

Usage:
    python3 shared/submission_check.py                 # check every door
    python3 shared/submission_check.py --door door-01-go-big-tabpfn4
    python3 shared/submission_check.py --root /path    # another checkout
    python3 shared/submission_check.py --no-tests      # skip pytest collection

Exit code 0 when clean, 1 when any check reports a finding.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from bisect import bisect_left
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_FINDINGS = 1

MANDATORY_FILES = ("README.md", "VIDEO_SCRIPT.md", "pyproject.toml")
MANDATORY_DIRS = ("src", "tests", "data", "results")

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_CODE_RE = re.compile(r"`([^`]+)`")
_NODEPS_RE = re.compile(r"(?i)(family|dist|_agent_bundle|unable|version|regime|seed|v\d|\.\d+\.\d+)")
_NUM_RE = re.compile(r"(?<![0-9A-Za-z_.])[+−\-]?\d+\.\d{3,}(%?)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$")


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def door_dirs(root: Path) -> List[Path]:
    """All ``door-*`` directories under ``root``, sorted by name."""
    if not root.is_dir():
        return []
    doors = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("door-")]
    return sorted(doors, key=lambda p: p.name)


class Doc:
    """Markdown text with fence awareness and heading tracking."""

    def __init__(self, text: str) -> None:
        self.lines = text.splitlines()
        self.in_fence: List[bool] = []
        self.heading: List[str] = []
        inside = False
        current = ""
        for line in self.lines:
            if _FENCE_RE.match(line):
                inside = not inside
                self.in_fence.append(True)
                self.heading.append(current)
                continue
            self.in_fence.append(inside)
            m = _HEADING_RE.match(line)
            if m and not inside:
                current = m.group(2)
            self.heading.append(current)

    def body_lines(self) -> Iterable[Tuple[int, str]]:
        """1-based line number and text for lines outside fenced code."""
        for idx, line in enumerate(self.lines, 1):
            if not self.in_fence[idx - 1]:
                yield idx, line


def _readme_path(door: Path) -> Path:
    return door / "README.md"


def is_upcoming(readme: Path) -> bool:
    """True when the README's status table marks the door ``Upcoming``."""
    if not readme.is_file():
        return False
    doc = Doc(readme.read_text(encoding="utf-8"))
    for _, line in doc.body_lines():
        if re.match(r"^\|\s*\*{0,2}Status\*{0,2}\s*\|", line):
            cells = [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 2 and cells[1].startswith("Upcoming"):
                return True
    return False


# --------------------------------------------------------------------------- #
# 1. Mandatory files
# --------------------------------------------------------------------------- #
def check_mandatory(door: Path) -> List[str]:
    issues: List[str] = []
    upcoming = is_upcoming(_readme_path(door))
    for name in MANDATORY_FILES:
        if not (door / name).is_file():
            issues.append(f"missing mandatory file: {name}")
    for name in MANDATORY_DIRS:
        if not (door / name).is_dir():
            issues.append(f"missing mandatory directory: {name}/")
    if not upcoming and not (door / "results" / "metrics.json").is_file():
        issues.append("missing results/metrics.json (live submission)")
    return issues


# --------------------------------------------------------------------------- #
# 2. Internal links
# --------------------------------------------------------------------------- #
_REPO_ROOTS = ("src", "tests", "results", "data", "shared", "scripts", "docs")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def check_links(door: Path, root: Path) -> List[str]:
    readme = _readme_path(door)
    if not readme.is_file():
        return []
    doc = Doc(readme.read_text(encoding="utf-8"))
    issues: List[Tuple[int, str]] = []

    for lineno, line in doc.body_lines():
        # Markdown links: [text](target)
        for m in _LINK_RE.finditer(line):
            target = m.group(2).strip()
            if target.startswith(("http://", "https://", "mailto:", "#", "tel:")):
                continue
            path_part = target.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            resolved = (door / path_part).resolve() if not path_part.startswith("/") else Path(path_part)
            if not resolved.exists():
                issues.append((lineno, f"broken link: {target}"))
            elif not _inside(resolved, root):
                issues.append((lineno, f"link escapes repo root: {target}"))

        # Path-shaped inline-code repository paths: `results/metrics.json`,
        # `../shared/...`. Bare filenames and extensions are skipped.
        for m in _CODE_RE.finditer(line):
            ref = m.group(1).strip()
            if not ref or " " in ref or "::" in ref or ref.endswith("/"):
                continue
            if any(ch in ref for ch in "*<>{}[]") or "…" in ref or "..." in ref:
                continue
            if ref.startswith(("http://", "https://", "#")):
                continue
            ref_path = ref.split("#", 1)[0].split("?", 1)[0]
            if not ref_path or ref_path in (".", ".."):
                continue
            if "/" not in ref_path and not ref_path.startswith("door-"):
                continue
            head = ref_path.split("/", 1)[0]
            if ref_path.startswith(("../", "./")):
                resolved = (door / ref_path).resolve()
            elif ref_path.startswith("door-"):
                resolved = (root / ref_path).resolve()
            elif head in _REPO_ROOTS:
                resolved = (door / ref_path).resolve() if (door / head).exists() else (root / ref_path).resolve()
            else:
                continue
            if not resolved.exists():
                issues.append((lineno, f"missing path: `{ref}`"))

    seen: set = set()
    out: List[str] = []
    for lineno, msg in issues:
        key = (lineno, msg)
        if key in seen:
            continue
        seen.add(key)
        out.append(f"line {lineno}: {msg}")
    return out


# --------------------------------------------------------------------------- #
# 3. README numbers vs. metrics.json
# --------------------------------------------------------------------------- #
_OFFLINE_LABEL_RE = re.compile(
    r"\boffline\b.*\b(?:surrogate|demo)\b|\b(?:surrogate|demo)\b.*\boffline\b", re.I
)


def _collect_numbers(obj: object, out: List[float]) -> None:
    if isinstance(obj, dict):
        for value in obj.values():
            _collect_numbers(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _collect_numbers(value, out)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        if obj == obj and obj not in (float("inf"), float("-inf")):
            out.append(float(obj))


def _collect_json_numbers(path: Path, out: List[float]) -> None:
    try:
        _collect_numbers(json.loads(path.read_text(encoding="utf-8")), out)
    except (OSError, ValueError):
        return


def _collect_sibling_numbers(data: object, out: List[float]) -> None:
    """Collect only prevalence/rate scalars from a sibling door's metrics.

    README cross-references copy split prevalence rates (e.g. Door 08's train
    prevalence or Door 03's validation prevalence), not every nested metric.
    """
    if isinstance(data, dict):
        for key, value in data.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and (key.endswith("_rate") or "prevalence" in key.lower())
            ):
                number = float(value)
                if number == number and abs(number) != float("inf"):
                    out.append(number)
            else:
                _collect_sibling_numbers(value, out)
    elif isinstance(data, list):
        for value in data:
            _collect_sibling_numbers(value, out)


def _collect_npz_summary(path: Path, out: List[float]) -> None:
    """Collect only per-array extrema/mean, never raw prediction arrays."""
    try:
        import numpy as np

        with np.load(str(path), allow_pickle=False) as data:
            for key in data.files:
                array = data[key]
                if not np.issubdtype(array.dtype, np.number):
                    continue
                values = array.ravel()
                if values.size == 0:
                    continue
                for value in (float(values.min()), float(values.max()), float(values.mean())):
                    if value == value and abs(value) != float("inf"):
                        out.append(value)
    except Exception:
        return


def _load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _dataset_refs(metrics: object) -> Tuple[List[str], List[str]]:
    """Declared primary/supporting dataset paths for one door's metrics.json."""
    primary: List[str] = []
    supporting: List[str] = []
    if not isinstance(metrics, dict):
        return primary, supporting
    meta = metrics.get("meta")
    if isinstance(meta, dict):
        if isinstance(meta.get("primary_dataset"), str):
            primary.append(meta["primary_dataset"])
        if isinstance(meta.get("supporting_dataset"), str):
            supporting.append(meta["supporting_dataset"])
    dataset = metrics.get("dataset")
    if isinstance(dataset, dict) and isinstance(dataset.get("path"), str):
        primary.append(dataset["path"])
    return primary, supporting


def _number_candidates(door: Path, root: Path, readme_text: str) -> Tuple[List[float], List[float], List[float], bool]:
    """Context-scoped values a README may cite for this door.

    Live sources are the door's own metrics.json, live companion artifacts,
    dataset metadata for its declared datasets, and prevalence/rate scalars of
    sibling doors named in the README. Offline-demo artifacts are returned
    separately and only used for offline-labelled text.
    Raw NPZ arrays are represented only by per-array min/max/mean.
    """
    metrics_path = door / "results" / "metrics.json"
    metrics = _load_json(metrics_path)
    candidates: List[float] = []
    offline_candidates: List[float] = []
    _collect_numbers(metrics, candidates)
    has_offline = False
    results_dir = door / "results"
    if results_dir.is_dir():
        for path in sorted(results_dir.iterdir()):
            if path.name == "metrics.json":
                continue
            is_offline_file = "offline" in path.name
            if path.suffix == ".json":
                if path.name == "metrics_offline_demo.json":
                    has_offline = True
                target = offline_candidates if is_offline_file else candidates
                _collect_json_numbers(path, target)
            elif path.suffix == ".npz":
                target = offline_candidates if is_offline_file else candidates
                _collect_npz_summary(path, target)

    primary, supporting = _dataset_refs(metrics)
    manifest_datasets: List[dict] = []
    manifest = _load_json(root / "shared" / "datasets" / "MANIFEST.json")
    if isinstance(manifest, dict) and isinstance(manifest.get("datasets"), list):
        manifest_datasets = [ds for ds in manifest["datasets"] if isinstance(ds, dict)]

    size_mib: List[float] = []
    readme_lower = readme_text.lower()
    declared_refs = set(primary + supporting)
    for ds in manifest_datasets:
        file_name = ds.get("file")
        dataset_id = ds.get("id")
        owned = ds.get("door") == door.name
        referenced = (isinstance(file_name, str) and file_name in readme_text) or (
            isinstance(dataset_id, str) and dataset_id in readme_text
        )
        if not (owned or referenced or any(str(ref).endswith(str(file_name)) for ref in declared_refs if file_name)):
            continue
        for key in ("rows", "feature_count"):
            value = ds.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                candidates.append(float(value))
        target = ds.get("target")
        if isinstance(target, dict) and isinstance(target.get("positive_rate"), (int, float)):
            candidates.append(float(target["positive_rate"]))
        split = ds.get("split")
        counts = split.get("counts") if isinstance(split, dict) else None
        if isinstance(counts, dict):
            for value in counts.values():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    candidates.append(float(value))
        if isinstance(file_name, str):
            parquet = root / "shared" / "datasets" / file_name
            if parquet.is_file():
                size_mib.append(parquet.stat().st_size / (1024.0 * 1024.0))

    for ref in declared_refs:
        path = Path(ref)
        if not path.is_absolute():
            path = root / path
        if path.is_file():
            size_mib.append(path.stat().st_size / (1024.0 * 1024.0))

    for other in sorted(root.glob("door-*/results/metrics.json")):
        if other.resolve() == metrics_path.resolve():
            continue
        other_door = other.parents[1].name
        short = other_door.split("-")[1] if "-" in other_door else other_door
        named = other_door in readme_lower or bool(
            re.search(r"\bdoor[\s_-]*%s\b" % re.escape(short), readme_lower)
        )
        if named:
            _collect_sibling_numbers(_load_json(other), candidates)
    return candidates, offline_candidates, sorted(set(size_mib)), has_offline


def _matches(value: float, decimals: int, candidates: Sequence[float]) -> bool:
    """True when ``value`` equals a candidate rounded to ``decimals``.

    Accepts round-half-even, round-half-up and 4-decimal half-step rounding of
    the candidate (README tables print 4 decimals, a few print 3 or 6).
    """
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for cand in candidates:
        if abs(round(cand, decimals) - value) <= tol:
            return True
        if abs(round(cand + 1e-12, decimals) - value) <= tol:
            return True
    # 3-decimal README cells may be rounded from the 4-decimal printed value.
    if decimals < 4:
        for cand in candidates:
            r4 = round(cand, 4)
            if abs(round(r4, decimals) - value) <= tol:
                return True
    return False


def _split_row(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _pct_expected(value: float, decimals: int, candidates: Sequence[float]) -> bool:
    # A percentage cell "23.9%" with one decimal has decimals=1 for the
    # percentage value; the underlying metric is 0.239 -> x100 -> 23.9.
    return _matches(value, decimals, [c * 100.0 for c in candidates])


def _skip_cell(cell: str, header: Sequence[str], col: int) -> bool:
    """Cells that are not metric values (locations, identifiers, timestamps)."""
    plain = cell.replace("**", "").strip()
    if plain in ("—", "-", "", "n/a", "N/A"):
        return True
    h = header[col] if col < len(header) else ""
    h_low = h.lower()
    # Location / size / half-life columns describe files, seeds or dates.
    if "latency" in h_low or "size" in h_low or "half-life" in h_low:
        return True
    # Composite cells ("TabPFN-4 (20, 10)") are not single metrics.
    if _NODEPS_RE.search(plain):
        return True
    return False


def _is_derived(value: float, decimals: int, candidates: Sequence[float]) -> bool:
    """True when ``value`` is a difference of two metric values."""
    if not candidates:
        return False
    # Differences of two rounded operands can differ by one unit in the last
    # place from the exact difference (e.g. 0.8234 - 0.6613 = 0.1621).
    tol = 10 ** (-decimals) + 1e-6
    ordered = sorted(set(candidates))
    for a in ordered:
        target = a - value
        pos = bisect_left(ordered, target - tol)
        if pos < len(ordered) and abs(ordered[pos] - target) <= tol:
            return True
    return False


_DELTA_CONTEXT_RE = re.compile(r"\b(?:delta|differences?|differs?|gap|margin|gains?|edge|by)\b", re.I)


def _derived_context(num: str, context: str, position: int) -> bool:
    """Only signed values or explicit delta/gap prose may be derived differences."""
    if num[:1] in "+−-±":
        return True
    window = context[max(0, position - 90):position + len(num) + 90]
    return bool(_DELTA_CONTEXT_RE.search(window))


def _offline_value_context(line: str, start: int) -> bool:
    """True when the number is explicitly labelled as an offline surrogate/demo value.

    Accepts a parenthetical label like ``... surrogate (0.4082)`` or a label
    earlier in the same sentence (sentence boundary prevents a later live value
    on the same line from inheriting the exemption).
    """
    before = line[:start]
    open_pos = before.rfind("(")
    if open_pos != -1 and ")" not in before[open_pos:]:
        return bool(_OFFLINE_LABEL_RE.search(before[max(0, open_pos - 160):open_pos]))
    boundary = max(before.rfind(". "), before.rfind("; "), before.rfind("? "), before.rfind("! "))
    sentence_prefix = before[boundary + 2:] if boundary != -1 else before
    return bool(_OFFLINE_LABEL_RE.search(sentence_prefix))


def check_readme_numbers(door: Path, root: Optional[Path] = None) -> List[str]:
    readme = _readme_path(door)
    metrics_path = door / "results" / "metrics.json"
    if not readme.is_file() or not metrics_path.is_file():
        return []
    root = Path(root) if root is not None else door.parent
    readme_text = readme.read_text(encoding="utf-8")
    doc = Doc(readme_text)
    try:
        json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # pragma: no cover - defensive
        return [f"results/metrics.json is not valid JSON: {exc}"]
    candidates, offline_candidates, size_candidates, has_offline = _number_candidates(
        door.resolve(), root.resolve(), readme_text
    )

    issues: List[str] = []
    in_table = False
    header: List[str] = []
    for idx, line in enumerate(doc.lines):
        if doc.in_fence[idx]:
            continue
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            if _TABLE_SEP_RE.match(stripped):
                continue
            if not in_table:
                header = _split_row(stripped)
                in_table = True
                continue
            cells = _split_row(stripped)
            row_label = cells[0].replace("**", "").strip().lower() if cells else ""
            heading_text = doc.heading[idx] if idx < len(doc.heading) else ""
            table_offline = has_offline and bool(_OFFLINE_LABEL_RE.search(heading_text))
            table_pool = candidates + offline_candidates if table_offline else candidates
            for col, cell in enumerate(cells):
                for m in _NUM_RE.finditer(cell):
                    num = m.group(0)
                    is_pct = m.group(1) == "%"
                    raw = num.rstrip("%")
                    decimals = len(raw.replace("−", "-").replace("+", "").split(".")[1])
                    value = float(raw.replace("−", "-").replace("+", ""))
                    if _skip_cell(cell, header, col):
                        continue
                    if "size" in row_label and re.search(r"\bMB\b", cell):
                        if _matches(value, decimals, size_candidates):
                            continue
                        issues.append(
                            f"line {idx + 1}: README table value {num} does not match a dataset "
                            f"file size in MiB (column '{header[col] if col < len(header) else col}')"
                        )
                        continue
                    if is_pct and _pct_expected(value, decimals, table_pool):
                        continue
                    if not is_pct and _matches(value, decimals, table_pool):
                        continue
                    column = header[col] if col < len(header) else ""
                    context = row_label + " " + column + " " + cell
                    pos = context.find(num)
                    if not is_pct and _derived_context(num, context, max(pos, 0)) and _is_derived(value, decimals, table_pool):
                        continue
                    issues.append(
                        f"line {idx + 1}: README table value {num} not found in metrics.json "
                        f"(column '{column or col}')"
                    )
            continue
        in_table = False
        # Prose outside tables: only 3+ decimal tokens that are not quoted
        # identifiers or embedded in a sentence already flagged are checked.
        if not _NUM_RE.search(stripped):
            continue
        prev_line = doc.lines[idx - 1] if idx > 0 and not doc.in_fence[idx - 1] else ""
        combined = prev_line + " " + line
        offset = len(prev_line) + 1
        heading_text = doc.heading[idx] if idx < len(doc.heading) else ""
        paragraph: List[str] = []
        walk = idx - 1
        while walk >= 0 and len(paragraph) < 6:
            prev = doc.lines[walk]
            if doc.in_fence[walk] or not prev.strip() or prev.lstrip().startswith(("|", "#")):
                break
            paragraph.insert(0, prev)
            walk -= 1
        para_text = " ".join(paragraph)
        line_offline = has_offline and bool(
            _OFFLINE_LABEL_RE.search(para_text + " " + line + " " + heading_text)
        )
        line_pool = candidates + offline_candidates if line_offline else candidates
        for m in _NUM_RE.finditer(line):
            num = m.group(0)
            raw = num.rstrip("%")
            decimals = len(raw.replace("−", "-").replace("+", "").split(".")[1])
            value = float(raw.replace("−", "-").replace("+", ""))
            # Skip tokens inside inline code that look like paths/versions.
            before = line[:m.start()]
            if before.count("`") % 2 == 1 and line[m.end():].find("`") != -1:
                continue
            if _NODEPS_RE.search(line[max(0, m.start() - 3):m.end() + 3]):
                continue
            if _matches(value, decimals, line_pool):
                continue
            if _derived_context(num, combined, offset + m.start()) and _is_derived(value, decimals, line_pool):
                continue
            # An explicitly labelled offline-demo surrogate value is not in
            # live metrics.json; only check it when offline artifacts exist.
            if not has_offline and _offline_value_context(line, m.start()):
                continue
            issues.append(f"line {idx + 1}: README prose value {num} not found in metrics.json")
    return issues


# --------------------------------------------------------------------------- #
# 4. Current test counts
# --------------------------------------------------------------------------- #
_TEST_COUNT_PATTERNS = (
    re.compile(r"(\d+)\s+tests?\s+(?:pass(?:ing)?|passes)\b", re.I),
    re.compile(r"`?pytest`?\s+(\d+)\s+passed\b", re.I),
    re.compile(r"(\d+)\s+unit\s+tests?\b", re.I),
)


def collect_test_count(door: Path, root: Path) -> Optional[int]:
    """Number of tests pytest collects for the door's tests/ directory."""
    tests = door / "tests"
    if not tests.is_dir():
        return None
    env = dict(os.environ)
    env.pop("TABPFN_API_KEY", None)
    env.pop("TABPFN_TOKEN", None)
    env["PYTEST_ADDOPTS"] = ""
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(tests)]
    try:
        proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = proc.stdout + "\n" + proc.stderr
    m = re.search(r"(\d+)\s+tests?\s+collected", out)
    if m:
        return int(m.group(1))
    m = re.search(r"no tests ran", out, re.I)
    if m:
        return 0
    m = re.search(r"collected\s+(\d+)\s+items?", out)
    return int(m.group(1)) if m else None


def readme_test_claims(door: Path) -> List[Tuple[int, int, str]]:
    """(line number, claimed count, line text) for test-count claims."""
    readme = _readme_path(door)
    if not readme.is_file():
        return []
    doc = Doc(readme.read_text(encoding="utf-8"))
    claims: List[Tuple[int, int, str]] = []
    for lineno, line in doc.body_lines():
        for pattern in _TEST_COUNT_PATTERNS:
            for m in pattern.finditer(line):
                claims.append((lineno, int(m.group(1)), line.strip()))
    return claims


def check_test_counts(door: Path, root: Path, run: bool = True) -> List[str]:
    claims = readme_test_claims(door)
    if not claims:
        return []
    if not run:
        return []
    actual = collect_test_count(door, root)
    if actual is None:
        return ["could not collect tests for tests/ (pytest --collect-only failed)"]
    issues: List[str] = []
    for lineno, claimed, text in claims:
        if claimed != actual:
            issues.append(
                f"line {lineno}: README claims {claimed} tests but pytest collects {actual} "
                f"({text[:90]})"
            )
    return issues


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def check_door(door: Path, root: Path, run_tests: bool = True) -> Dict[str, List[str]]:
    """Run every check for one door; returns {section: [issues]}."""
    return {
        "mandatory": check_mandatory(door),
        "links": check_links(door, root),
        "readme-numbers": check_readme_numbers(door, root),
        "test-counts": check_test_counts(door, root, run=run_tests),
    }


def run_scan(root: Path, only_door: Optional[str] = None, run_tests: bool = True,
             verbose: bool = True) -> int:
    doors = door_dirs(root)
    if only_door:
        doors = [d for d in doors if d.name == only_door]
    if not doors:
        print(f"submission check: no door-* directories found under {root}")
        return EXIT_FINDINGS
    total = 0
    for door in doors:
        results = check_door(door, root, run_tests=run_tests)
        findings = sum(len(v) for v in results.values())
        total += findings
        if verbose:
            status = "OK" if findings == 0 else f"{findings} finding(s)"
            print(f"{door.name}: {status}")
            for section, issues in results.items():
                for issue in issues:
                    print(f"  [{section}] {issue}")
    if verbose:
        print(f"\nsubmission check: {len(doors)} door(s), {total} finding(s)")
    return EXIT_OK if total == 0 else EXIT_FINDINGS


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="repository root (default: cwd)")
    parser.add_argument("--door", default=None, help="check only this door directory name")
    parser.add_argument("--no-tests", action="store_true", help="skip pytest collection")
    parser.add_argument("--quiet", action="store_true", help="print only the final summary")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    return run_scan(root, only_door=args.door, run_tests=not args.no_tests, verbose=not args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
