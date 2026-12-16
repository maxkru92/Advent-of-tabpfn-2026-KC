"""Deterministic glue-code line counter for the Door 15 relational benchmark.

"Lines of Glue Code" = token-bearing physical source lines, excluding blank
lines, comment-only lines and indentation-only tokens. Docstrings count as
code because they carry contract text; this rule is applied identically to
every arm so the comparison stays fair.
"""
from __future__ import annotations

import io
import tokenize
from pathlib import Path
from typing import Union

_IGNORED_TOKENS = {
    tokenize.ENCODING,
    tokenize.ENDMARKER,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.COMMENT,
}


def count_glue_loc_source(source: str) -> int:
    """Count token-bearing physical lines in a Python source string."""
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in _IGNORED_TOKENS:
            continue
        lines.add(token.start[0])
    return len(lines)


def count_glue_loc(path: Union[str, Path]) -> int:
    """Count token-bearing physical lines in a Python file."""
    source = Path(path).read_text(encoding="utf-8")
    return count_glue_loc_source(source)
