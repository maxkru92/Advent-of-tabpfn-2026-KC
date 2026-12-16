#!/usr/bin/env python3
"""Pre-commit zero-leakage security scan for the Advent-of-TabPFN-2026-KC repo.

Regex-based gate that blocks real credentials before they reach a commit:

* API keys and named secrets (LSE_KEY, LSE_API_KEY, TASTYTRADE_*, BOT_TOKEN_*,
  KC_DATA_API_KEY, *_API_KEY, *_SECRET, *_TOKEN, *_PASSWORD, ...)
* OAuth / bearer tokens, JWTs, PEM private keys, URL credentials
* Known token shapes (GitHub, OpenAI/Anthropic-style sk- keys, Slack, AWS,
  Google API, Telegram bot tokens, Cloudflare tokens)
* Internal / private IPv4 addresses and the banned infrastructure subnet
* Files larger than 85 MB (raw caches must stay local under data/raw_*)

Usage:
    python3 shared/security_scan.py                 # scan what would be committed
    python3 shared/security_scan.py --all           # scan the working tree (skips local .env, .venv, chat attachments)
    python3 shared/security_scan.py --root /path    # scan another directory
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_FINDINGS = 1
MAX_FILE_BYTES = 85 * 1024 * 1024

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    ".freebuff",
    ".cloud-attachments",
    ".secrets",
    ".idea",
    ".vscode",
}


def _is_local_secret_file(path: Path) -> bool:
    """Local secret files are gitignored and never scanned (except the example)."""
    name = path.name
    if name == ".env.example":
        return False
    return name == ".env" or name.startswith(".env.")

BINARY_SUFFIXES = {
    ".parquet",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".tgz",
    ".tar",
    ".whl",
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".duckdb",
    ".db",
    ".sqlite",
    ".woff",
    ".woff2",
    ".ttf",
    ".mp4",
    ".mov",
    ".npy",
    ".npz",
}

CODE_SUFFIXES = {".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".rb", ".sh", ".zsh"}

# Values that are obviously placeholders, variable references or empty.
_PLACEHOLDER_RX = re.compile(
    r"^(?:|your[_-].*|.*[_-]here|changeme|change[_-]?me|example|placeholder|todo|tbd|none|null|nil|"
    r"xxx+|dummy|test|replace[_-]?me|insert[_-].*|\.\.\.|<[^>]*>|\$\{.*\}|\$[A-Z_][A-Z0-9_]*)$",
    re.IGNORECASE,
)

_ALLOWED_REFERENCE_PREFIXES = (
    "os.environ",
    "os.getenv",
    "environ.get",
    "getenv(",
    "process.env",
    "env::var",
    "env(",
    "secretstr(",
    "field(",
    "self.",
    "cls.",
    "args.",
    "config.",
    "settings.",
    "env.",
    "payload[",
    "record[",
    "data[",
    "params[",
    "request.",
)

_SECRET_NAME = (
    r"(?:LSE_KEY|LSE_API_KEY|LSE_SECRET|TASTYTRADE_[A-Z0-9_]+|BOT_TOKEN(?:_[A-Z0-9_]+)?|TELEGRAM_BOT_TOKEN|"
    r"KC_DATA_API_KEY|PASSWORD|PASSWD|PASSCODE|API_KEY|API_SECRET|SECRET_KEY|ACCESS_TOKEN|REFRESH_TOKEN|"
    r"AUTH_TOKEN|CLIENT_SECRET|PRIVATE_KEY|BOT_TOKEN|TOKEN|SECRET|"
    r"[A-Z][A-Z0-9_]*(?:API_KEY|API_SECRET|SECRET_KEY|ACCESS_TOKEN|REFRESH_TOKEN|"
    r"AUTH_TOKEN|CLIENT_SECRET|PRIVATE_KEY|PASSWORD|PASSWD|PASSCODE))"
)

_ASSIGN_RX = re.compile(
    r"(?i)(?P<q>[\"']?)\b(?P<name>" + _SECRET_NAME + r")\b(?P=q)\s*[:=]\s*(?P<value>[^\n#]+)"
)

_LINE_RULES: List[Tuple[str, re.Pattern]] = [
    ("private-key-block", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("sk-api-key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("telegram-bot-token", re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("cloudflare-token", re.compile(r"\bcf[a-z]{2}_[A-Za-z0-9_-]{20,}\b")),
    ("bearer-token", re.compile(r"(?i)\b(?:Authorization\b\s*[:=]\s*[\"']?)?Bearer\s+[A-Za-z0-9._~+/-]{25,}={0,2}\b")),
    ("stripe-key", re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b")),
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@")),
    (
        "private-ipv4",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "banned-infra-ip",
        # Built from parts so this scanner source never contains the literal IP.
        re.compile(r"\b" + r"\.".join(("152", "70", "8")) + r"\.\d{1,3}\b"),
    ),
]


def _mask(value: str) -> str:
    """Never echo a full secret back to logs."""
    clean = value.strip().strip("\"'")
    if len(clean) <= 4:
        return "****"
    return clean[:3] + "***" + "(%d chars)" % len(clean)


def _is_placeholder(raw_value: str) -> bool:
    value = raw_value.strip().strip("\"'").strip()
    if not value:
        return True
    if _PLACEHOLDER_RX.match(value):
        return True
    lowered = value.lower()
    return any(lowered.startswith(prefix) for prefix in _ALLOWED_REFERENCE_PREFIXES)


def _check_assignment(line: str, suffix: str) -> Optional[Tuple[str, str]]:
    """Check ``SECRET_NAME = value`` style assignments; return (rule, masked) or None."""
    for match in _ASSIGN_RX.finditer(line):
        name = match.group("name")
        raw_value = match.group("value").strip()
        if _is_placeholder(raw_value):
            continue
        # A bare identifier in code files is usually a variable reference. Shell
        # uses plain words as literals (variable refs need `$`), so the exemption
        # never applies there; in other code files an identifier with a long
        # digit run looks like an opaque literal, not a variable name.
        if (
            suffix in CODE_SUFFIXES
            and suffix not in (".sh", ".zsh")
            and re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", raw_value)
            and not re.search(r"\d{4,}", raw_value)
        ):
            continue
        return ("secret-assignment:%s" % name, _mask(raw_value))
    return None


def scan_text(text: str, suffix: str) -> List[Tuple[int, str, str]]:
    """Return findings as (line_number, rule_id, masked_value)."""
    findings: List[Tuple[int, str, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        assignment = _check_assignment(line, suffix)
        if assignment is not None:
            findings.append((line_number, assignment[0], assignment[1]))
        for rule_id, pattern in _LINE_RULES:
            for match in pattern.finditer(line):
                findings.append((line_number, rule_id, _mask(match.group(0))))
                break  # one hit per rule per line is enough
    return findings


def _git_candidate_files(root: Path) -> Optional[List[Path]]:
    """Files that would be committed: tracked + untracked non-ignored (via git)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    candidates: List[Path] = []
    seen = set()
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        relative = raw.decode("utf-8", errors="replace")
        if relative in seen:
            continue
        seen.add(relative)
        path = root / relative
        if path.is_file() and not path.is_symlink():
            candidates.append(path)
    return sorted(candidates)


def _walk_candidate_files(root: Path) -> List[Path]:
    """Fallback walker when the folder is not a git repository or --all is used."""
    candidates: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if _is_local_secret_file(path):
                continue
            if path.is_file() and not path.is_symlink():
                candidates.append(path)
    return candidates


def _is_binary(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as handle:
            sample = handle.read(4096)
    except OSError:
        return True
    return b"\0" in sample


def scan_paths(root: Path, files: Sequence[Path]) -> Tuple[List[str], List[Tuple[str, int, str, str]]]:
    """Scan candidate files; returns (scanned_files, findings)."""
    findings: List[Tuple[str, int, str, str]] = []
    scanned: List[str] = []
    for path in files:
        # Candidate lists from git are authoritative: a force-added .env must be
        # scanned. Only the --all tree walker skips gitignored local secret files.
        relative = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > MAX_FILE_BYTES:
            findings.append((relative, 0, "large-file>85MB", "%d bytes" % size))
            scanned.append(relative)
            continue
        if _is_binary(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned.append(relative)
        for line_number, rule_id, masked in scan_text(text, path.suffix.lower()):
            findings.append((relative, line_number, rule_id, masked))
    return scanned, findings


def run_scan(root: Path, scan_all: bool = False, quiet: bool = False) -> int:
    root = root.resolve()
    if scan_all:
        files = _walk_candidate_files(root)
    else:
        git_files = _git_candidate_files(root)
        files = git_files if git_files is not None else _walk_candidate_files(root)
    scanned, findings = scan_paths(root, files)
    if findings:
        for relative, line_number, rule_id, masked in findings:
            location = "%s:%d" % (relative, line_number) if line_number else relative
            print("[security_scan] FINDING %s  rule=%s  value=%s" % (location, rule_id, masked))
        print("[security_scan] FAIL — %d finding(s) in %d scanned file(s)" % (len(findings), len(scanned)))
        return EXIT_FINDINGS
    if not quiet:
        print("[security_scan] scanned %d file(s) under %s" % (len(scanned), root.name))
        print("[security_scan] OK — 0 findings")
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Regex security scan: blocks secrets, tokens, internal IPs and files > 85 MB.")
    parser.add_argument("--root", default=None, help="Repository root to scan (default: parent of this script's folder).")
    parser.add_argument("--all", action="store_true", help="Walk all non-ignored folders instead of git candidate files.")
    parser.add_argument("--quiet", action="store_true", help="Only print failures and the final status.")
    args = parser.parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    root = Path(args.root).resolve() if args.root else script_dir.parent
    return run_scan(root, scan_all=args.all, quiet=args.quiet)


if __name__ == "__main__":
    sys.exit(main())
