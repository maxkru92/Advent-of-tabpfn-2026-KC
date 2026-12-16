"""Regression tests for shared/security_scan.py local secret-file handling."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

SCANNER_PATH = Path(__file__).resolve().parents[1] / "shared" / "security_scan.py"
_SPEC = importlib.util.spec_from_file_location("kc_security_scan", SCANNER_PATH)
scanner = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(scanner)

KEY_NAME = "TABPFN_" + "API_" + "KEY"
OPAQUE_VALUE = "opaque1234567890"


def test_all_walk_skips_local_env_but_keeps_env_example(tmp_path):
    (tmp_path / ".env").write_text(KEY_NAME + "=" + OPAQUE_VALUE + "\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text(KEY_NAME + "=your_key_here\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")

    names = {path.name for path in scanner._walk_candidate_files(tmp_path)}
    assert ".env" not in names
    assert ".env.example" in names
    assert "README.md" in names


def test_explicit_candidate_env_is_scanned(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(KEY_NAME + "=" + OPAQUE_VALUE + "\n", encoding="utf-8")

    scanned, findings = scanner.scan_paths(tmp_path, [env_file])
    assert scanned == [".env"]
    assert len(findings) == 1
    assert findings[0][2].startswith("secret-assignment:")


def test_force_added_env_is_caught_in_git_mode(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text(KEY_NAME + "=" + OPAQUE_VALUE + "\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-f", ".env", "README.md"], cwd=repo, check=True)

    assert scanner.run_scan(repo, scan_all=False, quiet=True) == scanner.EXIT_FINDINGS
