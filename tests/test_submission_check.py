"""Tests for the submission consistency checker (mandatory files, links, numbers, test counts)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared import submission_check as sc


def _make_door(root: Path, name: str = "door-01-test", *, upcoming: bool = False) -> Path:
    door = root / name
    for directory in ("src", "tests", "data", "results"):
        (door / directory).mkdir(parents=True, exist_ok=True)
    status = "Upcoming" if upcoming else "Ready"
    (door / "README.md").write_text(
        f"# Door\n\n| | |\n| --- | --- |\n| **Status** | {status} |\n", encoding="utf-8"
    )
    (door / "VIDEO_SCRIPT.md").write_text("# Script\n", encoding="utf-8")
    (door / "pyproject.toml").write_text("[project]\nname = 'test'\n", encoding="utf-8")
    if not upcoming:
        (door / "results" / "metrics.json").write_text('{"pr_auc": 0.422279, "brier": 0.167159}', encoding="utf-8")
    return door


def test_mandatory_files_and_upcoming_metrics_exemption(tmp_path):
    live = _make_door(tmp_path, "door-01-live")
    assert sc.check_mandatory(live) == []
    (live / "results" / "metrics.json").unlink()
    assert sc.check_mandatory(live) == ["missing results/metrics.json (live submission)"]

    upcoming = _make_door(tmp_path, "door-22-upcoming", upcoming=True)
    assert sc.check_mandatory(upcoming) == []
    (upcoming / "VIDEO_SCRIPT.md").unlink()
    (upcoming / "data").rmdir()
    issues = sc.check_mandatory(upcoming)
    assert "missing mandatory file: VIDEO_SCRIPT.md" in issues
    assert "missing mandatory directory: data/" in issues


def test_links_ignore_bare_filenames_but_catch_real_paths(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("outside\n", encoding="utf-8")
    (root / "shared").mkdir()
    (root / "shared" / "tool.py").write_text("# tool\n", encoding="utf-8")
    door = _make_door(root)
    (door / "src" / "present.py").write_text("# present\n", encoding="utf-8")
    (door / "README.md").write_text(
        "# Door\n\n"
        "[ok](src/present.py) [web](https://example.com) [frag](#section)\n\n"
        "Use `metrics.json`, `.html` and `record_demo_video.py` as shorthand.\n"
        "Paths: `src/present.py`, `../shared/tool.py`, `shared/tool.py`.\n"
        "Missing path: `src/missing.py` and [broken](results/missing.png).\n"
        "[escape](../../outside.txt)\n",
        encoding="utf-8",
    )
    issues = sc.check_links(door, root)
    assert any("missing path: `src/missing.py`" in item for item in issues)
    assert any("broken link: results/missing.png" in item for item in issues)
    assert any("link escapes repo root: ../../outside.txt" in item for item in issues)
    assert not any("metrics.json" in item or ".html" in item for item in issues)
    assert not any("present.py" in item and "missing" not in item for item in issues)


def test_readme_numbers_tables_deltas_size_and_offline_rule(tmp_path):
    root = tmp_path
    shared = root / "shared" / "datasets"
    shared.mkdir(parents=True)
    (shared / "door01_test.parquet").write_bytes(b"x" * 1_048_576)  # exactly 1.0 MiB
    door = _make_door(root)
    (door / "results" / "metrics.json").write_text(
        json.dumps(
            {
                "meta": {"primary_dataset": "shared/datasets/door01_test.parquet"},
                "pr_auc": 0.422279,
                "pr_auc_baseline": 0.417389,
                "positive_rate": 0.253842,
            }
        ),
        encoding="utf-8",
    )
    (door / "README.md").write_text(
        "# Door\n\n"
        "| Property | Value |\n"
        "| --- | --- |\n"
        "| Size | 1.000 MB (Parquet, zstd) |\n"
        "| PR-AUC | 0.4223 |\n"
        "| Delta | +0.0049 |\n\n"
        "Gap is +0.0049 and positive rate is 0.254.\n"
        "Offline auto-join surrogate (0.4082).\n",
        encoding="utf-8",
    )
    assert sc.check_readme_numbers(door, root) == []

    (door / "README.md").write_text(
        "# Door\n\n| Property | Value |\n| --- | --- |\n| Size | 2.000 MB |\n| PR-AUC | 0.4999 |\n\n"
        "Wrong live value 0.4999.\n",
        encoding="utf-8",
    )
    issues = sc.check_readme_numbers(door, root)
    assert any("2.000" in item and "dataset file size" in item for item in issues)
    assert sum("0.4999" in item for item in issues) == 2


def test_readme_numbers_use_committed_offline_artifact(tmp_path):
    root = tmp_path
    door = _make_door(root)
    (door / "results" / "metrics.json").write_text('{"pr_auc": 0.422279}', encoding="utf-8")
    (door / "README.md").write_text(
        "# Door\n\nOffline-demo surrogate test Brier 0.3180.\n", encoding="utf-8"
    )
    assert sc.check_readme_numbers(door, root) == []
    (door / "results" / "metrics_offline_demo.json").write_text(
        '{"test": {"brier_hybrid": 0.317988}}', encoding="utf-8"
    )
    assert sc.check_readme_numbers(door, root) == []
    (door / "README.md").write_text(
        "# Door\n\nOffline-demo surrogate test Brier 0.3180; live PR-AUC 0.4999.\n",
        encoding="utf-8",
    )
    issues = sc.check_readme_numbers(door, root)
    assert any("0.4999" in item for item in issues)
    assert not any("0.3180" in item for item in issues)
    (door / "README.md").write_text(
        "# Door\n\nOffline-demo surrogate test Brier 0.9999.\n", encoding="utf-8"
    )
    assert any("0.9999" in item for item in sc.check_readme_numbers(door, root))


def test_readme_numbers_reject_invented_values_and_other_dataset_size(tmp_path):
    root = tmp_path
    (root / "shared" / "datasets").mkdir(parents=True)
    (root / "shared" / "datasets" / "door01_test.parquet").write_bytes(b"x" * 1_048_576)
    (root / "shared" / "datasets" / "door15_other.parquet").write_bytes(b"x" * 574_487)
    door = _make_door(root)
    (door / "results" / "metrics.json").write_text(
        json.dumps({
            "meta": {"primary_dataset": "shared/datasets/door01_test.parquet"},
            "pr_auc": 0.422279,
            "brier": 0.167159,
        }),
        encoding="utf-8",
    )
    (door / "README.md").write_text(
        "# Door\n\n| Property | Value |\n| --- | --- |\n| Size | 0.548 MB |\n"
        "Wrong prose 0.999 and 0.1234 and 0.777777.\n"
        "Live PR-AUC 0.4999.\n",
        encoding="utf-8",
    )
    issues = sc.check_readme_numbers(door, root)
    assert any("0.548" in item and "dataset file size" in item for item in issues)
    for invented in ("0.999", "0.1234", "0.777777", "0.4999"):
        assert any(invented in item for item in issues), invented
    assert not any("0.4223" in item for item in issues)


def test_readme_derived_difference_requires_delta_context(tmp_path):
    root = tmp_path
    door = _make_door(root)
    (door / "results" / "metrics.json").write_text(
        json.dumps({"pr_auc": 0.422279, "pr_auc_baseline": 0.417389}), encoding="utf-8"
    )
    (door / "README.md").write_text(
        "# Door\n\nThe gap is 0.0049.\n", encoding="utf-8"
    )
    assert sc.check_readme_numbers(door, root) == []
    (door / "README.md").write_text("# Door\n\nPlain 0.0049.\n", encoding="utf-8")
    assert any("0.0049" in item for item in sc.check_readme_numbers(door, root))


def test_test_count_claims_and_collection_check(tmp_path, monkeypatch):
    root = tmp_path
    door = _make_door(root)
    (door / "README.md").write_text(
        "# Door\n\nStatus: 32 tests passing, security scan 0 findings.\n"
        "- [x] `pytest` 32 passed\n", encoding="utf-8"
    )
    claims = sc.readme_test_claims(door)
    assert [count for _, count, _ in claims] == [32, 32]

    monkeypatch.setattr(sc, "collect_test_count", lambda d, r: 32)
    assert sc.check_test_counts(door, root) == []
    assert sc.check_test_counts(door, root, run=False) == []

    monkeypatch.setattr(sc, "collect_test_count", lambda d, r: 31)
    issues = sc.check_test_counts(door, root)
    assert len(issues) == 2 and all("claims 32 tests but pytest collects 31" in item for item in issues)


def test_scan_driver_quiet_and_exit_codes(tmp_path, capsys):
    root = tmp_path
    _make_door(root, "door-22-upcoming", upcoming=True)
    assert sc.run_scan(root, run_tests=False) == sc.EXIT_OK
    assert "1 door(s), 0 finding(s)" in capsys.readouterr().out

    door = _make_door(root, "door-03-live")
    (door / "README.md").write_text("# Door\n\n| | |\n| --- | --- |\n| **Status** | Upcoming |\n", encoding="utf-8")
    assert sc.run_scan(root, only_door="door-03-live", run_tests=False, verbose=False) == sc.EXIT_OK

    (door / "README.md").write_text(
        "# Door\n\n| Property | Value |\n| --- | --- |\n| PR-AUC | 0.9999 |\n", encoding="utf-8"
    )
    assert sc.run_scan(root, only_door="door-03-live", run_tests=False, verbose=False) == sc.EXIT_FINDINGS


def test_repository_submission_check_is_clean_without_test_collection():
    assert sc.run_scan(REPO_ROOT, run_tests=False, verbose=False) == sc.EXIT_OK


def test_repository_submission_check_including_test_counts():
    assert sc.run_scan(REPO_ROOT, run_tests=True, verbose=False) == sc.EXIT_OK
