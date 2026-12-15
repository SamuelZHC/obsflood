"""Planted source trees verify the public export boundary, without real datasets."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import export_public as export


def put(root, name, value="public text\n"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
    return path


@pytest.fixture
def repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("README.md", "README_ZH.md", "LICENSE", "CITATION.cff", "pyproject.toml", "environment.yml", ".gitignore",
                 ".gitattributes", "requirements.txt", "requirements-fetch.txt", "requirements-review.txt", "obsflood/core.py",
                 "obsflood/data/dataset.py", "tests/test_core.py", "configs/local_paths.example.yaml",
                 "configs/datasets/gf_floodnet_events.csv", ".github/workflows/tests.yml",
                 "docs/REPRODUCIBILITY.md", "tools/check.sh"):
        put(repo, name)
    for name in ("private_notes.md", "paper.pdf", "data/raw.txt", "legacy/old.py", "runs/result.json",
                 ".git/config", "configs/local_paths.yaml", "docs/private/notes.md", "docs/logs/run.txt",
                 "tests/__pycache__/test.py", "obsflood/cache.npz", "docs/paper.pdf", "tools/run.log",
                 "configs/datasets/private.csv", "configs/datasets/private.py", "docs/other.csv",
                 ".github/workflows/private.yml", ".github/private.md"):
        put(repo, name, "not public\n")
    return repo


def test_allowlist_does_not_even_traverse_private_roots(repository, monkeypatch):
    original = os.scandir
    denied = [repository / d for d in ("legacy", "runs", "data", ".git")]
    def guarded(path):
        resolved = Path(path).resolve()
        assert not any(resolved == p or resolved.is_relative_to(p) for p in denied)
        return original(path)
    monkeypatch.setattr(export.os, "scandir", guarded)
    plan = export.build_plan(repository)
    names = {f.path for f in plan.files}
    assert names == {
        "README.md", "README_ZH.md", "LICENSE", "CITATION.cff", "pyproject.toml", "environment.yml", ".gitignore", ".gitattributes",
        "requirements.txt", "requirements-fetch.txt", "requirements-review.txt", "obsflood/core.py", "obsflood/data/dataset.py", "tests/test_core.py",
        "configs/local_paths.example.yaml", "configs/datasets/gf_floodnet_events.csv", ".github/workflows/tests.yml",
        "docs/REPRODUCIBILITY.md", "tools/check.sh"}
    assert not plan.findings


def test_export_has_verifiable_relative_manifest_and_preserves_sources(repository, tmp_path):
    script = repository / "tools/check.sh"
    script.chmod(0o755)
    plan = export.build_plan(repository)
    source_digest = {f.path: hashlib.sha256((repository / f.path).read_bytes()).hexdigest() for f in plan.files}
    out = tmp_path / "published"
    result = export.export_plan(plan, out)
    manifest_text = (out / result["manifest"]).read_text()
    manifest = json.loads(manifest_text)
    assert str(repository) not in manifest_text and str(tmp_path) not in manifest_text
    assert not manifest["git_history_included"]
    assert not (out / ".git").exists() and not (out / "runs").exists()
    for row in manifest["files"]:
        assert not Path(row["path"]).is_absolute()
        assert hashlib.sha256((out / row["path"]).read_bytes()).hexdigest() == row["sha256"]
        assert hashlib.sha256((repository / row["path"]).read_bytes()).hexdigest() == source_digest[row["path"]]
    assert os.access(out / "tools/check.sh", os.X_OK)


def test_default_and_explicit_dry_runs_never_write(repository, tmp_path, capsys):
    assert export.main(["--repo", str(repository)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "dry-run"
    out = tmp_path / "preview-only"
    assert export.main(["--repo", str(repository), "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()


@pytest.mark.parametrize("kind", ["home", "token", "password", "private_key"])
def test_scanner_reports_only_locations_and_blocks_export(repository, tmp_path, kind):
    sensitive = {"home": "/home/" + "boss/private", "token": "hf" + "_" + "x"*30,
                 "password": 'password = "' + "sensitive-value-abcdefghijkl" + '"',
                 "private_key": "-----BEGIN " + "PRIVATE KEY-----"}[kind]
    put(repository, "obsflood/problem.py", sensitive+"\n")
    plan = export.build_plan(repository)
    preview = export.preview(plan)
    assert preview["scan_findings"]
    rendered = json.dumps(preview)
    assert sensitive not in rendered
    assert all(set(f) == {"path", "line", "rule"} for f in preview["scan_findings"])
    out = tmp_path / "public"
    with pytest.raises(export.ExportError, match="scan finding"):
        export.export_plan(plan, out)
    assert not out.exists()


def test_symlinks_rejected_and_unselected_roots_ignored(repository, tmp_path):
    outside = put(tmp_path, "outside.py")
    (repository / "docs/link.py").symlink_to(outside)
    with pytest.raises(export.ExportError, match="Symlink"):
        export.build_plan(repository)
    (repository / "docs/link.py").unlink()
    # Forbidden roots remain unvisited even if they contain symlinks or unusual files.
    (repository / "runs/ignored.py").symlink_to(outside)
    assert export.build_plan(repository).files
    output_link = tmp_path / "output-link"
    output_link.symlink_to(tmp_path / "target", target_is_directory=True)
    with pytest.raises(export.ExportError, match="symlink"):
        export.export_plan(export.build_plan(repository), output_link)


def test_destination_rules_and_no_overwrite(repository, tmp_path):
    plan = export.build_plan(repository)
    with pytest.raises(export.ExportError, match="dist/exports"):
        export.export_plan(plan, repository / "new-public")
    occupied = tmp_path / "occupied"
    put(occupied, "keep.txt", "keep")
    with pytest.raises(export.ExportError, match="empty"):
        export.export_plan(plan, occupied)
    assert (occupied / "keep.txt").read_text() == "keep"
    empty = tmp_path / "empty"
    empty.mkdir()
    export.export_plan(plan, empty)
    permitted = repository / "dist/exports/clean"
    export.export_plan(plan, permitted)
    assert (permitted / export.MANIFEST).is_file()
    assert not any(f.path.startswith("dist/") for f in export.build_plan(repository).files)


def test_text_extension_does_not_allow_binary_or_unbounded_files(repository, monkeypatch):
    path = repository / "docs/masquerade.txt"
    path.write_bytes(b"fake\x00binary")
    with pytest.raises(export.ExportError, match="Binary"):
        export.build_plan(repository)
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(export.ExportError, match="UTF-8"):
        export.build_plan(repository)
    path.write_bytes(b"x"*100)
    monkeypatch.setattr(export, "MAX_TEXT_BYTES", 50)
    with pytest.raises(export.ExportError, match="bounded"):
        export.build_plan(repository)


def test_cli_is_standard_library_only(repository):
    code = ("import sys; from tools import export_public; "
            "assert 'numpy' not in sys.modules; assert 'torch' not in sys.modules; "
            "export_public.main(['--repo', sys.argv[1], '--dry-run'])")
    proc = subprocess.run([sys.executable, "-c", code, str(repository)], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout)["exportable"]
