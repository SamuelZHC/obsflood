#!/usr/bin/env python3
"""Export only allowlisted public source text; default to a read-only preview.

    python tools/export_public.py
    python tools/export_public.py --out /path/to/new-public-tree
    python tools/export_public.py --out dist/exports/review --dry-run

The export contains no Git history, runs, datasets, model binaries, local machine
configuration, caches or logs. Selected UTF-8 files are scanned before any write.
Findings contain rule names and locations, never matched credential values.
There is deliberately no option to ignore findings during an actual export.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "obsflood.public_source_export.v1"
ROOT_FILES = frozenset({"README.md", "README_ZH.md", "pyproject.toml", "environment.yml", ".gitignore", ".gitattributes",
                        "CITATION.cff", "LICENSE"})
ROOT_DIRS = frozenset({"obsflood", "tests", "configs", "docs", "tools"})
EXTRA_FILES = frozenset({"configs/datasets/gf_floodnet_events.csv", ".github/workflows/tests.yml"})
TEXT_SUFFIXES = frozenset({".py", ".md", ".rst", ".txt", ".yaml", ".yml", ".toml", ".json",
                           ".ini", ".cfg", ".sh", ".cff"})
# A root data directory is excluded by the allowlist. obsflood/data contains
# Python source and is intentionally allowed; suffix checks still apply there.
SKIP_DIRS = frozenset({"legacy", ".git", "runs", "private", "secrets", "credentials", "__pycache__",
                       "_cache", ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
                       ".venv", "venv", "node_modules", ".codex", ".agents", "dist", "build",
                       "checkpoints", "weights", "datasets", "logs"})
SKIP_FILES = frozenset({"local_paths.yaml", "local_paths.yml", "credentials.json", "credentials.yaml",
                        "credentials.yml", "secrets.json", "secrets.yaml", "secrets.yml", ".env"})
MAX_TEXT_BYTES = 2 * 1024 * 1024
MANIFEST = "export_manifest.json"


class ExportError(ValueError):
    """A proposed public export needs attention before it can be written."""


@dataclass(frozen=True)
class SourceFile:
    path: str
    data: bytes
    executable: bool

    def record(self):
        return {"path": self.path, "bytes": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest()}


@dataclass(frozen=True)
class ExportPlan:
    repo: Path
    files: tuple[SourceFile, ...]
    findings: tuple[dict, ...]


def scanner_rules():
    # Split literals prevent the scanner implementation from masquerading as a
    # hardcoded secret/path. The regular expressions themselves never print.
    return (
        ("machine_home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+(?:/|\b)")),
        ("openai_style_token", re.compile(r"\b" + "sk" + r"-[A-Za-z0-9_-]{20,}\b")),
        ("huggingface_token", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{20,}\b")),
        ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
        ("aws_access_key_id", re.compile(r"\b(?:AK" + r"IA|ASIA)[A-Z0-9]{16}\b")),
        ("private_key_block", re.compile("-----BEGIN " + r"(?:[A-Z]+ )?PRIVATE KEY-----")),
        ("literal_credential_assignment", re.compile(
            r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|"
            r"aws[_-]?secret[_-]?access[_-]?key|password)\s*[\"']?\s*[:=]\s*[\"']([^\"'\s]{12,})[\"']")),
    )


def scan_text(relative_path, text):
    findings = []
    for rule, pattern in scanner_rules():
        for match in pattern.finditer(text):
            findings.append({"path": relative_path, "line": text.count("\n", 0, match.start())+1, "rule": rule})
    # Repeated credentials on a line need only one location, never the value.
    return sorted({(r["path"], r["line"], r["rule"]) for r in findings})


def _selected_file(path):
    name = path.name.lower()
    if name in SKIP_FILES or name.startswith(".env"):
        return False
    if name.startswith("local_paths.") and name != "local_paths.example.yaml":
        return False
    return path.suffix.lower() in TEXT_SUFFIXES


def collect_paths(repo):
    """Only enumerate the root and allowlisted trees; never enter runs/legacy."""
    repo = Path(repo).absolute()
    if repo.is_symlink() or not repo.is_dir():
        raise ExportError("Source root must be a real directory, not a symlink")
    selected = []

    def visit(directory):
        for entry in sorted(os.scandir(directory), key=lambda e: e.name):
            path = Path(entry.path)
            # Exclusion by name precedes stat/recursion, including excluded links.
            if entry.name.lower() in SKIP_DIRS or entry.name.lower() in SKIP_FILES:
                continue
            if entry.is_symlink():
                raise ExportError(f"Symlink in public source tree: {path.relative_to(repo).as_posix()}")
            if entry.is_dir(follow_symlinks=False):
                if entry.name.startswith("."):
                    continue
                visit(path)
            elif entry.is_file(follow_symlinks=False) and _selected_file(path):
                selected.append(path)

    for entry in sorted(os.scandir(repo), key=lambda e: e.name):
        name, path = entry.name, Path(entry.path)
        if name not in ROOT_DIRS and name not in ROOT_FILES and not fnmatch.fnmatchcase(name, "requirements*.txt"):
            continue
        if entry.is_symlink():
            raise ExportError(f"Symlink at public source root: {name}")
        if name in ROOT_DIRS:
            if not entry.is_dir(follow_symlinks=False):
                raise ExportError(f"Expected public source directory: {name}")
            visit(path)
        elif entry.is_file(follow_symlinks=False):
            selected.append(path)
        else:
            raise ExportError(f"Expected public source text file: {name}")
    # The curated event mapping and this one CI workflow are explicit exceptions.
    # Visit exact paths only; never enumerate other dataset or .github files.
    for relative in sorted(EXTRA_FILES):
        path = repo / relative
        for component in (path, *path.parents):
            if component == repo:
                break
            if component.is_symlink():
                raise ExportError(f"Symlink in allowlisted public input: {relative}")
        if path.exists():
            if not path.is_file():
                raise ExportError(f"Expected allowlisted public input file: {relative}")
            selected.append(path)
    return sorted(selected, key=lambda p: p.relative_to(repo).as_posix())


def build_plan(repo):
    repo = Path(repo).absolute()
    files, findings = [], []
    for path in collect_paths(repo):
        relative = path.relative_to(repo).as_posix()
        # O_NOFOLLOW closes the file-level symlink race on platforms supporting it.
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_TEXT_BYTES:
                raise ExportError(f"Not a bounded regular text file: {relative}")
            data = stream.read(MAX_TEXT_BYTES+1)
        if len(data) > MAX_TEXT_BYTES:
            raise ExportError(f"Text file exceeds export size limit: {relative}")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ExportError(f"Non-UTF-8 file with a text extension: {relative}") from None
        if any(ord(c) < 32 and c not in "\t\n\r" for c in text) or "\x7f" in text:
            raise ExportError(f"Binary/control bytes in selected text file: {relative}")
        findings.extend({"path": p, "line": line, "rule": rule} for p, line, rule in scan_text(relative, text))
        files.append(SourceFile(relative, data, bool(info.st_mode & 0o111)))
    if not files:
        raise ExportError("No allowlisted public source files found")
    return ExportPlan(repo.resolve(), tuple(files), tuple(findings))


def preview(plan):
    return {"schema": SCHEMA, "mode": "dry-run", "files": [f.record() for f in plan.files],
            "file_count": len(plan.files), "total_bytes": sum(len(f.data) for f in plan.files),
            "scan_findings": list(plan.findings),
            "exportable": not plan.findings,
            "scanner_limit": "Pattern checks cannot guarantee the absence of all sensitive content; review the listed source paths."}


def validate_output(repo, out):
    out = Path(out).absolute()
    for candidate in (out, *out.parents):
        if candidate.is_symlink():
            raise ExportError("Export destination or one of its parents is a symlink")
    resolved, repo = out.resolve(), Path(repo).resolve()
    allowed_inside = repo / "dist" / "exports"
    if resolved.is_relative_to(repo) and not resolved.is_relative_to(allowed_inside):
        raise ExportError("An export inside the source repository must be under dist/exports")
    if out.exists() and (not out.is_dir() or next(out.iterdir(), None) is not None):
        raise ExportError("Export destination must be new or an empty directory")
    return out


def export_plan(plan, out):
    out = validate_output(plan.repo, out)
    if plan.findings:
        raise ExportError(f"Export blocked by {len(plan.findings)} scan finding(s); inspect the dry-run locations")
    out.mkdir(parents=True, exist_ok=True)
    # Sources are frozen in the plan; no second read of changing source files.
    for source in plan.files:
        target = out / source.path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(source.data)
        target.chmod(0o755 if source.executable else 0o644)
    manifest = {"schema": SCHEMA, "files": [f.record() for f in plan.files],
                "file_count": len(plan.files), "total_bytes": sum(len(f.data) for f in plan.files),
                "scan_findings": [], "git_history_included": False,
                "selection": "Explicit root allowlist and text suffix allowlist; source-root paths omitted"}
    with (out / MANIFEST).open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return {"schema": SCHEMA, "mode": "export", "file_count": len(plan.files), "manifest": MANIFEST}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="Source repository")
    parser.add_argument("--out", type=Path, help="Write a new public tree; without this option only preview")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing, even when --out is supplied")
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.repo)
        if args.out is None or args.dry_run:
            if args.out is not None:
                validate_output(plan.repo, args.out)
            result = preview(plan)
        else:
            if plan.findings:
                print(json.dumps({"scan_findings": list(plan.findings)}, indent=2))
            result = export_plan(plan, args.out)
    except (ExportError, OSError) as exc:
        # OSError messages may contain host paths; do not reproduce them.
        message = str(exc) if isinstance(exc, ExportError) else f"Filesystem operation failed ({type(exc).__name__})"
        parser.exit(2, f"Public export stopped: {message}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
