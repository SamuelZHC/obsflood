"""Export and verify existing confirmation records using only the standard library.

No run context, registration function, label reader, or model loader is imported.
The default checks small stored artifacts. Reading pipeline arrays/checkpoints is
an explicit option, and an unchecked pipeline is never reported as verified.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "obsflood.paper_record.v1"
MAX_SUMMARY_BYTES = 16 * 1024 * 1024


class RecordError(ValueError):
    """An incomplete or inconsistent stored record; no protected data were opened."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _small(path: Path) -> bytes:
    if path.is_symlink():
        raise RecordError(f"unexpected summary-file symlink: {path}")
    if not path.is_file() or path.stat().st_size > MAX_SUMMARY_BYTES:
        raise RecordError(f"missing or oversized summary file: {path}")
    return path.read_bytes()


def _json(data: bytes, what: str) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise RecordError(f"{what}: expected a JSON object")
    return value


def _inside(root: Path, relative: str) -> Path:
    p = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or not p.resolve().is_relative_to(root.resolve()):
        raise RecordError(f"path leaves its record directory: {relative}")
    for parent in (p, *p.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise RecordError(f"unexpected artifact symlink: {relative}")
    return p


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _registration(files: dict[str, bytes]) -> tuple[dict, dict]:
    raw = files["registration/registration.json"]
    reg = _json(raw, "registration")
    if reg.get("schema") != "obsflood.r14_confirmation" or not isinstance(reg.get("parts"), dict):
        raise RecordError("unsupported or malformed confirmation registration")
    if not reg["parts"] or set(reg["parts"]) - {"flood", "fire"}:
        raise RecordError("registration must contain flood and/or fire parts")
    digest, states = _sha(raw), {}
    for hazard in reg["parts"]:
        part = reg["parts"][hazard]
        if not isinstance(part, dict) or not isinstance(part.get("pipeline_sha256"), str):
            raise RecordError(f"{hazard}: registration has no pipeline digest")
        if f"registration/DONE_{hazard}.json" in files and f"registration/STARTED_{hazard}.json" not in files:
            raise RecordError(f"{hazard}: DONE marker exists without its STARTED marker")
        for kind in ("STARTED", "DONE"):
            name = f"registration/{kind}_{hazard}.json"
            if name not in files:
                continue
            mark = _json(files[name], name)
            if mark.get("registration_sha256") != digest or mark.get("part") != hazard:
                raise RecordError(f"{name}: registration digest or part mismatch")
            if kind == "DONE":
                rows = files.get(f"registration/rows_{hazard}.json")
                if rows is None or mark.get("rows_sha256") != _sha(rows):
                    raise RecordError(f"{name}: missing or changed stored rows")
        states[hazard] = ("done" if f"registration/DONE_{hazard}.json" in files else
                          "started" if f"registration/STARTED_{hazard}.json" in files else "not_started")
    for name, field in (("protocol_at_read_R14_SPEC.md", "doc_sha256"),
                        ("resolved_configuration_at_read.json", "config_sha256")):
        if f"registration/{name}" in files and _sha(files[f"registration/{name}"]) != reg.get(field):
            raise RecordError(f"{name}: snapshot differs from the registered digest")
    return reg, states


def pipeline_files(run_dir: Path, hazard: str) -> list[Path]:
    """Frozen confirm.pipeline_files ordering, without importing its execution module."""
    if hazard not in ("flood", "fire"):
        raise RecordError(f"unknown hazard: {hazard}")
    base, calib = ("base", "calib") if hazard == "flood" else ("fbase", "fcalib")
    design = _json(_small(run_dir / base / "design.json"), "pipeline design")
    k = design.get("k")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 100:
        raise RecordError("pipeline design has an invalid fold count")
    paths = [f"{base}/design.json", f"{calib}/folds.json", f"tables/{hazard}/table.npz",
             f"tables/{hazard}/table.json", f"tables/units/{hazard}/stamp.json"]
    paths += [f"{base}/models/hold_{f}/model.pt" for f in range(k)]
    return [_inside(run_dir, path) for path in paths]


def _pipeline(run_dir: Path | None, reg: dict, full: bool) -> dict:
    result = {}
    if full and run_dir is None:
        raise RecordError("--hash-pipeline requires an existing --run-dir")
    for hazard, part in reg["parts"].items():
        row = {"expected_sha256": part["pipeline_sha256"], "status": "not_checked", "files": []}
        if run_dir is not None:
            aggregate = hashlib.sha256()
            for path in pipeline_files(run_dir, hazard):
                if not path.is_file():
                    raise RecordError(f"pipeline file is missing: {path}")
                item = {"path": path.relative_to(run_dir).as_posix(), "bytes": path.stat().st_size}
                if full:
                    item["sha256"] = _hash_file(path)
                    aggregate.update(f"{item['path']}:{item['sha256']}\n".encode())
                row["files"].append(item)
            if full:
                row.update(status="verified", observed_sha256=aggregate.hexdigest())
                if row["observed_sha256"] != row["expected_sha256"]:
                    raise RecordError(f"{hazard}: pipeline differs from the frozen registration")
        result[hazard] = row
    return result


def display_method(check: str, method: str) -> str:
    """Presentation labels only; historical CSV/JSON method keys are never rewritten."""
    if check == "C2" and method == "design-based Normal":
        return "Difference, design-based Wald"
    if method == "stratified Wilson":
        return "Limit-variance stratified Wilson-type"
    if check == "C2" and method == "difference":
        return "Difference, calibrated across events"
    return method


def _summary(data: bytes | None, states: dict, pipeline: dict) -> bytes:
    text = ["# Stored confirmation record", "",
            "This export checks existing artifacts. It neither registers nor repeats a confirmation read.", "",
            "Pipeline content: " + ("verified against the registration." if all(
                p["status"] == "verified" for p in pipeline.values()) else
                "not checked; use --hash-pipeline explicitly to read and hash arrays and checkpoints."), "",
            "Parts: " + ", ".join(f"{h}: {state}" for h, state in states.items()) + ".", ""]
    if data is not None:
        text += ["| Hazard | Check | Method | n | Mean | Stored width |", "|---|---|---|---|---|---|"]
        for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            method = display_method(row.get("check", ""), row.get("method", ""))
            cells = [row.get("hazard", ""), row.get("check", ""), method, row.get("n", ""),
                     row.get("mean", ""), row.get("median width", "")]
            text.append("| " + " | ".join(v.replace("|", "/").replace("\n", " ") for v in cells) + " |")
        text += ["", "Stored width is the full relative width for C1, relative half-width for C2, and outer-map "
                 "extent ratio for C3. Raw source tables retain their original method keys.", "",
                 "The design-based Wald row uses the difference estimator. It shares draws with the calibrated "
                 "difference interval; the Wilson-type interval uses independent draws under the same sampling design."]
    return ("\n".join(text) + "\n").encode()


def export_record(registration_dir: Path, outdir: Path, *, run_dir: Path | None = None,
                  protocol: Path | None = None, configuration: Path | None = None,
                  hash_pipeline: bool = False) -> dict:
    if Path(outdir).is_symlink():
        raise RecordError("output directory must not be a symlink")
    registration_dir, outdir = Path(registration_dir).resolve(), Path(outdir).resolve()
    run_dir = Path(run_dir).resolve() if run_dir is not None else None
    for source in (registration_dir, run_dir):
        if source is not None and (outdir.is_relative_to(source) or source.is_relative_to(outdir)):
            raise RecordError("output must be separate from the source ledger and pilot directories")
    if outdir.exists() and (not outdir.is_dir() or any(outdir.iterdir())):
        raise RecordError(f"output directory is not empty; nothing will be overwritten: {outdir}")
    files = {}
    names = ["registration.json", "attempts.jsonl"]
    for hazard in ("flood", "fire"):
        names += [f"{kind}_{hazard}.json" for kind in ("STARTED", "DONE", "rows")]
    names += ["protocol_at_read_R14_SPEC.md", "resolved_configuration_at_read.json"]
    for name in names:
        p = registration_dir / name
        if p.is_symlink():
            raise RecordError(f"unexpected registration-artifact symlink: {name}")
        if p.is_file():
            files[f"registration/{name}"] = _small(p)
    if "registration/registration.json" not in files:
        raise RecordError("no existing registration.json; record never creates a registration")
    for name, source in (("protocol_at_read_R14_SPEC.md", protocol),
                         ("resolved_configuration_at_read.json", configuration)):
        if source is not None:
            raw = _small(Path(source))
            if f"registration/{name}" in files and files[f"registration/{name}"] != raw:
                raise RecordError(f"conflicting supplied snapshot: {name}")
            files[f"registration/{name}"] = raw
    reg, states = _registration(files)
    pipeline = _pipeline(run_dir, reg, hash_pipeline)
    if run_dir is not None:
        for name in ("summary.csv", "info.json", "result.json"):
            p = run_dir / "confirm" / name
            if p.is_file():
                files[f"confirmation/{name}"] = _small(p)
    files["summary.md"] = _summary(files.get("confirmation/summary.csv"), states, pipeline)
    manifest = {"schema": SCHEMA, "exported_at": datetime.now(timezone.utc).isoformat(),
                "registration_sha256": _sha(files["registration/registration.json"]),
                "frozen_commit": reg.get("commit"), "run": reg.get("run"), "parts": states,
                "pipeline": pipeline,
                "snapshots": {name: f"registration/{name}" in files for name in
                              ("protocol_at_read_R14_SPEC.md", "resolved_configuration_at_read.json")},
                "files": [{"path": name, "bytes": len(data), "sha256": _sha(data)} for name, data in sorted(files.items())]}
    raw_manifest = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    files["export_manifest.json"] = raw_manifest
    files["export_manifest.sha256"] = (_sha(raw_manifest) + "  export_manifest.json\n").encode()
    outdir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        p = _inside(outdir, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(data)
    return {"status": "exported", "outdir": str(outdir), "summary_files_verified": len(manifest["files"]),
            "pipeline_verified": bool(hash_pipeline), "parts": states}


def verify_record(directory: Path, *, run_dir: Path | None = None, hash_pipeline: bool = False) -> dict:
    if Path(directory).is_symlink():
        raise RecordError("export directory must not be a symlink")
    root = Path(directory).resolve()
    raw = _small(root / "export_manifest.json")
    expected = _small(root / "export_manifest.sha256").decode().split()
    if not expected or _sha(raw) != expected[0]:
        raise RecordError("export manifest checksum mismatch")
    manifest = _json(raw, "export manifest")
    if manifest.get("schema") != SCHEMA:
        raise RecordError("unsupported export manifest schema")
    if not isinstance(manifest.get("files"), list):
        raise RecordError("export manifest has no file inventory")
    files = {}
    for item in manifest["files"]:
        if not isinstance(item, dict) or not all(key in item for key in ("path", "bytes", "sha256")):
            raise RecordError("malformed export file inventory")
        name = item["path"]
        if not isinstance(name, str):
            raise RecordError("export file path is not text")
        if name in files:
            raise RecordError(f"duplicate exported file: {name}")
        data = _small(_inside(root, name))
        if len(data) != item["bytes"] or _sha(data) != item["sha256"]:
            raise RecordError(f"changed exported file: {name}")
        files[name] = data
    if "registration/registration.json" not in files:
        raise RecordError("export has no registration")
    if "summary.md" not in files:
        raise RecordError("export has no summary.md")
    expected_names = set(files) | {"export_manifest.json", "export_manifest.sha256"}
    actual_names = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise RecordError(f"unexpected export symlink: {path.relative_to(root)}")
        if path.is_file():
            actual_names.add(path.relative_to(root).as_posix())
    if actual_names != expected_names:
        raise RecordError("export files do not match the manifest inventory")
    reg, states = _registration(files)
    if _sha(files["registration/registration.json"]) != manifest.get("registration_sha256"):
        raise RecordError("manifest registration digest mismatch")
    if states != manifest.get("parts"):
        raise RecordError("manifest part states differ from the stored markers")
    if hash_pipeline:
        _pipeline(Path(run_dir).resolve() if run_dir is not None else None, reg, True)
    return {"status": "verified", "directory": str(root), "summary_files_verified": len(files),
            "pipeline_verified": bool(hash_pipeline), "parts": states,
            "note": "Export integrity is not an independent timestamp or verification of the scientific claims."}


def main(args) -> int:
    root = Path(args.runs_root)
    run = Path(args.run_dir) if args.run_dir else root / (
        f"r12_{args.profile}" + ("_synthetic" if args.synthetic else "")) / "pilot"
    if (run / "pilot").is_dir():
        run = run / "pilot"
    if args.run_dir and not run.is_dir():
        raise RecordError(f"run directory is missing: {run}")
    run = run if run.is_dir() else None
    if args.verify:
        result = verify_record(Path(args.verify), run_dir=run, hash_pipeline=args.hash_pipeline)
    else:
        reg = Path(args.registration_dir) if args.registration_dir else root / "ledger" / "r14_confirm"
        result = export_record(reg, Path(args.outdir), run_dir=run,
                               protocol=Path(args.protocol) if args.protocol else None,
                               configuration=Path(args.configuration) if args.configuration else None,
                               hash_pipeline=args.hash_pipeline)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
