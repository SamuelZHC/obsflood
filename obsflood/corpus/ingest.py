"""Metadata ingest: every dataset reader's discover() -> validated manifest rows -> manifest/ingest_<dataset>.csv,
then all of them merged into manifest/manifest.csv. Labels are never touched: ingest calls only discover(), keeps only
schema.MANIFEST_COLUMNS (any other column a reader offers, e.g. a label statistic, is dropped and reported) and never
opens the tile store.

Rows with bad metadata stay in the manifest marked 'EXCLUDED: <reason>' in their note (corpus/split.py gives them
role EXCLUDED); they still take part in clustering through their event and code, so a sealed row keeps sealing.
"""
from __future__ import annotations

import datetime
import math
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..config import ConfigError, get
from ..console import banner, get_logger, log_table, progress, stage
from ..geo import continent_of
from ..io import now_iso, read_csv, read_json_or, sha256_file, write_csv, write_json
from ..native import EnvironmentFailure, raise_if_environment
from ..schema import ASSERTS, DATASETS, MANIFEST_COLUMNS, safe_key
from .exposure import ExposureRules, load_rules, normalise_code

log = get_logger("corpus")
EXCLUDED_MARK = re.compile(r"\bEXCLUDED\b")


# ------------------------------------------------------------------ paths and registry
def manifest_dir(corpus_root: str | Path) -> Path:
    return Path(corpus_root) / "manifest"


def ingest_path(corpus_root: str | Path, dataset: str) -> Path:
    return manifest_dir(corpus_root) / f"ingest_{dataset}.csv"


def errors_path(corpus_root: str | Path, stage_name: str) -> Path:
    return Path(corpus_root) / "build" / f"{stage_name}_errors.jsonl"


def reader_classes() -> dict:
    """The reader registry (obsflood.corpus.readers.READERS); tests replace this function."""
    try:
        from .readers import READERS
    except ImportError as exc:
        raise ConfigError(f"the dataset readers (obsflood.corpus.readers) cannot be imported: {exc}") from exc
    return dict(READERS)


def make_reader(dataset: str, local, cfg: Mapping, sealed):
    classes = reader_classes()
    if dataset not in classes:
        raise ConfigError(f"no reader for dataset {dataset!r} (registered: {sorted(classes)})")
    return classes[dataset](local, cfg, sealed)


def parse_datasets(value: Iterable[str] | str | None, cfg: Mapping) -> list[str]:
    """Datasets from the command line ('a,b' or several words) or corpus.datasets; validated, order kept."""
    if value is None or value == [] or value == "":
        items = list(get(cfg, "corpus.datasets", list(DATASETS)) or [])
    else:
        items = [value] if isinstance(value, str) else list(value)
    out: list[str] = []
    for item in items:
        for name in str(item).replace(",", " ").split():
            if name not in DATASETS:
                raise ConfigError(f"unknown dataset {name!r} (known: {', '.join(DATASETS)})")
            if name not in out:
                out.append(name)
    if not out:
        raise ConfigError("no datasets selected")
    return out


def is_excluded(row: Mapping) -> bool:
    return bool(EXCLUDED_MARK.search(str(row.get("note", "") or "")))


def note_flags(note: str) -> dict[str, str]:
    """'key=value' tokens of a note (separated by ';', ',' or spaces)."""
    out = {}
    for token in re.split(r"[;,\s]+", str(note or "")):
        if "=" in token:
            key, value = token.split("=", 1)
            out[key.strip()] = value.strip()
    return out


# ------------------------------------------------------------------ row normalisation and validation
def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()[:10]
    if isinstance(value, (list, tuple)):
        return ";".join(_text(v) for v in value)
    if isinstance(value, float):
        return repr(float(value))
    if hasattr(value, "item") and callable(value.item) and not isinstance(value, (str, bytes)):   # numpy scalars
        try:
            return _text(value.item())
        except (TypeError, ValueError):
            pass
    return str(value).strip()


def normalise_row(raw: Mapping, dropped: Counter) -> dict:
    """A row with exactly MANIFEST_COLUMNS (text cells); every other key is dropped and counted."""
    row = {c: "" for c in MANIFEST_COLUMNS}
    for key, value in raw.items():
        if key in row:
            if key == "transform" and isinstance(value, (list, tuple)):
                row[key] = ";".join(repr(float(v)) for v in list(value)[:6])
            else:
                row[key] = _text(value)
        else:
            dropped[str(key)] += 1
    return row


@lru_cache(maxsize=1024)
def _crs_ok(text: str) -> bool:
    try:
        from pyproj import CRS
        CRS.from_user_input(text)
        return True
    except Exception as exc:  # noqa: BLE001 - any parse failure means an unusable CRS (a pyproj that cannot load
        raise_if_environment(exc, "CRS check")  # is raised: it would exclude every row)
        return False


def _float(text: str) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _iso_day(text: str) -> bool:
    try:
        return len(text) == 10 and datetime.date.fromisoformat(text).isoformat() == text
    except ValueError:
        return False


def validate_row(row: dict, dataset: str) -> tuple[list[str], list[str]]:
    """(problems that exclude the row, warnings). Fills lon/lat from the box when absent."""
    problems, warnings = [], []
    tile = row["tile_id"]
    if row["dataset"] != dataset:
        problems.append(f"dataset {row['dataset']!r} from the {dataset} reader")
    if not tile.startswith(f"{dataset}/") or safe_key(tile.split("/", 1)[1]) != tile.split("/", 1)[1]:
        problems.append("tile_id is not '<dataset>/<safe key>'")
    if not row["event_id"].startswith(f"{dataset}:") or len(row["event_id"]) <= len(dataset) + 1:
        problems.append("event_id is not '<dataset>:<event>'")
    if row["emsr"] and normalise_code(row["emsr"]) != row["emsr"]:
        problems.append("emsr is not EMSR<n>")
    box = [_float(row[k]) for k in ("minlon", "minlat", "maxlon", "maxlat")]
    if any(v is None for v in box):
        problems.append("footprint box missing or not finite")
    else:
        x0, y0, x1, y1 = box
        if not (-180.0 <= x0 <= x1 <= 180.0 and -90.0 <= y0 <= y1 <= 90.0):
            problems.append("footprint box outside lon/lat bounds or inverted")
        else:
            lon, lat = _float(row["lon"]), _float(row["lat"])
            if lon is None or lat is None:
                row["lon"], row["lat"] = repr((x0 + x1) / 2.0), repr((y0 + y1) / 2.0)
            elif not (x0 - 1e-6 <= lon <= x1 + 1e-6 and y0 - 1e-6 <= lat <= y1 + 1e-6):
                problems.append("centre outside the footprint box")
    if not row["crs"]:
        warnings.append("crs")
    elif not _crs_ok(row["crs"]):
        problems.append("crs does not parse")
    if row["transform"]:
        values = [_float(v) for v in row["transform"].split(";")]
        if len(values) != 6 or any(v is None for v in values):
            problems.append("transform is not six finite numbers")
    else:
        warnings.append("transform")
    for key in ("width", "height"):
        if row[key]:
            value = _float(row[key])
            if value is None or value <= 0 or value != int(value):
                problems.append(f"{key} is not a positive integer")
            else:
                row[key] = str(int(value))
        else:
            warnings.append(key)
    if row["res_m"] and (_float(row["res_m"]) is None or _float(row["res_m"]) <= 0):
        problems.append("res_m is not positive")
    if row["post_date"] and not _iso_day(row["post_date"]):
        problems.append("post_date is not an ISO day")
    if row["pre_dates"] and not all(_iso_day(d) for d in row["pre_dates"].split(";")):
        problems.append("pre_dates are not ISO days")
    if row["asserts"] not in ASSERTS:
        problems.append(f"asserts {row['asserts']!r} not in {ASSERTS}")
    return problems, warnings


def mark_excluded(row: dict, reasons: list[str]) -> None:
    text = "EXCLUDED: " + "; ".join(reasons)
    row["note"] = f"{row['note']} | {text}" if row["note"] else text


# ------------------------------------------------------------------ one dataset
def collect_rows(reader, dataset: str, rules: ExposureRules, *, limit: int | None = None) -> tuple[list[dict], dict]:
    """discover() -> normalised, validated rows with continent and exposure; (rows, report)."""
    rows: dict[str, dict] = {}
    dropped: Counter = Counter()
    problems: Counter = Counter()
    warnings: Counter = Counter()
    duplicates = 0
    hint = getattr(reader, "size_hint", None)
    hint = hint() if callable(hint) else None
    if hint:
        log.info(f"{dataset}: the reader walks about {hint} units")
    stream = iter(reader.discover())
    bar = progress(total=limit, desc=f"discover {dataset}", unit="tile")
    try:
        for raw in stream:
            row = normalise_row(raw, dropped)
            if not row["dataset"]:
                row["dataset"] = dataset
            issues, notes = validate_row(row, dataset)
            for item in notes:
                warnings[f"missing {item}"] += 1
            if issues:
                problems.update(issues)
                mark_excluded(row, issues)
            if not row["tile_id"] or row["tile_id"] in rows:
                duplicates += 1
                continue
            box_ok = not any(i.startswith("footprint") or i.startswith("centre") for i in issues)
            row["continent"] = continent_of(float(row["lon"]), float(row["lat"])) if box_ok else ""
            row["exposure"] = rules.of(row)
            rows[row["tile_id"]] = row
            bar.update(1)
            if limit and len(rows) >= limit:
                break
    finally:
        bar.close()
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    if dropped:
        log.warning(f"{dataset}: dropped reader columns outside the manifest schema: "
                    + ", ".join(f"{k} ({n})" for k, n in sorted(dropped.items())))
    if duplicates:
        log.warning(f"{dataset}: {duplicates} row(s) with an empty or repeated tile_id dropped")
    unit_errors = [dict(e) for e in (getattr(reader, "errors", None) or [])]
    if unit_errors:
        log.warning(f"{dataset}: the reader skipped {len(unit_errors)} unit(s) it could not read (recorded)")
    out = [rows[k] for k in sorted(rows)]
    report = {"rows": len(out), "duplicates": duplicates, "dropped_columns": dict(sorted(dropped.items())),
              "problems": dict(problems.most_common()), "warnings": dict(warnings.most_common()),
              "excluded": sum(1 for r in out if is_excluded(r)), "limit": limit, "unit_errors": len(unit_errors),
              "unit_error_list": unit_errors}
    return out, report


def dataset_summary(dataset: str, rows: list[dict]) -> dict:
    exposure = Counter(r["exposure"] for r in rows)
    out = {"dataset": dataset, "tiles": len(rows), "events": len({r["event_id"] for r in rows}),
           "emsr": len({r["emsr"] for r in rows if r["emsr"]}),
           "post_date": sum(1 for r in rows if r["post_date"]),
           "excluded": sum(1 for r in rows if is_excluded(r))}
    for state in ("read", "sealed", "sealed_if_independent", "open", "comparability", "xsensor"):
        out[state] = exposure.get(state, 0)
    return out


# ------------------------------------------------------------------ merge
def merge_manifest(corpus_root: str | Path, datasets: Iterable[str]) -> tuple[Path, list[dict], dict]:
    """manifest/ingest_<d>.csv of `datasets` (those present) -> manifest/manifest.csv sorted by tile_id."""
    folder = manifest_dir(corpus_root)
    rows: list[dict] = []
    sources: dict[str, dict] = {}
    seen: dict[str, str] = {}
    for dataset in datasets:
        path = ingest_path(corpus_root, dataset)
        if not path.is_file():
            log.warning(f"merge: {path.name} not found; {dataset} is left out (run corpus ingest --datasets {dataset})")
            continue
        part = read_csv(path)
        if part and tuple(part[0].keys()) != MANIFEST_COLUMNS:
            raise ConfigError(f"{path}: columns differ from schema.MANIFEST_COLUMNS; rerun corpus ingest "
                              f"--datasets {dataset}")
        for row in part:
            other = seen.get(row["tile_id"])
            if other:
                raise ConfigError(f"merge: tile {row['tile_id']} appears in {other} and {path.name}")
            seen[row["tile_id"]] = path.name
            rows.append(row)
        record = read_json_or(path.with_suffix(".json"), {}) or {}
        sources[dataset] = {"rows": len(part), "sha256": sha256_file(path), "ingested": record.get("finished", ""),
                            "limit": record.get("limit"),
                            "unit_errors": int((record.get("report") or {}).get("unit_errors", 0) or 0)}
    rows.sort(key=lambda r: r["tile_id"])
    target = folder / "manifest.csv"
    write_csv(target, rows, MANIFEST_COLUMNS)
    info = {"finished": now_iso(), "rows": len(rows), "datasets": sources, "sha256": sha256_file(target)}
    write_json(folder / "manifest.json", info)
    return target, rows, info


# ------------------------------------------------------------------ the command
def run_ingest(ctx, datasets: Iterable[str] | None = None, *, limit: int | None = None) -> dict:
    """Discover every dataset's tiles (metadata only), validate, add continent and exposure, write the ingest files
    and the merged manifest. Returns {'datasets': {d: summary}, 'errors': [...], 'manifest': path or None}."""
    cfg = ctx.cfg
    selected = parse_datasets(datasets, cfg)
    if limit is not None and int(limit) <= 0:
        raise ConfigError("--limit must be positive")
    root = ctx.corpus_root
    folder = manifest_dir(root)
    errors_file = errors_path(root, "ingest")
    banner("corpus ingest: metadata manifest (labels are never read)", {
        "datasets": ", ".join(selected), "corpus_root": root, "exposure": get(cfg, "corpus.exposure"),
        "limit per dataset": limit or "none", "outputs": f"{folder}/ingest_<dataset>.csv, {folder}/manifest.csv",
        "errors": errors_file}, log)
    geoid_main = bool(get(cfg, "corpus.geoid_main", True)) and "geoid" in selected
    with stage("exposure rules", log):
        rules = load_rules(cfg, ctx.local, geoid_main=geoid_main)
        log.info(f"exposure record {rules.path}: {rules.summary()}")
        sealed = rules.sealed_codes
    summaries: dict[str, dict] = {}
    reports: dict[str, dict] = {}
    errors: list[dict] = []
    unit_errors: list[dict] = []
    for dataset in selected:
        started = time.monotonic()
        try:
            with stage(f"ingest {dataset}", log) as note:
                reader = make_reader(dataset, ctx.local, cfg, sealed)
                rows, report = collect_rows(reader, dataset, rules, limit=limit)
                if not rows:
                    raise ValueError(f"the {dataset} reader discovered no tiles")
                write_csv(ingest_path(root, dataset), rows, MANIFEST_COLUMNS)
                summaries[dataset] = dataset_summary(dataset, rows)
                summaries[dataset]["unit errors"] = report["unit_errors"]
                reports[dataset] = report
                unit_errors += [{"time": now_iso(), "dataset": dataset, "unit": e.get("unit", ""),
                                 "error": e.get("error", "")} for e in report.pop("unit_error_list")]
                write_json(ingest_path(root, dataset).with_suffix(".json"), {
                    "dataset": dataset, "finished": now_iso(), "seconds": round(time.monotonic() - started, 1),
                    "reader": f"{type(reader).__module__}.{type(reader).__name__}", "limit": limit,
                    "exposure_sha256": rules.sha256, "summary": summaries[dataset], "report": report})
                note["summary"] = f"{len(rows)} tiles, {summaries[dataset]['events']} events"
        except (KeyboardInterrupt, SystemExit, EnvironmentFailure):
            raise
        except Exception as exc:  # noqa: BLE001 - one dataset failing never stops the others
            reason = f"{type(exc).__name__}: {exc}"
            log.error(f"{dataset}: ingest failed: {reason}")
            errors.append({"time": now_iso(), "dataset": dataset, "error": reason})
    write_json_lines(errors_file, errors + unit_errors)
    for dataset, report in reports.items():
        if report["problems"]:
            log_table(f"{dataset}: excluded rows by reason", [{"reason": k, "rows": n}
                                                              for k, n in report["problems"].items()], logger=log)
    manifest = None
    if errors:
        log.error(f"{len(errors)} dataset(s) failed ({', '.join(e['dataset'] for e in errors)}); manifest.csv is not "
                  f"rewritten. Fix them and rerun 'corpus ingest' (details in {errors_file})")
    else:
        merge_sets = list(dict.fromkeys(list(get(cfg, "corpus.datasets", []) or []) + selected))
        with stage("merge manifest", log) as note:
            manifest, merged, info = merge_manifest(root, merge_sets)
            note["summary"] = f"{len(merged)} tiles from {len(info['datasets'])} dataset(s)"
        if any(v.get("limit") for v in info["datasets"].values()):
            log.warning("the manifest holds datasets ingested with --limit (smoke runs only, never freeze them)")
        if unit_errors:
            log.warning(f"{len(unit_errors)} unit(s) could not be read (details in {errors_file}); the freeze refuses "
                        "a manifest with unread units until they are fixed")
    rows = [summaries[d] for d in selected if d in summaries]
    if rows:
        total = {k: sum(r[k] for r in rows) if k != "dataset" else "total" for k in rows[0]}
        log_table("ingest summary (tiles; exposure states count tiles)", rows + [total], logger=log)
    log.info(f"outputs: {folder}" + (f" (manifest {manifest})" if manifest else ""))
    return {"datasets": summaries, "reports": reports, "errors": errors, "unit_errors": unit_errors,
            "manifest": manifest}


def write_json_lines(path: Path, records: list[dict]) -> None:
    """Rewrite a small per-run errors file atomically (empty file when nothing failed)."""
    from ..io import atomic_write_text, dumps
    atomic_write_text(path, "".join(dumps(r, indent=None) + "\n" for r in records))
