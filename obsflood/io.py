"""Atomic writes, hashing, JSON/CSV/NPZ helpers. Every writer is atomic: a reader never sees half a file."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

CHUNK = 8 * 1024 * 1024
_APPEND_LOCK = threading.Lock()  # Windows append handles may race at EOF; serialize threads in this process.


def _reset_append_lock() -> None:
    global _APPEND_LOCK
    _APPEND_LOCK = threading.Lock()  # a forked child must not inherit another thread's locked mutex


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_append_lock)


def _replace(tmp: Path, target: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:          # a reader may hold the file briefly on some file systems
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def _default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def dumps(value: Any, *, indent: int | None = 2, sort_keys: bool = False) -> str:
    """JSON text; NaN and infinity become null so every file is strict JSON."""
    return json.dumps(_clean(value), indent=indent, ensure_ascii=False, sort_keys=sort_keys, default=_default,
                      allow_nan=False)


def write_json(path: str | Path, value: Any, *, sort_keys: bool = False, compact: bool = False) -> Path:
    """Strict JSON at path; compact: no indentation and C-speed encoding (large files), the cleaning walk only when
    a NaN or infinity is present."""
    if compact:
        options = {"separators": (",", ":"), "ensure_ascii": False, "sort_keys": sort_keys, "default": _default,
                   "allow_nan": False}
        try:
            text = json.dumps(value, **options)
        except ValueError:
            text = json.dumps(_clean(value), **options)
        return atomic_write_text(path, text + "\n")
    return atomic_write_text(path, dumps(value, sort_keys=sort_keys) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json_or(path: str | Path, default: Any = None) -> Any:
    try:
        return read_json(path)
    except (OSError, ValueError):
        return default


def append_jsonl(path: str | Path, record: Mapping) -> None:
    """Append one line and fsync (logs that must survive a crash: access log, decisions, run events)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = dumps(record, indent=None) + "\n"
    with _APPEND_LOCK:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_jsonl_lenient(path: str | Path) -> tuple[list[dict], int]:
    """(records, bad lines) of a diagnostic JSON-lines file (an errors file): a line that is not a JSON object (two
    writers interleaved, a run killed mid-line) is skipped and counted instead of failing the reader. Access logs and
    other records that must be intact use read_jsonl."""
    path = Path(path)
    if not path.is_file():
        return [], 0
    records, bad = [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(record, dict):
            records.append(record)
        else:
            bad += 1
    return records, bad


def write_csv(path: str | Path, rows: Iterable[Mapping], columns: Sequence[str] | None = None) -> Path:
    rows = list(rows)
    if columns is None:
        columns = []
        for row in rows:
            columns.extend(k for k in row if k not in columns)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k, "")) for k in columns})
    return atomic_write_text(path, buffer.getvalue())


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return "" if not np.isfinite(value) else repr(float(value))
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    return value


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def save_npz(path: str | Path, arrays: Mapping[str, np.ndarray], *, meta: Mapping | None = None,
             compress: bool = True) -> Path:
    """Atomic .npz; `meta` (JSON) is stored under the key '__meta__'."""
    payload = {k: np.asarray(v) for k, v in arrays.items()}
    if meta is not None:
        payload["__meta__"] = np.frombuffer(dumps(meta, indent=None).encode("utf-8"), dtype=np.uint8)
    buffer = io.BytesIO()
    (np.savez_compressed if compress else np.savez)(buffer, **payload)
    return atomic_write_bytes(path, buffer.getvalue())


def load_npz(path: str | Path, keys: Sequence[str] | None = None) -> dict:
    """Arrays (all, or `keys`) plus 'meta' (dict, {} when absent). Missing requested keys raise KeyError."""
    with np.load(Path(path), allow_pickle=False) as data:
        names = list(data.files) if keys is None else list(keys)
        out = {}
        for name in names:
            if name == "__meta__":
                continue
            if name not in data.files:
                raise KeyError(f"{path}: no array {name!r} (has {sorted(data.files)})")
            out[name] = data[name]
        out["meta"] = json.loads(bytes(data["__meta__"]).decode("utf-8")) if "__meta__" in data.files else {}
    return out


def npz_keys(path: str | Path) -> list[str]:
    with zipfile.ZipFile(Path(path)) as archive:
        return [n[:-4] for n in archive.namelist() if n.endswith(".npy") and n != "__meta__.npy"]


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def touch_done(directory: str | Path, info: Mapping | None = None) -> Path:
    """The DONE marker of a finished unit of work (a cell, a stage, an event fetch)."""
    return write_json(Path(directory) / "DONE", {"finished": now_iso(), **(info or {})})


def is_done(directory: str | Path) -> bool:
    return (Path(directory) / "DONE").is_file()


def git_commit(repo: str | Path) -> str:
    """The checkout's commit (or '' outside git); recorded in freezes and run records."""
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    commit = out.stdout.strip()
    return commit + ("+dirty" if commit and dirty.stdout.strip() else "")
