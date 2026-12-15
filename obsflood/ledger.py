"""Exposure ledger: an append-only, hash-chained record of every protected read (legacy/round6_8/docs/dev/R6_SPEC.md section 10).

Every decode of an official test split and every first read of an independent reference set is written here *before*
the labels are decoded. A record never lists chip ids: only their count and a digest of the sorted ids. `verify`
recomputes the chain, so an edited or truncated ledger is detected.

    <runs_root>/ledger/exposure.jsonl     one JSON object per line
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import socket
import threading
from pathlib import Path
from typing import Iterable, Mapping

from .io import now_iso

LEDGER_NAME = "exposure.jsonl"
GENESIS = "0" * 64
_LOCK = threading.Lock()
FIELDS = ("time", "actor", "dataset", "split", "purpose", "chips", "chip_digest", "config_digest", "note",
          "prev_sha256")


class LedgerError(RuntimeError):
    """The ledger cannot be written, or its hash chain does not verify."""


def ledger_path(runs_root: str | Path) -> Path:
    return Path(runs_root) / "ledger" / LEDGER_NAME


def ids_digest(ids: Iterable[str]) -> str:
    """sha256 of the sorted, newline-joined ids (the ids themselves are never written)."""
    joined = "\n".join(sorted(str(i) for i in ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _record_hash(record: Mapping) -> str:
    body = {k: record.get(k) for k in FIELDS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _actor() -> str:
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - no login name in some containers
        user = os.environ.get("USER", "unknown")
    return f"{user}@{socket.gethostname()}"


def read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{p}:{i}: not JSON ({exc.msg})") from None
    return out


def verify(path: str | Path) -> int:
    """Number of records; raises LedgerError when a hash or a chain link does not match."""
    prev = GENESIS
    records = read(path)
    for i, rec in enumerate(records, 1):
        if rec.get("prev_sha256") != prev:
            raise LedgerError(f"{path}: record {i} does not chain to the previous record")
        if rec.get("sha256") != _record_hash(rec):
            raise LedgerError(f"{path}: record {i} was modified (hash mismatch)")
        prev = rec["sha256"]
    return len(records)


def append(path: str | Path, *, dataset: str, split: str, purpose: str, ids: Iterable[str],
           config_digest: str = "", note: str = "") -> dict:
    """Append one record (after verifying the existing chain) and return it."""
    ids = list(ids)
    p = Path(path)
    with _LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        records = read(p)
        if records:
            verify(p)
        prev = records[-1]["sha256"] if records else GENESIS
        record = {"time": now_iso(), "actor": _actor(), "dataset": str(dataset), "split": str(split),
                  "purpose": str(purpose), "chips": len(ids), "chip_digest": ids_digest(ids),
                  "config_digest": str(config_digest), "note": str(note), "prev_sha256": prev}
        record["sha256"] = _record_hash(record)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    return record


def entries(path: str | Path, *, dataset: str | None = None, split: str | None = None) -> list[dict]:
    """Verified records, optionally filtered."""
    verify(path)
    return [r for r in read(path) if (dataset is None or r["dataset"] == dataset)
            and (split is None or r["split"] == split)]
