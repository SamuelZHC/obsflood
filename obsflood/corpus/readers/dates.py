"""Dates of SAR acquisitions and events: never guessed, always sourced.

Port of TRACE-Flood prepare/dates.py (Sen1Floods11 official metadata with its pinned SHA-256, the Sen1Floods11 STAC
catalogue, GF-FloodNet events, GeoTIFF date tags) plus the file-name date of prepare/sources.py.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from ...config import ConfigError
from ...io import read_csv, sha256_file

SEN1_METADATA_SHA256 = "29790ad85135d03ebc73af1e582907901e43c3aa411b6f571a8a32ac7f1db536"
SEN1_METADATA_NAME = "Sen1Floods11_Metadata.geojson"
# the official copy (gs://sen1floods11/v1.1/); its SHA-256 equals SEN1_METADATA_SHA256 (checked 2026-11-05)
SEN1_METADATA_URL = "https://storage.googleapis.com/sen1floods11/v1.1/Sen1Floods11_Metadata.geojson"
SEN1_METADATA_MAX_BYTES = 1024 * 1024
DATE = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")
TIMESTAMP = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(?!\d)")


def known_date(value: Any) -> str:
    """An explicitly recorded ISO date ('YYYY-MM-DD'); '' when missing or not a date (never a substitute)."""
    text = str(value).strip() if value is not None else ""
    if text.lower() in ("", "nan", "nat", "none", "null"):
        return ""
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        return ""


def file_date(*names: str) -> str | None:
    """The first valid 20YYMMDD group of the given names, as an ISO date."""
    for name in names:
        for match in DATE.finditer(str(name)):
            y, m, d = map(int, match.groups())
            try:
                return date(y, m, d).isoformat()
            except ValueError:
                continue
    return None


def file_timestamp(name: str) -> str | None:
    """'YYYY-MM-DDThh:mm:ss' of the first YYYYMMDDThhmmss group of a name (UTC by convention), else None."""
    match = TIMESTAMP.search(str(name))
    if not match:
        return None
    y, mo, d, h, mi, s = match.groups()
    try:
        date(int(y), int(mo), int(d))
    except ValueError:
        return None
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}"


# ------------------------------------------------------------------ Sen1Floods11
def event_key(text: str) -> str:
    """A location name compared case- and separator-insensitively ('Sri Lanka' = 'sri-lanka')."""
    return re.sub(r"[\s_-]+", "-", str(text).strip().casefold())


def load_sen1_metadata(path: Path | None) -> tuple[dict[str, str], dict]:
    """Official Sen1Floods11 GeoJSON: event location key -> S1 date, verified against the pinned SHA-256.
    A missing file gives ({}, {"status": "missing"}); a different file is refused (ConfigError)."""
    if path is None or not Path(path).is_file():
        return {}, {"status": "missing", "path": str(path) if path else ""}
    path = Path(path)
    if path.stat().st_size > SEN1_METADATA_MAX_BYTES:
        raise ConfigError(f"{path}: larger than the official Sen1Floods11 metadata ({SEN1_METADATA_MAX_BYTES} bytes)")
    digest = sha256_file(path)
    if digest != SEN1_METADATA_SHA256:
        raise ConfigError(f"{path}: SHA-256 {digest[:12]}... differs from the pinned official Sen1Floods11 metadata "
                          f"({SEN1_METADATA_SHA256[:12]}...); point paths.obsflood.sen1_metadata at the official file "
                          f"({SEN1_METADATA_URL})")
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for feature in payload.get("features", []):
        props = feature.get("properties", {}) or {}
        raw = str(props.get("s1_date", "")).replace("/", "-")
        if props.get("location") and re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            out[event_key(props["location"])] = date.fromisoformat(raw).isoformat()
    return out, {"status": "verified", "path": str(path), "sha256": digest}


def sen1_catalog_dates(raw_root: Path) -> dict[str, str]:
    """Chip key -> date from the STAC catalogue shipped with Sen1Floods11 (if present)."""
    out = {}
    root = Path(raw_root)
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*.json")):
        if "catalog" not in path.as_posix().lower():
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(item, dict) or item.get("type") != "Feature":
            continue
        stamp = (item.get("properties") or {}).get("datetime")
        if stamp and re.match(r"\d{4}-\d{2}-\d{2}", str(stamp)):
            key = re.sub(r"_(S1Hand|S2Hand|LabelHand|S1|S2)$", "", str(item.get("id", "")), flags=re.I)
            out[key] = str(stamp)[:10]
    return out


# ------------------------------------------------------------------ GF-FloodNet
GF_COUNTRIES = ("South_Africa", "Russia", "Pakistan", "India", "China", "Australia", "Brazil")


def scene_key(scene: str) -> str:
    """Archive scene names mix spaces and underscores ("Russia Presoy_008"); compare them normalised."""
    return re.sub(r"[\s_]+", "_", str(scene).strip())


def load_gf_events(path: Path) -> dict[str, dict]:
    """{scene_key: {"flood_group", "event_date" (ISO or None), "date_source"}} from gf_floodnet_events.csv."""
    out = {}
    for row in read_csv(path):
        scene = scene_key(row["scene_id"])
        if scene in out:
            raise ValueError(f"{path}: duplicate scene {scene}")
        value = (row.get("event_date") or "").strip()
        if value and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError(f"{path}: event_date for {scene} must be YYYY-MM-DD")
        out[scene] = {"flood_group": row["flood_group"].strip(), "event_date": value or None,
                      "date_source": (row.get("date_source") or "").strip() or "unknown"}
    return out


def gf_default_group(scene: str) -> str:
    """Conservative country-prefix merge: Russia_Presoy_* joins Russia_*."""
    scene = scene_key(scene)
    for country in GF_COUNTRIES:
        if scene == country or scene.startswith(country + "_"):
            return country
    return re.sub(r"_\d+$", "", scene).split("_")[0]


def tag_date(tags: Mapping[str, str]) -> str | None:
    """The first date in a GeoTIFF tag whose name mentions a date or time."""
    for key, value in tags.items():
        if "date" in key.lower() or "time" in key.lower():
            match = re.search(r"(20\d{2})[:\-/]?(\d{2})[:\-/]?(\d{2})", str(value))
            if match:
                try:
                    return date(*map(int, match.groups())).isoformat()
                except ValueError:
                    continue
    return None
