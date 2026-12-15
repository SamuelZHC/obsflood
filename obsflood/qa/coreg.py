"""'qa coreg': a read-only look behind the G0 co-registration check (no label is read, no layer is written).

The check compares each tile's native post VV with the unified post VV (phase correlation; qa.checks). When many
tiles are flagged, this report separates the causes it can tell apart:
  signs        the signed (dy, dx) of unified relative to native per dataset: one direction everywhere points at a
               grid or processing offset, scattered signs at the content of two different images; the share of
               tiles whose native raster was warped onto the canonical grid (native meta native_grid != grid)
  timing       flagged share by the days between the dataset's post date and the matched RTC pass
               (unified meta post_offset_days) and by post_match: two acquisitions of a changing flood differ
  orbit        flagged share by the RTC pass direction (ascending / descending)
  controls     on a sample of tiles per dataset: native vs unified in VH as well (a real offset moves both
               polarisations alike); the unified post vs its own same-orbit pre pass (one processing chain, two
               dates: the size of shifts the method reports between two acquisitions that are co-registered by
               construction); the median terrain slope against the shift
  map frame    on sample tiles with WC_SHARE permanent water in the landcover layer (ESA WorldCover, a map product
               independent of both SAR chains): the shift of the native and of the unified post (dark water, -VV dB)
               relative to the water map. The one near zero sits in the map frame; their difference is the offset
               itself, and a flood present in both posts biases both alike
Inputs: qa/qa_tiles.csv (run 'qa run' first), the native, unified and terrain layers. Output: qa/coreg_diagnosis.csv
(one row per measured tile: shifts, timing, orbit, controls) and the tables in the log.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..console import banner, get_logger, log_table, progress
from ..io import npz_keys, read_csv, write_csv
from .checks import native_sar, phase_correlation, qa_settings

log = get_logger("qa")

COLUMNS = ("tile", "dataset", "dy", "dx", "shift", "peak", "method", "flag", "post_match", "offset_days",
           "orbit_state", "relative_orbit", "native_warped", "registration", "sample", "vh_dy", "vh_dx", "vh_shift",
           "prepre_dy", "prepre_dx", "prepre_shift", "slope_median", "wc_water", "native_wc_dy", "native_wc_dx",
           "native_wc_shift", "unified_wc_dy", "unified_wc_dx", "unified_wc_shift")
WC_WATER = 80                                       # ESA WorldCover: permanent water bodies
WC_SHARE = (0.02, 0.8)                              # tiles whose water edges can anchor a shift


def _float(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out


def _bucket(days: float) -> str:
    if not math.isfinite(days):
        return "unknown"
    days = abs(days)
    return "0 d" if days < 0.5 else "1-3 d" if days <= 3 else "4-12 d" if days <= 12 else "> 12 d"


def _median(values: Sequence[float]) -> float | None:
    clean = [v for v in values if math.isfinite(v)]
    return round(float(np.median(clean)), 3) if clean else None


def _share(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 5:
        return None
    ra = np.argsort(np.argsort([a for a, _ in pairs])).astype(float)
    rb = np.argsort(np.argsort([b for _, b in pairs])).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return round(float(np.corrcoef(ra, rb)[0, 1]), 3)


def _sample(tiles: Sequence[str], n: int) -> set[str]:
    """A deterministic spread of n tiles (ordered by a hash of the id)."""
    return set(sorted(tiles, key=lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())[:max(0, n)])


def _shift(a: np.ndarray, b: np.ndarray) -> dict:
    out = phase_correlation(a, b)
    out["shift"] = math.hypot(out["dy"], out["dx"]) if math.isfinite(out["dy"]) else math.nan
    return out


def controls(store, tile: str, settings: Mapping) -> dict:
    """VH native vs unified, unified post vs its pre pass (VV), median slope: the sample measurements of one tile."""
    out: dict = {}
    native = store.read(tile, "native", ["post", "valid"])
    post = np.asarray(native["post"], np.float32)
    units, channels = native_sar(native.get("meta") or {}, post.shape[0])
    nvalid = np.asarray(native["valid"]).astype(bool) & np.isfinite(post[channels]).all(0)
    unified = store.read(tile, "unified", ["post", "pre", "post_valid"])
    upost = np.asarray(unified["post"], np.float32)
    uvalid = np.isfinite(upost).all(0) & np.asarray(unified.get("post_valid", np.ones(upost.shape[1:]))).astype(bool)
    if 1 in channels and units == "db" and post.shape[0] > 1 and post.shape[1:] == upost.shape[1:]:
        vh = _shift(np.where(nvalid, post[1], np.nan), np.where(uvalid, upost[1], np.nan))
        out.update(vh_dy=vh["dy"], vh_dx=vh["dx"], vh_shift=vh["shift"])
    pre = np.asarray(unified["pre"], np.float32) if "pre" in unified else None
    if pre is not None and pre.shape == upost.shape and np.isfinite(pre[0]).mean() > 0.5:
        pp = _shift(np.where(uvalid, upost[0], np.nan), np.where(np.isfinite(pre[0]), pre[0], np.nan))
        out.update(prepre_dy=pp["dy"], prepre_dx=pp["dx"], prepre_shift=pp["shift"])
    if store.has(tile, "landcover") and "worldcover" in npz_keys(store.path(tile, "landcover")):
        wc = np.asarray(store.read(tile, "landcover", ["worldcover"])["worldcover"])
        if wc.shape == upost.shape[1:]:
            known = wc > 0
            share = float((wc == WC_WATER).sum() / max(1, int(known.sum())))
            out["wc_water"] = share
            if WC_SHARE[0] <= share <= WC_SHARE[1]:
                water = np.where(known, (wc == WC_WATER).astype(np.float32), np.nan)
                if units == "db" and post.shape[1:] == wc.shape:
                    nat = _shift(water, np.where(nvalid, -post[0], np.nan))
                    out.update(native_wc_dy=nat["dy"], native_wc_dx=nat["dx"], native_wc_shift=nat["shift"])
                uni = _shift(water, np.where(uvalid, -upost[0], np.nan))
                out.update(unified_wc_dy=uni["dy"], unified_wc_dx=uni["dx"], unified_wc_shift=uni["shift"])
    if store.has(tile, "terrain") and "slope" in npz_keys(store.path(tile, "terrain")):
        slope = np.asarray(store.read(tile, "terrain", ["slope"])["slope"], np.float32)
        if np.isfinite(slope).any():
            out["slope_median"] = float(np.nanmedian(slope))
    return out


def run_coreg_report(ctx, scope: str = "pilot", *, sample: int = 40) -> dict:
    """The report described in the module docstring. Returns {'rows', 'path'}."""
    settings = qa_settings(ctx.cfg)
    root = Path(ctx.corpus_root)
    qa_path = root / "qa" / "qa_tiles.csv"
    if not qa_path.is_file():
        raise FileNotFoundError(f"{qa_path} not found: run 'qa run --scope {scope}' first")
    store = ctx.store
    measured = [r for r in read_csv(qa_path) if math.isfinite(_float(r.get("coreg_shift")))]
    banner("qa coreg: native vs unified co-registration, read only", {
        "freeze": ctx.freeze.freeze_id, "scope": scope, "measured tiles": len(measured),
        "flag": f"> {settings['coregistration_max_px']} px", "controls": f"{sample} tile(s) per dataset",
        "output": root / "qa" / "coreg_diagnosis.csv"}, log)
    by_dataset: dict[str, list[str]] = {}
    for r in measured:
        by_dataset.setdefault(r["dataset"], []).append(r["tile"])
    chosen = set().union(*(_sample(t, sample) for t in by_dataset.values())) if by_dataset else set()
    rows = []
    for r in progress(measured, desc="coreg", unit="tile"):
        tile = r["tile"]
        meta = (store.read(tile, "unified", keys=[]).get("meta") or {}) if store.has(tile, "unified") else {}
        nmeta = (store.read(tile, "native", keys=[]).get("meta") or {}) if store.has(tile, "native") else {}
        warped = int(bool(nmeta.get("native_grid")) and nmeta.get("native_grid") != nmeta.get("grid"))
        row = {"tile": tile, "dataset": r["dataset"], "dy": _float(r.get("coreg_dy")), "dx": _float(r.get("coreg_dx")),
               "shift": _float(r.get("coreg_shift")), "peak": _float(r.get("coreg_peak")),
               "method": r.get("coreg_method") or "", "flag": int(_float(r.get("coreg_flag")) == 1),
               "post_match": meta.get("post_match", ""), "offset_days": _float(meta.get("post_offset_days")),
               "orbit_state": meta.get("orbit_state", ""), "relative_orbit": meta.get("relative_orbit", ""),
               "native_warped": warped, "registration": str((meta.get("registration") or {}).get("status", "")),
               "sample": int(tile in chosen)}
        if tile in chosen:
            try:
                row.update(controls(store, tile, settings))
            except Exception as exc:  # noqa: BLE001 - a control that cannot be measured stays empty
                log.warning(f"{tile}: controls not measured ({type(exc).__name__}: {exc})")
        rows.append(row)
    path = write_csv(root / "qa" / "coreg_diagnosis.csv",
                     [{k: row.get(k, "") for k in COLUMNS} for row in rows], COLUMNS)
    datasets = sorted(by_dataset)

    def items(ds, key=None, value=None):
        return [r for r in rows if r["dataset"] == ds and (key is None or r.get(key) == value)]
    log_table("native vs unified post VV, signed (unified relative to native, px)", [
        {"dataset": ds, "tiles": len(it), "flagged": _share([r["flag"] for r in it]),
         "shift_med": _median([r["shift"] for r in it]), "dy_med": _median([r["dy"] for r in it]),
         "dx_med": _median([r["dx"] for r in it]),
         "dy_iqr": _iqr([r["dy"] for r in it]), "dx_iqr": _iqr([r["dx"] for r in it]),
         "dy>0": _share([r["dy"] > 0 for r in it]), "dx>0": _share([r["dx"] > 0 for r in it]),
         "peak_med": _median([r["peak"] for r in it]),
         "masked": sum(r["method"] == "masked_ncc" for r in it),
         "native_warped": _share([bool(r["native_warped"]) for r in it])}
        for ds in datasets for it in [items(ds)]], logger=log)
    timing = []
    for ds in datasets:
        for bucket in ("0 d", "1-3 d", "4-12 d", "> 12 d", "unknown"):
            it = [r for r in items(ds) if _bucket(r["offset_days"]) == bucket]
            if it:
                timing.append({"dataset": ds, "post_offset": bucket, "tiles": len(it),
                               "matches": ", ".join(sorted({str(r["post_match"]) for r in it})),
                               "flagged": _share([r["flag"] for r in it]),
                               "shift_med": _median([r["shift"] for r in it])})
    log_table("by days between the dataset's post date and the RTC pass", timing, logger=log)
    if any(r["registration"] for r in rows):
        log_table("by registration status ('inputs register')", [
            {"dataset": ds, "registration": status or "-", "tiles": len(it),
             "flagged": _share([r["flag"] for r in it]), "shift_med": _median([r["shift"] for r in it])}
            for ds in datasets for status in sorted({r["registration"] for r in items(ds)})
            for it in [items(ds, "registration", status)]], logger=log)
    log_table("by RTC pass direction (a height or geometry error flips dx between the directions)", [
        {"dataset": ds, "orbit": state or "?", "tiles": len(it), "flagged": _share([r["flag"] for r in it]),
         "shift_med": _median([r["shift"] for r in it]), "dy_med": _median([r["dy"] for r in it]),
         "dx_med": _median([r["dx"] for r in it])}
        for ds in datasets for state in sorted({r["orbit_state"] for r in items(ds)})
        for it in [items(ds, "orbit_state", state)]], logger=log)
    log_table("controls on the sample (VH: same comparison in VH; pre: unified post vs its own pre pass)", [
        {"dataset": ds, "tiles": len(it), "vv_shift_med": _median([r["shift"] for r in it]),
         "vh_shift_med": _median([r.get("vh_shift", math.nan) for r in it]),
         "vv_vh_gap_med": _median([math.hypot(r["dy"] - r.get("vh_dy", math.nan), r["dx"] - r.get("vh_dx", math.nan))
                                   for r in it]),
         "pre_shift_med": _median([r.get("prepre_shift", math.nan) for r in it]),
         "pre_flagged": _share([r["prepre_shift"] > settings["coregistration_max_px"] for r in it
                                if math.isfinite(r.get("prepre_shift", math.nan))]),
         "slope_med": _median([r.get("slope_median", math.nan) for r in it]),
         "rho_slope_shift": _spearman([r.get("slope_median", math.nan) for r in it], [r["shift"] for r in it])}
        for ds in datasets for it in [[r for r in items(ds) if r["sample"]]]], logger=log)
    log_table(f"against the WorldCover water map (sample tiles with {WC_SHARE[0]:.0%}-{WC_SHARE[1]:.0%} water; "
              f"shift of each post relative to the map, px)", [
        {"dataset": ds, "tiles": len(it),
         "native_dy": _median([r.get("native_wc_dy", math.nan) for r in it]),
         "native_dx": _median([r.get("native_wc_dx", math.nan) for r in it]),
         "native_shift": _median([r.get("native_wc_shift", math.nan) for r in it]),
         "unified_dy": _median([r.get("unified_wc_dy", math.nan) for r in it]),
         "unified_dx": _median([r.get("unified_wc_dx", math.nan) for r in it]),
         "unified_shift": _median([r.get("unified_wc_shift", math.nan) for r in it])}
        for ds in datasets for it in [[r for r in items(ds) if r["sample"] and math.isfinite(
            r.get("unified_wc_shift", math.nan))]]], logger=log)
    log.info(f"qa coreg: {len(rows)} tile(s); per tile in {path}")
    return {"rows": len(rows), "path": str(path)}


def _iqr(values: Sequence[float]) -> float | None:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return None
    q1, q3 = np.percentile(clean, [25, 75])
    return round(float(q3 - q1), 3)
