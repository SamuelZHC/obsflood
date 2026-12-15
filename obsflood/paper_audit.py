"""Read-only paper audits, with new outputs outside the frozen runs tree.

``stored`` reads existing anonymous confirmation and development CSV summaries.
``overlap`` reads development chip metadata only. ``support`` additionally reads
existing development labels and logits, only with an explicit opt-in. It measures
unique geographic support, not interval coverage; no training, inference, model
checkpoint, confirmation chip or GPU is used by this module.

Examples (NEW_DIR must not exist and must be outside RUNS):
    python -m obsflood.paper_audit --runs-root RUNS --out NEW_DIR
    python -m obsflood.paper_audit --runs-root RUNS --out NEW_DIR --mode overlap
    python -m obsflood.paper_audit --runs-root RUNS --out NEW_DIR --mode support \
        --scope development --allow-development-arrays --max-events 1

Use OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 for a background
CPU audit. Imports of numpy are lazy; the default stored audit is standard-library
only. Large array audits are deliberately not triggered by the default mode.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SCHEMA = "obsflood.paper_audit.v1"
DEVELOPMENT = {"flood": ("base", "calib", "corpus_dev"),
               "fire": ("fbase", "fcalib", "fire_s1")}


class AuditError(ValueError):
    """An input or requested scope is unsuitable for this audit."""


class SupportRefusal(AuditError):
    """An event cannot define an unambiguous native-grid unique support."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def anonymous_key(kind, hazard, identity):
    """Stable pseudonymous join key; not a promise of irreversible anonymisation."""
    payload = json.dumps([SCHEMA, kind, hazard, str(identity)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def child(root, name):
    root = Path(root).resolve()
    result = (root / name).resolve()
    require(result.is_relative_to(root), "Input path escapes its allowed directory")
    return result


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_csv(path, fields):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        require(set(fields) <= set(reader.fieldnames or ()),
                f"{Path(path).name}: missing required columns {sorted(set(fields)-set(reader.fieldnames or ())) }")
        rows = list(reader)
    require(rows, f"{Path(path).name}: no rows")
    return rows


def number(row, key, *, low=None, high=None, integer=False):
    try:
        result = float(row[key])
    except (TypeError, ValueError, KeyError):
        raise AuditError(f"Invalid numeric field {key}") from None
    require(math.isfinite(result), f"Non-finite field {key}")
    require(low is None or result >= low, f"Field {key} below permitted range")
    require(high is None or result <= high, f"Field {key} above permitted range")
    require(not integer or result.is_integer(), f"Non-integer field {key}")
    return int(result) if integer else result


def quantile(values, probability):
    values = sorted(values)
    require(bool(values), "Cannot take quantile of an empty group")
    pos = (len(values)-1)*probability
    i = int(pos)
    return values[i]+(pos-i)*(values[min(i+1, len(values)-1)]-values[i])


def input_digest(path, root):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return {"path": str(Path(path).relative_to(root)), "sha256": digest.hexdigest()}


def write_result(out, tables, metadata):
    """Exclusive output creation: no overwrite/resume or writes to source inputs."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        require(bool(rows), f"Output {name} has no rows")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (out / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    with (out / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def stored_tables(pilot, runs_root, hazards):
    """Existing summaries only; original decisions are never recomputed/replaced."""
    event_path, mass_path = pilot / "confirm/events.csv", pilot / "alloc/mass_events.csv"
    events = read_csv(event_path, ("hazard", "event", "unit", "fold", "check", "method", "n", "value", "width",
                                   "pred", "true", "pixels"))
    mass = read_csv(mass_path, ("hazard", "event_number", "predicted_share", "covered"))
    events = [r for r in events if r["hazard"] in hazards]
    mass = [r for r in mass if r["hazard"] in hazards]
    c1_rows = [r for r in events if (r["check"], r["method"]) == ("C1", "event, two-sided")]
    c1 = {(r["hazard"], r["event"]): r for r in c1_rows}
    require(len(c1) == len(c1_rows), "C1 reference rows are not unique by hazard and event")
    require(set(r["hazard"] for r in c1_rows) == set(hazards), "Requested hazard has no C1 reference rows")
    seen = set()
    for r in events:
        key = (r["hazard"], r["event"], r["check"], r["method"], number(r, "n", low=0, integer=True))
        require(key not in seen, "Duplicate event/check/method/budget row")
        seen.add(key)
        r["n"] = str(key[-1])
        reference = c1.get((r["hazard"], r["event"]))
        require(reference is not None, "Result row lacks a C1 event reference")
        require((r["unit"], r["fold"]) == (reference["unit"], reference["fold"]),
                "Result row disagrees with C1 unit/fold")
        number(r, "value", low=0, high=1)
        number(r, "width", low=0)
    for r in c1_rows:
        n = number(r, "pixels", low=1, integer=True)
        number(r, "pred", low=0, high=n)
        number(r, "true", low=0, high=n, integer=True)
        number(r, "value", low=0, high=1, integer=True)
    mass_keys = set()
    for r in mass:
        key = (r["hazard"], r["event_number"])
        require(key not in mass_keys, "Duplicate development summary event key")
        mass_keys.add(key)
        number(r, "predicted_share", low=0, high=1)
        number(r, "covered", low=0, high=1, integer=True)
    fixed, widths, weights, keyed = [], [], [], []
    for hazard in hazards:
        dev = [r for r in mass if r["hazard"] == hazard]
        held = [r for r in c1_rows if r["hazard"] == hazard]
        require(bool(dev), "Requested hazard has no development mass summaries")
        lo, hi = (quantile([float(r["predicted_share"]) for r in dev], q) for q in (1/3, 2/3))
        for source, rows in (("development", dev), ("heldout", held)):
            groups = [[], [], []]
            for r in rows:
                share = float(r["predicted_share"]) if source == "development" else float(r["pred"])/float(r["pixels"])
                groups[int(share >= lo)+int(share >= hi)].append(r)
            for label, group in zip(("low", "mid", "high"), groups):
                covered = sum(float(r["covered" if source == "development" else "value"]) for r in group)
                fixed.append(dict(hazard=hazard, source=source, group=label, development_cut_low=lo,
                                  development_cut_high=hi, events=len(group), source_events=len(rows),
                                  proportion=len(group)/len(rows), covered=covered,
                                  coverage=covered/len(group) if group else ""))
        budgets = sorted({int(r["n"]) for r in events if r["hazard"] == hazard and r["check"] == "C2"
                          and r["method"] in ("stratified Wilson", "difference")})
        require(bool(budgets), "Requested hazard has no C2 reference-point summaries")
        for n in budgets:
            for method in ("stratified Wilson", "difference"):
                rows = [r for r in events if (r["hazard"], r["check"], r["method"], int(r["n"])) ==
                        (hazard, "C2", method, n)]
                require({r["event"] for r in rows} == {r["event"] for r in held}, "C2 event set differs from C1")
                hp, ha, km = [], [], []
                for r in rows:
                    reference = c1[(hazard, r["event"])]
                    w, p, a = float(r["width"]), float(reference["pred"]), float(reference["true"])
                    hp.append(w)
                    km.append(w*(p+1)/10000)  # stored protocol uses 10 m pixels
                    if a > 0:
                        ha.append(w*(p+1)/a)
                widths.append(dict(hazard=hazard, method=method, n=n, events=len(rows),
                                   reference_positive_events=len(ha), mean_draw_coverage=st.mean(float(r["value"]) for r in rows),
                                   median_halfwidth_Pplus1=st.median(hp), median_halfwidth_A=st.median(ha) if ha else "",
                                   median_halfwidth_km2=st.median(km), events_halfwidth_le20_Pplus1=sum(v <= .2 for v in hp),
                                   events_halfwidth_le20_A=sum(v <= .2 for v in ha), events_halfwidth_gt100_A=sum(v > 1 for v in ha)))
        grouped = defaultdict(list)
        for r in events:
            if r["hazard"] == hazard:
                grouped[(r["check"], r["method"], int(r["n"]))].append(r)
                keyed.append({"hazard": hazard,
                              "event_key": anonymous_key("confirmation-event", hazard, r["event"]),
                              "group_key": anonymous_key("confirmation-group", hazard, r["unit"]),
                              **{k: r[k] for k in ("fold", "check", "method", "n", "value", "width")}})
        for (check, method, n), rows in sorted(grouped.items()):
            by_unit = defaultdict(list)
            for r in rows:
                by_unit[r["unit"]].append(float(r["value"]))
            weights.append(dict(hazard=hazard, check=check, method=method, n=n, events=len(rows), units=len(by_unit),
                                event_weighted_mean=st.mean(float(r["value"]) for r in rows),
                                equal_group_mean=st.mean(st.mean(v) for v in by_unit.values())))
    return ({"fixed_development_cuts.csv": fixed, "heldout_width_scales.csv": widths,
             "event_vs_group_weights.csv": weights, "keyed_confirmation.csv": keyed},
            {"inputs": [input_digest(p, runs_root) for p in (event_path, mass_path)],
             "join": "hazard + stored event; unit/fold equality and event uniqueness verified",
             "keys": "Stable SHA-256 pseudonyms; do not join development mass event_number to other tables",
             "width": "C2 width is median half-width/(P+1); absolute area assumes the frozen 10 m grid",
             "quantile": "Linear interpolation; a value equal to the cut enters the upper bin"})


def union_area(rects):
    """Exact union of axis-aligned rectangles, used only within a common CRS."""
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    total = 0.0
    for left, right in zip(xs, xs[1:]):
        ys = sorted((y0, y1) for x0, y0, x1, y1 in rects if x0 < right and x1 > left)
        height, top = 0.0, -math.inf
        for low, high in ys:
            height += max(0.0, high-max(top, low))
            top = max(top, high)
        total += (right-left)*height
    return total


def grid_info(meta):
    g = meta.get("grid") or {}
    try:
        crs = str(g["crs"])
        epsg = int(crs.removeprefix("EPSG:"))
        t = tuple(float(v) for v in g["transform"])
        w, h = int(g["width"]), int(g["height"])
    except (KeyError, TypeError, ValueError):
        raise SupportRefusal("missing_or_invalid_grid") from None
    if not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        raise SupportRefusal("not_metre_wgs84_utm")
    if len(t) != 6 or not all(math.isfinite(v) for v in t) or min(w, h) < 1:
        raise SupportRefusal("invalid_transform_or_dimensions")
    if abs(t[1])+abs(t[3]) > 1e-8 or abs(t[0]-10) > 1e-7 or abs(t[4]+10) > 1e-7:
        raise SupportRefusal("not_north_up_10m_grid")
    return crs, (t[2], t[5]-10*h, t[2]+10*w, t[5]), (h, w)


def development_events(pilot, runs_root, hazards, max_events):
    """Yield fixed development sets only; neither arbitrary set names nor confirmation sets."""
    import numpy as np
    for hazard in hazards:
        base_name, cal_name, set_name = DEVELOPMENT[hazard]
        base, chiproot = pilot / base_name, runs_root / "chips" / set_name
        design = read_json(base / "design.json")
        require(isinstance(design.get("events"), dict), "Invalid development design schema")
        manifest_rows = read_csv(chiproot / "manifest.csv", ("chip_id", "file", "event"))
        manifest = {r["chip_id"]: r for r in manifest_rows}
        require(len(manifest) == len(manifest_rows), "Duplicate development chip identifier")
        chosen = [(n, e) for n, e in sorted(design["events"].items()) if int(e["fold"]) >= 0]
        require(bool(chosen), "Development design has no scored events")
        if max_events is not None:
            chosen = chosen[:max_events]
        for name, event in chosen:
            require(event.get("set") == set_name, "Design refers outside the fixed development chip set")
            require(len(set(event["chips"])) == len(event["chips"]), "Repeated chip id in development design")
            chips = []
            for cid in sorted(event["chips"]):
                require(cid in manifest and manifest[cid]["event"] == name, "Development manifest/event mismatch")
                path = child(chiproot, manifest[cid]["file"])
                with np.load(path, allow_pickle=False) as archive:
                    metadata_bytes = bytes(archive["__meta__"])
                    meta = json.loads(metadata_bytes.decode())
                require(meta.get("event") == name and meta.get("chip_id") == cid, "Chip metadata identity mismatch")
                chips.append({"id": cid, "path": path, "meta": meta,
                              "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                              "view": child(base / "views", cid+".npz")})
            yield hazard, name, event, chips, pilot / cal_name / "folds.json"


def overlap_event(chips):
    groups = defaultdict(list)
    for chip in chips:
        crs, rect, _shape = grid_info(chip["meta"])
        groups[crs].append(rect)
    exact = partial = substantial = 0
    biggest = summed = union = dedup_sum = 0.0
    for rects in groups.values():
        size = lambda r: (r[2]-r[0])*(r[3]-r[1])
        summed += sum(size(r) for r in rects)
        union += union_area(rects)
        dedup_sum += sum(size(r) for r in set(rects))
        for i, a in enumerate(rects):
            for b in rects[i+1:]:
                w, h = min(a[2], b[2])-max(a[0], b[0]), min(a[3], b[3])-max(a[1], b[1])
                if min(w, h) <= .01:
                    continue
                if max(abs(x-y) for x, y in zip(a, b)) < .01:
                    exact += 1
                else:
                    partial += 1
                    ratio = w*h/min(size(a), size(b))
                    substantial += ratio >= .1
                    biggest = max(biggest, ratio)
    require(summed > 0, "Empty footprint population")
    return dict(status="ok", crs_count=len(groups), grid="metre WGS84 UTM, north-up 10 m",
                exact_pairs=exact, partial_pairs=partial, partial_pairs_at_least_10pct=substantial,
                max_partial_overlap_fraction=biggest, summed_footprint_km2=summed/1e6,
                within_crs_union_km2=union/1e6, geometric_excess_fraction=max(0., (summed-union)/summed),
                partial_geometric_excess_fraction=max(0., (dedup_sum-union)/summed))


def _slices(a, b):
    """Aligned grid rectangles in integer pixel coordinates -> common array slices."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ax+aw, bx+bw), min(ay+ah, by+bh)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0-ay, y1-ay), slice(x0-ax, x1-ax)), (slice(y0-by, y1-by), slice(x0-bx, x1-bx))


def unique_support(chips, cut, temperature, *, max_pixels=8_000_000):
    """Return support/area and stratum counts for a single development event.

    Deterministic first-valid-chip rule in chip-id order. No resampling or averaging
    of labels. Different/unknown acquisition dates on overlapping footprints,
    different CRS, grid misalignment and disagreements of valid labels refuse the
    entire event. Different model predictions are allowed and their discrepancy is
    reported. Only one event's small chip arrays are held in memory at a time.
    """
    import numpy as np
    if not math.isfinite(cut) or not math.isfinite(temperature) or temperature <= 0:
        raise SupportRefusal("invalid_calibration")
    chips = sorted(chips, key=lambda c: c["id"])
    grids = [grid_info(c["meta"]) for c in chips]
    if not grids:
        raise SupportRefusal("empty_event")
    if len({g[0] for g in grids}) != 1:
        raise SupportRefusal("cross_crs_event_requires_explicit_reprojection")
    if sum(h*w for _, _, (h, w) in grids) > max_pixels:
        raise SupportRefusal("event_exceeds_bounded_memory_pixel_limit")
    xref, yref = grids[0][1][0], grids[0][1][3]
    positions = []
    for _, rect, (h, w) in grids:
        dx, dy = (rect[0]-xref)/10, (yref-rect[3])/10
        if abs(dx-round(dx)) > 1e-5 or abs(dy-round(dy)) > 1e-5:
            raise SupportRefusal("unaligned_native_pixel_grid")
        positions.append((round(dx), round(dy), w, h))
    # Refuse temporal ambiguity before decoding any label array.
    for i, a in enumerate(positions):
        for j, b in enumerate(positions[:i]):
            if _slices(a, b) is None:
                continue
            ta, tb = str(chips[i]["meta"].get("post_time") or ""), str(chips[j]["meta"].get("post_time") or "")
            if len(ta) < 10 or len(tb) < 10:
                raise SupportRefusal("overlap_acquisition_time_unknown")
            try:
                datetime.fromisoformat(ta)
                datetime.fromisoformat(tb)
            except ValueError:
                raise SupportRefusal("overlap_acquisition_time_invalid") from None
            if ta != tb:
                raise SupportRefusal("overlap_acquisition_time_conflict")
    loaded = []
    payload_digest = hashlib.sha256(json.dumps({"cut": cut, "temperature": temperature,
                                              "policy": "first_valid_by_sorted_chip_id"}, sort_keys=True).encode())
    probability_pairs = 0
    probability_difference_sum = max_probability_difference = 0.0
    for i, chip in enumerate(chips):
        if chip["meta"].get("label_scheme") != "water2":
            raise SupportRefusal("unsupported_label_scheme")
        with np.load(chip["path"], allow_pickle=False) as archive:
            if not {"label", "valid"} <= set(archive.files):
                raise SupportRefusal("missing_label_or_valid_array")
            label = archive["label"].copy()
            valid_raw = archive["valid"]
            if not np.isin(valid_raw, [0, 1]).all():
                raise SupportRefusal("invalid_valid_mask_codes")
            valid = valid_raw != 0
        if label.shape != grids[i][2] or valid.shape != label.shape or not np.isin(label, [0, 1, 255]).all():
            raise SupportRefusal("invalid_binary_labels_or_array_shape")
        valid &= label != 255
        with np.load(chip["view"], allow_pickle=False) as archive:
            z = archive["z"]
            if z.ndim != 3 or z.shape[1:] != label.shape or z.shape[0] < 1:
                raise SupportRefusal("invalid_stored_logit_shape")
            u = (z[0].astype(np.float32)-np.float32(cut))/np.float32(temperature)
        # Hash exactly the used payload in memory; do not reread whole chip files.
        payload_digest.update(chip["id"].encode())
        payload_digest.update(json.dumps(chip["meta"], sort_keys=True).encode())
        for array in (label, valid, z[0]):
            payload_digest.update(str((array.dtype.str, array.shape)).encode())
            payload_digest.update(array.tobytes(order="C"))
        if not np.isfinite(u[valid]).all():
            raise SupportRefusal("nonfinite_stored_logits")
        probability = (1/(1+np.exp(-np.clip(u, -80, 80)))).astype(np.float32)
        keep = valid.copy()
        for j, prev in enumerate(loaded):
            overlap = _slices(positions[i], positions[j])
            if overlap is None:
                continue
            si, sj = overlap
            both = valid[si] & prev["valid"][sj]
            if np.any(label[si][both] != prev["label"][sj][both]):
                raise SupportRefusal("overlapping_valid_labels_disagree")
            delta = np.abs(probability[si][both]-prev["probability"][sj][both])
            probability_pairs += int(delta.size)
            probability_difference_sum += float(delta.sum(dtype=np.float64))
            max_probability_difference = max(max_probability_difference, float(delta.max()) if delta.size else 0.)
            keep[si] &= ~prev["valid"][sj]
        loaded.append(dict(label=label, valid=valid, keep=keep, probability=probability, hard=u >= 0))
    result = dict(status="ok", used_payload_sha256=payload_digest.hexdigest(), overlap_valid_observation_pairs=probability_pairs,
                  overlap_mean_probability_difference=(probability_difference_sum/probability_pairs if probability_pairs else 0.),
                  overlap_max_probability_difference=max_probability_difference)
    for suffix, mask_key in (("original", "valid"), ("unique", "keep")):
        n = a = hard = 0
        predicted = 0.0
        strata = {s: [0, 0] for s in ("mapped", "rest")}
        for record in loaded:
            m = record[mask_key]
            n += int(m.sum())
            a += int((m & (record["label"] == 1)).sum())
            hard += int((m & record["hard"]).sum())
            predicted += float(record["probability"][m].sum(dtype=np.float64))
            for s, selector in (("mapped", record["hard"]), ("rest", ~record["hard"])):
                selected = m & selector
                strata[s][0] += int(selected.sum())
                strata[s][1] += int((selected & (record["label"] == 1)).sum())
        result.update({f"N_{suffix}": n, f"A_{suffix}": a, f"P_{suffix}": predicted, f"H_{suffix}": hard})
        for s, (size, positives) in strata.items():
            result[f"{s}_pixels_{suffix}"] = size
            result[f"{s}_positive_{suffix}"] = positives
    result["removed_valid_pixels"] = result["N_original"]-result["N_unique"]
    result["removed_reference_positive_pixels"] = result["A_original"]-result["A_unique"]
    if result["N_unique"] == 0:
        raise SupportRefusal("no_valid_reference_pixels")
    result["geographic_support_policy"] = "first valid observation by sorted chip id"
    return result


def development_tables(pilot, runs_root, hazards, max_events, mode):
    rows, digests = [], []
    metadata_digest = hashlib.sha256()
    for hazard in hazards:
        base, calib, setname = DEVELOPMENT[hazard]
        files = [pilot / base / "design.json", runs_root / "chips" / setname / "manifest.csv"]
        if mode == "support":
            files += [pilot / calib / "folds.json"]
        digests.extend(input_digest(p, runs_root) for p in files)
    for hazard, name, event, chips, calpath in development_events(pilot, runs_root, hazards, max_events):
        row = dict(hazard=hazard, event_key=anonymous_key("development-event", hazard, name),
                   group_key=anonymous_key("development-group", hazard, event.get("group", name)),
                   fold=int(event["fold"]), chips=len(chips))
        for chip in chips:
            metadata_digest.update(json.dumps([hazard, name, chip["id"], chip["metadata_sha256"]]).encode())
        try:
            if mode == "overlap":
                row.update(overlap_event(chips))
            else:
                calibration = read_json(calpath)
                fc = calibration["folds"][str(event["fold"])]
                cut = float(fc["cuts"].get(event["source"], fc["cut_global"]))
                row.update(unique_support(chips, cut, float(fc["temperature"])))
        except SupportRefusal as exc:
            row.update(status="refused", reason=str(exc))
        rows.append(row)
    require(bool(rows), "No development events to audit")
    return ({"development_overlap.csv" if mode == "overlap" else "development_unique_support.csv": rows},
            {"inputs": digests, "events": len(rows), "accepted": sum(r["status"] == "ok" for r in rows),
             "refused": sum(r["status"] == "refused" for r in rows),
             "read_metadata_sha256": metadata_digest.hexdigest(),
             "array_access": "metadata only" if mode == "overlap" else "existing development label, valid, outer-view z only",
             "limits": ("Geometry only; no valid-mask/positive-area correction; cross-CRS overlaps unmeasured"
                        if mode == "overlap" else "Unique-support area/stratum audit only; no interval coverage recalibration. Refused events are not imputed."),
             "ordering": "Sorted development event names, max_events applies separately to each hazard",
             "keys": "SHA-256 of schema/kind/hazard/event identity; stable across metadata/support audits"})


def run_audit(runs_root, out, *, run_name="r12_full", mode="stored", hazards=("flood", "fire"),
              scope="development", allow_development_arrays=False, max_events=None):
    runs_root, out = Path(runs_root).resolve(), Path(out).resolve()
    require(runs_root.is_dir(), "Runs root does not exist")
    require(not out.is_relative_to(runs_root), "Audit output must be outside the source runs tree")
    require(not out.exists(), "Audit output directory already exists; choose a new directory")
    require(mode in ("stored", "overlap", "support"), "Unknown audit mode")
    require(scope == "development", "Only development scope is supported for metadata/array audits")
    require(bool(hazards) and set(hazards) <= set(DEVELOPMENT) and len(set(hazards)) == len(hazards), "Invalid hazard selection")
    require(max_events is None or max_events > 0, "max_events must be positive")
    require(mode != "stored" or max_events is None, "max_events does not apply to the stored confirmation audit")
    require(mode != "support" or allow_development_arrays,
            "support mode requires --scope development --allow-development-arrays")
    pilot = child(runs_root, run_name) / "pilot"
    require(pilot.is_dir(), "Requested run has no pilot directory")
    if mode == "stored":
        tables, detail = stored_tables(pilot, runs_root, tuple(hazards))
    else:
        tables, detail = development_tables(pilot, runs_root, tuple(hazards), max_events, mode)
    metadata = {"schema": SCHEMA, "mode": mode, "run_name": run_name,
                "status": "complete_with_refusals" if detail.get("refused") else "complete",
                "interpretation": "Post-hoc descriptive audit; original C1/C2/C3 decisions unchanged",
                "scope": "stored anonymous confirmation/development summaries" if mode == "stored" else scope,
                "max_events_per_hazard": max_events, "training": False, "gpu": False,
                "confirmation_label_access": False, **detail}
    write_result(out, tables, metadata)
    return {"out": str(out), "mode": mode, "status": metadata["status"],
            "files": sorted([*tables, "metadata.json"]), "refused": detail.get("refused", 0)}


def add_arguments(parser):
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-name", default="r12_full")
    parser.add_argument("--mode", choices=("stored", "overlap", "support"), default="stored")
    parser.add_argument("--hazards", nargs="+", choices=tuple(DEVELOPMENT), default=list(DEVELOPMENT))
    parser.add_argument("--scope", choices=("development",), default="development")
    parser.add_argument("--allow-development-arrays", action="store_true")
    parser.add_argument("--max-events", type=int)


def run_from_args(args):
    return run_audit(args.runs_root, args.out, run_name=args.run_name, mode=args.mode,
                     hazards=args.hazards, scope=args.scope,
                     allow_development_arrays=args.allow_development_arrays, max_events=args.max_events)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        result = run_from_args(args)
    except (AuditError, OSError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Audit stopped: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
