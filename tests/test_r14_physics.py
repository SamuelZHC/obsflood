"""Round 14, the stage `physics` (check R8) on fabricated chip sets, tile metadata and tables with planted effects.
Every test runs with numpy warnings as errors, and every chip read is recorded: no label array is ever asked for."""
from __future__ import annotations

import datetime
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import freeze_from, grid_dict, guarded_store, manifest_row
from obsflood.chips import format as fmt
from obsflood.config import load_config
from obsflood.io import read_csv, write_json
from obsflood.r12 import events as E
from obsflood.r12 import physics as PH
from obsflood.r12 import tables as TB
from obsflood.r12.core import MissingInput, R12

S = {**PH.DEFAULTS, "min_pixels": 10, "workers": 0}
CHANNELS = ["post_vv", "post_vh", "pre_vv", "pre_vh"]


@pytest.fixture(autouse=True)
def _warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.fixture(autouse=True)
def requested(monkeypatch):
    """Every key asked of a chip file during a test; the test fails when a label array was among them."""
    seen: list = []
    real = fmt.load_chip

    def recording(path, keys=None):
        seen.append(None if keys is None else tuple(keys))
        return real(path, keys)
    monkeypatch.setattr(fmt, "load_chip", recording)
    yield seen
    assert None not in seen, "a chip was read whole"
    assert not any(PH.LABEL_KEYS & set(k) for k in seen), "a label array was requested"


def run_context(tmp_path, *overrides) -> R12:
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=tmp_path,
                  overrides=list(overrides))
    r.out.mkdir(parents=True, exist_ok=True)
    return r


def hand_chip() -> tuple[dict, dict]:
    """A 20 x 16 chip whose statistics are known by hand: rows 0-15 good, 16-17 invalid, 18-19 out of range."""
    h, w = 20, 16
    pre_vv = np.full((h, w), -10.0, np.float32)
    pre_vv[:8] = -14.0                                   # 128 good pixels at -14, 128 at -10
    pre_vh = pre_vv - 6.0
    post_vv, post_vh = pre_vv.copy(), pre_vh.copy()
    post_vv[:4] -= 4.0                                   # 64 of the 256 good pixels fall by 4 dB in VV
    post_vh[:8] -= 2.0                                   # half of them fall by 2 dB in VH
    valid = np.ones((h, w), np.uint8)
    valid[16:18] = 0
    for a in (pre_vv, pre_vh, post_vv, post_vh):
        a[16:18] = np.nan
        a[18:] = 99.0                                    # a fill value flagged valid: outside the physical range
    depth = np.full((h, w), 12, np.uint8)
    depth[16:18] = 3
    wc = np.zeros(h * w, np.uint8)                       # 120 pixels without a class, 200 with one
    codes = [(10, 100), (20, 20), (30, 20), (40, 10), (50, 10), (60, 10), (80, 10), (90, 5), (95, 5), (70, 10)]
    wc[:200] = np.repeat([c for c, _ in codes], [n for _, n in codes])
    hand = np.full(h * w, np.nan, np.float32)
    hand[:101] = np.arange(101.0)                        # median 50
    slope = np.linspace(0.0, 8.0, h * w).astype(np.float32).reshape(h, w)
    geom = np.zeros(h * w, np.uint8)
    geom[:32], geom[32:48], geom[48:64] = 1, 2, 3
    jrc = np.full(h * w, 255, np.uint8)
    jrc[:80] = 0
    jrc[80:100] = 50                                     # 20 of 100 known pixels at or above 50
    arrays = {"sar": np.stack([post_vv, post_vh, pre_vv, pre_vh]), "valid": valid, "archive_depth": depth,
              "worldcover": wc.reshape(h, w), "hand": hand.reshape(h, w), "slope": slope, "geom": geom.reshape(h, w),
              "jrc": jrc.reshape(h, w), "label": np.zeros((h, w), np.uint8), "label_alt": np.zeros((h, w), np.uint8),
              "label_frac": np.zeros((h, w), np.float32)}
    meta = {"dataset": "kurosiwo", "chip_id": "kurosiwo__t__r0c0", "event": "kurosiwo:1", "split": "train",
            "sar_channels": CHANNELS, "label_scheme": "water2", "lag_hours": 48.0, "post_time": "2021-05-03",
            "source": "corpus:kurosiwo/t", "grid": grid_dict(16)}
    return arrays, meta


def write_set(root, name: str, chips) -> fmt.ChipSet:
    w = fmt.open_writer(root, name, "test", {})
    for arrays, meta in chips:
        w.add(arrays, meta)
    return w.close()


# ------------------------------------------------------------------------------------------- one chip
def test_every_covariate_of_a_chip_against_a_hand_computation(tmp_path, requested):
    arrays, meta = hand_chip()
    cs = write_set(tmp_path, "one", [(arrays, meta)])
    chip = PH.read_chip(cs, meta["chip_id"])
    assert set(chip) == set(PH.CHIP_KEYS) | {"meta"} and requested == [PH.CHIP_KEYS]
    c = PH.chip_covariates(chip, S)
    assert c["pre VV median (dB)"] == pytest.approx(-12.0) and c["pre VV spread (dB)"] == pytest.approx(4.0)
    assert c["pre VH median (dB)"] == pytest.approx(-18.0) and c["pre VH spread (dB)"] == pytest.approx(4.0)
    assert c["pre VH - VV median (dB)"] == pytest.approx(-6.0) and c["pre VH - VV spread (dB)"] == pytest.approx(0.0)
    # change in VV: 64 pixels at -4, 192 at 0 -> quartiles at ranks 63.75, 127.5, 191.25 of 0..255: -1, 0, 0
    assert c["change VV median (dB)"] == pytest.approx(0.0) and c["change VV spread (dB)"] == pytest.approx(1.0)
    assert c["change VH median (dB)"] == pytest.approx(-1.0) and c["change VH spread (dB)"] == pytest.approx(2.0)
    assert c["strong VV decrease share"] == pytest.approx(64 / 256)
    assert c[PH.DEPTH] == 12.0 and c[PH.LAG_DAYS] == 2.0
    assert [c[k] for k in PH.WORLDCOVER] == pytest.approx([0.5, 0.2, 0.05, 0.05, 0.05, 0.05, 0.05])
    assert c["HAND median (m)"] == pytest.approx(50.0) and c["slope median (degrees)"] == pytest.approx(4.0, abs=1e-3)
    assert c["layover share"] == pytest.approx(48 / 320) and c["shadow share"] == pytest.approx(32 / 320)
    assert c[PH.JRC] == pytest.approx(0.2)
    assert PH.POST_HOUR not in c and PH.EVENT_TO_POST not in c            # a date carries no time of day
    assert set(c) <= {x for g in PH.GROUPS.values() for x in g}
    strict = PH.chip_covariates(chip, {**S, "strong_decrease_db": 4.0})   # "more than": a fall of exactly 4 is not
    assert strict["strong VV decrease share"] == 0.0
    assert PH.chip_covariates(chip, {**S, "permanent_jrc": 51})[PH.JRC] == 0.0


def test_a_chip_carries_only_what_its_arrays_and_metadata_allow(tmp_path):
    arrays, meta = hand_chip()
    few = PH.chip_covariates({**{k: arrays[k] for k in PH.CHIP_KEYS}, "meta": meta}, {**S, "min_pixels": 257})
    assert "pre VV median (dB)" not in few and "change VV median (dB)" not in few and PH.JRC not in few
    assert "tree cover share" not in few and "HAND median (m)" not in few and "layover share" in few
    post_only = {"sar": arrays["sar"][:2], "valid": arrays["valid"], "meta": {**meta, "sar_channels": CHANNELS[:2]}}
    assert PH.chip_covariates(post_only, S) == {PH.LAG_DAYS: 2.0}        # no pre image: no backscatter, no change
    bare = {"sar": arrays["sar"], "valid": np.zeros_like(arrays["valid"]), "meta": {"sar_channels": CHANNELS}}
    assert PH.chip_covariates(bare, S) == {}                             # nothing valid: nothing, and no warning
    empty = {"worldcover": np.zeros((4, 4), np.uint8), "jrc": np.full((4, 4), 255, np.uint8),
             "hand": np.full((4, 4), np.nan, np.float32), "meta": {}}
    assert PH.chip_covariates(empty, {**S, "min_pixels": 1}) == {}


def test_time_stamps_give_lags_and_the_local_hour():
    fire = {"times": {"pre_month": "2021-06-01T05:10:00", "pre_event": "2021-07-01T05:10:00",
                      "event": "2021-07-13T05:10:00", "post_event": "2021-07-14T17:40:00"},
            "post_time": "2021-07-14T17:40:00"}
    c = PH.time_covariates(fire, 30.0)
    assert c[PH.EVENT_TO_POST] == pytest.approx(36.5) and c[PH.PRE_TO_EVENT] == pytest.approx(12.0)
    assert c[PH.POST_HOUR] == pytest.approx(17 + 40 / 60 + 2.0) and PH.LAG_DAYS not in c
    assert PH.POST_HOUR not in PH.time_covariates(fire, float("nan"))    # no footprint: no local hour
    days = PH.time_covariates({"times": {"pre_event": "2021-07-01", "event": "2021-07-13", "post_event": "2021-07-14"},
                               "post_time": "2021-07-14", "lag_hours": None}, 30.0)
    assert days == {PH.PRE_TO_EVENT: 12.0}                               # dates only: days, but no hours
    assert PH.parse_instant("2021-05-01T17:30:00Z") == (datetime.datetime(2021, 5, 1, 17, 30,
                                                                         tzinfo=datetime.timezone.utc), True)
    assert PH.parse_instant("2021-05-01T02:30:00+02:00")[0].hour == 0
    assert PH.parse_instant("2021-05-01T00:00:00")[1] is False and PH.parse_instant("2021-05-01")[1] is False
    assert PH.parse_instant("") == (None, False) and PH.parse_instant("soon after it") == (None, False)
    assert PH.local_hour(datetime.datetime(2021, 1, 1, 23, 0), 30.0) == pytest.approx(1.0)
    assert PH.local_hour(datetime.datetime(2021, 1, 1, 1, 0), -30.0) == pytest.approx(23.0)
    assert math.isnan(PH.box_lon([np.nan] * 4)) and PH.box_lon([10.0, 0.0, 12.0, 1.0]) == 11.0


def test_the_loader_never_returns_a_label_array():
    assert not PH.LABEL_KEYS & set(PH.CHIP_KEYS)

    class Leaky:
        def load(self, chip_id, keys):
            return {"sar": np.zeros((2, 4, 4)), "label": np.zeros((4, 4), np.uint8), "meta": {}}
    with pytest.raises(AssertionError, match="label arrays"):
        PH.read_chip(Leaky(), "c")


# ------------------------------------------------------------------------------------------- events and coverage
def small_chip(event: str, j: int, *, pre: float = -10.0, cover: int | None = 10, jrc: bool = True,
               source: str = "synthetic", times: dict | None = None, x0: float = 500000.0) -> tuple[dict, dict]:
    n = 8
    sar = np.stack([np.full((n, n), pre - 1.0), np.full((n, n), pre - 7.0), np.full((n, n), pre),
                    np.full((n, n), pre - 6.0)]).astype(np.float32)
    arrays = {"sar": sar, "valid": np.ones((n, n), np.uint8), "label": np.zeros((n, n), np.uint8)}
    if cover is not None:
        arrays["worldcover"] = np.full((n, n), cover, np.uint8)
    if jrc:
        arrays["jrc"] = np.full((n, n), 80 if j == 0 else 0, np.uint8)
    meta = {"dataset": "d", "chip_id": fmt.safe_id("d", event, f"c{j}"), "event": event, "split": "train",
            "sar_channels": CHANNELS, "label_scheme": "water2", "source": source, "post_time": "",
            "grid": grid_dict(n, x0=x0 + 100.0 * j)}
    if times:
        meta["times"] = times
    return arrays, meta


def fake_design(cs, events: dict, *, k: int = 2, lat: float = 45.0) -> dict:
    out = {}
    for i, (name, chips) in enumerate(events.items()):
        out[name] = {"source": f"src{i % 2}", "fold": i % k, "group": f"g{i // 2}", "set": cs.name, "chips": chips,
                     "day": 737000 + 40 * i, "boxes": [[10.0 + 0.01 * j, lat, 10.01 + 0.01 * j, lat + 0.01]
                                                       for j in range(len(chips))]}
    return {"k": k, "events": out}


def fake_table(names, chips, *, scope="flood", hazard="flood", variant="main", k=2, seed=0, true=None) -> TB.Table:
    rng = np.random.default_rng(seed)
    n = len(names)
    pixels = rng.integers(2e4, 4e5, n).astype(float)
    pred = np.tile((pixels * rng.uniform(0.01, 0.2, n))[:, None], (1, k))
    true = pred[:, 0] * np.exp(rng.normal(0, 0.3, n)) if true is None else np.asarray(true, float)
    ptr = np.concatenate([[0], np.cumsum(chips)]).astype(np.int64)
    total = int(ptr[-1])
    return TB.Table(scope, hazard, variant, "groups", k, [], list(names), np.arange(n) % k, [f"g{i // 2}" for i in range(n)],
                    [f"src{i % 2}" for i in range(n)], np.array([737000.0 + 40 * i for i in range(n)]),
                    np.asarray(chips, float), pixels, true, pred, 0.1 * pred, 0.9 * pred, 0.1 * pred,
                    np.full((n, k), 0.1), pred.copy(), np.full(n, 0.02), np.full((n, 4), np.nan), ptr,
                    np.ones(total), np.zeros(total), np.zeros((k, total)))


def stored(tmp_path, chips, events) -> tuple[fmt.ChipSet, E.Store]:
    cs = write_set(tmp_path / "chips", "set", chips)
    base = tmp_path / "base"
    base.mkdir(parents=True, exist_ok=True)
    write_json(base / "design.json", fake_design(cs, events))
    return cs, E.Store({cs.name: cs}, base)


def test_event_values_coverage_and_the_rules_of_aggregation(tmp_path, requested):
    chips, events = [], {}
    plan = {"d:A": [(-10.0, 10, True), (-12.0, 10, True), (-20.0, 40, True), (-11.0, 10, True)],     # all with cover
            "d:B": [(-10.0, 10, True), (-10.0, None, False), (-10.0, None, False), (-10.0, None, False)],
            "d:C": [(-9.0, 50, False), (-9.0, 50, False), (-9.0, None, False), (-9.0, None, False)]}
    for name, rows in plan.items():
        events[name] = []
        for j, (pre, cover, jrc) in enumerate(rows):
            arrays, meta = small_chip(name, j, pre=pre, cover=cover, jrc=jrc)
            chips.append((arrays, meta))
            events[name].append(meta["chip_id"])
    cs, store = stored(tmp_path, chips, events)
    table = fake_table(list(events), [4, 4, 4])
    r = SimpleNamespace(synthetic=True, seed=0, corpus=None)
    cov, passes = PH.hazard_covariates(r, SimpleNamespace(name="flood", hazard="flood"), table, store, S)
    assert len(requested) == 12 and set(requested) == {PH.CHIP_KEYS}
    assert cov.names == ["d:A", "d:B", "d:C"] and cov.chips.tolist() == [4, 4, 4]
    assert cov.value["pre VV median (dB)"].tolist() == [-11.5, -10.0, -9.0]          # the median of the chip medians
    assert cov.value["tree cover share"].tolist() == [0.75, 1.0, 0.0]                # the mean of the chip shares
    assert cov.value["built-up share"].tolist() == [0.0, 0.0, 1.0]
    assert cov.share["tree cover share"].tolist() == [1.0, 0.25, 0.5]
    assert cov.has("tree cover share", 0.5).tolist() == [True, False, True]          # half of the chips is enough
    assert cov.value[PH.JRC][0] == 0.25 and cov.share[PH.JRC].tolist() == [1.0, 0.25, 0.0] and math.isnan(cov.value[PH.JRC][2])
    assert cov.value[PH.LATITUDE].tolist() == pytest.approx([45.005] * 3) and cov.value[PH.CONTINENT] == ["Europe"] * 3
    assert np.isfinite(cov.value[PH.SEASON_SIN]).all()
    assert dict(passes.counts) == {"chips skipped: synthetic run: no corpus": 12}
    rows = {(x["group"], x["covariate"]): x for x in PH.coverage_rows(cov, "flood", S)}
    whole = "(every covariate in its fits)"
    assert rows["land cover", whole]["events with it"] == 2 and rows["land cover", whole]["chips with it"] == 7
    assert rows["land cover", whole]["chips"] == 12 and rows["land cover", whole]["share of events"] == pytest.approx(2 / 3)
    assert rows["water occurrence", PH.JRC]["events with it"] == 1 and rows["water occurrence", PH.JRC]["chips with it"] == 5
    assert rows["backscatter before the event", whole]["events with it"] == 3
    assert rows["terrain", whole]["events with it"] == 0 and not rows["terrain", whole]["in the fits"]
    assert rows[PH.PASS_GROUP, whole]["events with it"] == 0 and rows["position", whole]["events with it"] == 3
    out = PH.covariate_rows(cov, "flood", S)
    assert [x["event"] for x in out] == cov.names and out[1]["tree cover share"] == 1.0        # computed, not covered
    assert out[1]["chips carrying: land cover"] == 0.25 and out[2]["chips carrying: water occurrence"] == 0.0
    assert math.isnan(out[0]["HAND median (m)"]) and out[0][PH.ORBIT] == "" and out[0][PH.RELATIVE_ORBIT] == ""
    capped = PH.event_chips(store.events["d:A"], 2, 0)
    assert len(capped) == 2 and capped == PH.event_chips(store.events["d:A"], 2, 0) and capped == sorted(capped)
    assert PH.event_chips(store.events["d:A"], 0, 0) == [0, 1, 2, 3] == PH.event_chips(store.events["d:A"], 9, 0)


def test_aggregation_takes_the_most_frequent_category_and_breaks_ties_by_name():
    per = [{PH.ORBIT: "descending", "tree cover share": 0.2, PH.PASS_DAYS: 1.0},
           {PH.ORBIT: "ascending", "tree cover share": 0.4, PH.PASS_DAYS: 9.0},
           {PH.ORBIT: "descending", PH.PASS_DAYS: 2.0}, {}]
    values, share = PH.aggregate(per, 4)
    assert values == {PH.ORBIT: "descending", "tree cover share": pytest.approx(0.3), PH.PASS_DAYS: 2.0}
    assert share == {PH.ORBIT: 0.75, "tree cover share": 0.5, PH.PASS_DAYS: 0.75}
    assert PH.aggregate(per[:2], 2)[0][PH.ORBIT] == "ascending"                      # a tie: alphabetical
    assert PH.aggregate([], 0) == ({}, {})


# ------------------------------------------------------------------------------------------- the fits
def planted(n=160, seed=3):
    rng = np.random.default_rng(seed)
    cov = PH.Covariates([f"e{i:03d}" for i in range(n)])
    cov.chips[:] = 4
    for name in PH.BACKSCATTER:
        cov.put_event(name, rng.normal(-10.0, 2.0, n), np.ones(n))
    for name in PH.GROUPS["terrain"]:
        cov.put_event(name, rng.normal(0.0, 1.0, n), np.ones(n))
    orbit = [("ascending" if rng.random() < 0.5 else "descending") for _ in range(n)]
    cov.put_event(PH.ORBIT, orbit, np.ones(n))
    groups = [f"g{i // 2}" for i in range(n)]
    base = {"source: a": (np.arange(n) % 2).astype(float), "log scored pixels": rng.normal(10.0, 1.0, n)}
    return cov, base, groups, rng, np.array([o == "ascending" for o in orbit], float)


def test_a_planted_backscatter_effect_is_recovered_and_noise_gives_nothing():
    cov, base, groups, rng, _ = planted()
    x = cov.value["pre VV median (dB)"]
    y = 0.3 * (x + 10.0) + rng.normal(0.0, 0.4, x.size)
    expected = 0.36 / (0.36 + 0.16)
    fits, coefs = PH.physics_fits(cov, base, y, groups, {**S, "all_share": 2.0},
                                  lambda *w: np.random.default_rng(0), 300, 0, "t")
    row = {(f["set"], f["covariates"]): f for f in fits}
    b = row["backscatter before the event", "set"]
    assert b["fitted"] and b["events"] == 160 and b["columns"] == 6 and b["folds"] == 5
    assert b["cross-validated R2"] == pytest.approx(expected, abs=0.1) and b["lo"] > 0.4
    assert row["backscatter before the event", "base + set"]["cross-validated R2"] > 0.5
    assert abs(row["backscatter before the event", "base"]["cross-validated R2"]) < 0.1
    t = row["terrain", "set"]
    assert t["fitted"] and -0.12 < t["cross-validated R2"] < 0.05 and t["lo"] < 0.05
    top = max((c for c in coefs if c["set"] == "backscatter before the event"),
              key=lambda c: abs(c["standardised coefficient"]))
    assert top["covariate"] == "pre VV median (dB)" and top["in the set"] and top["standardised coefficient"] > 0.6
    assert {c["covariate"] for c in coefs if c["set"] == "terrain" and not c["in the set"]} == set(base)
    for group in ("change", "land cover", "water occurrence", "position"):       # no event has them: not made
        assert [row[group, kind]["fitted"] for kind in ("base", "set", "base + set")] == [False] * 3
        assert row[group, "set"]["events"] == 0 and math.isnan(row[group, "set"]["cross-validated R2"])
    assert not row[PH.ALL + " (none)", "set"]["fitted"]
    again, _ = PH.physics_fits(cov, base, y, groups, {**S, "all_share": 2.0}, lambda *w: np.random.default_rng(0), 300, 0, "t")
    assert str(again) == str(fits)                                              # deterministic


def test_categories_become_one_column_per_value_and_their_effect_is_recovered():
    cov, base, groups, rng, asc = planted()
    cov.value[PH.PLATFORM] = ["SENTINEL-1A" if i % 3 else "SENTINEL-1B" for i in range(160)]
    cov.share[PH.PLATFORM] = np.ones(160)
    mask = np.ones(160, bool)
    x, cols = cov.columns([PH.ORBIT, PH.PLATFORM, "pre VV median (dB)"], mask)
    assert cols == ["orbit direction: ascending", "orbit direction: descending", "platform: SENTINEL-1A",
                    "platform: SENTINEL-1B", "pre VV median (dB)"]
    assert x.shape == (160, 5) and x[:, 0].tolist() == asc.tolist() and (x[:, 0] + x[:, 1] == 1).all()
    one, cols1 = cov.columns([PH.ORBIT], asc.astype(bool))                      # one value among these events
    assert cols1 == ["orbit direction: ascending"] and one.shape == (int(asc.sum()), 1)
    y = 0.8 * asc + rng.normal(0.0, 0.3, 160)
    fits, coefs = PH.physics_fits(cov, base, y, groups, S, lambda *w: np.random.default_rng(0), 300, 0, "t")
    row = {(f["set"], f["covariates"]): f for f in fits}
    p = row[PH.PASS_GROUP, "set"]
    assert p["fitted"] and p["columns"] == 4 and p["cross-validated R2"] == pytest.approx(0.64, abs=0.1)
    c = {x["covariate"]: x["standardised coefficient"] for x in coefs if x["set"] == PH.PASS_GROUP}
    assert c["orbit direction: ascending"] > 0.3 and c["orbit direction: descending"] < -0.3
    assert abs(c["platform: SENTINEL-1A"]) < 0.1
    wide = [f for f in fits if f["set"].startswith(PH.ALL)]
    assert wide[0]["set"] == f"{PH.ALL} (backscatter before the event, {PH.PASS_GROUP}, terrain)"
    assert wide[1]["columns"] == 6 + 4 + 4 and wide[1]["cross-validated R2"] > 0.4


def test_fits_use_covered_events_only_and_report_small_sets_as_not_made():
    cov, base, groups, rng, _ = planted()
    y = rng.normal(0.0, 1.0, 160)
    share = np.ones(160)
    share[:100] = 0.25                                                          # 60 events have the terrain group
    for name in PH.GROUPS["terrain"]:
        cov.share[name] = share.copy()
    cov.share["shadow share"][:] = 0.0                                          # nobody has it: left out of the group
    cov.share["pre VV spread (dB)"] = np.r_[np.ones(20), np.zeros(140)]          # 20 of 160: left out (below half)
    kept, left, mask = cov.group_plan("terrain", S)
    assert left == ["shadow share"] and len(kept) == 3 and int(mask.sum()) == 60
    kept, left, mask = cov.group_plan("backscatter before the event", S)
    assert left == ["pre VV spread (dB)"] and int(mask.sum()) == 160
    y[5] = np.nan                                                               # an event without the target
    fits, coefs = PH.physics_fits(cov, base, y, groups, S, lambda *w: np.random.default_rng(0), 100, 0, "t")
    row = {(f["set"], f["covariates"]): f for f in fits}
    assert [row["terrain", k]["events"] for k in ("base", "set", "base + set")] == [60, 60, 60]
    assert row["terrain", "set"]["columns"] == 3 and row["backscatter before the event", "set"]["events"] == 159
    assert row["backscatter before the event", "set"]["columns"] == 5
    wide = [f for f in fits if f["set"].startswith(PH.ALL)][0]
    assert "terrain" not in wide["set"] and wide["events"] == 159                # 60 of 160 is below all_share
    fits, coefs = PH.physics_fits(cov, base, y, groups, {**S, "min_fit_events": 61}, lambda *w: np.random.default_rng(0), 50, 0)
    row = {(f["set"], f["covariates"]): f for f in fits}
    assert not row["terrain", "set"]["fitted"] and row["terrain", "set"]["events"] == 60
    assert not [c for c in coefs if c["set"] == "terrain"]
    one_group = PH.physics_fits(cov, base, y, ["g"] * 160, S, lambda *w: np.random.default_rng(0), 50, 0)[0]
    assert not any(f["fitted"] for f in one_group)                              # one linked group: no folds


# ------------------------------------------------------------------------------------------- the tiles behind chips
UNIFIED = {"post_match": "first_after", "post_offset_days": 3, "archive_depth": 11, "relative_orbit": 88,
           "orbit_state": "ascending", "orbit": {"relative_orbit": 88, "orbit_state": "ascending", "platform": "SENTINEL-1A"},
           "post_pass": {"id": "x", "datetime": "2021-05-04T17:20:00Z", "platform": "SENTINEL-1A"}}


def test_pass_metadata_is_read_through_the_store_and_its_guard(tmp_path):
    root = tmp_path / "corpus"
    tiles = {"kurosiwo/open": "DEV", "kurosiwo/bare": "DEV", "kurosiwo/sealed": "T1"}
    freeze = freeze_from(root, [manifest_row(t, event=f"kurosiwo:{i}") for i, t in enumerate(tiles)], tiles)
    store = guarded_store(root, freeze)
    for t in ("kurosiwo/open", "kurosiwo/sealed"):
        store.write(t, "unified", {"post": np.zeros((2, 4, 4), np.float16)}, UNIFIED, purpose="inputs")
    reads = []
    real = store.read
    store.read = lambda tile, layer, keys=None, **kw: (reads.append((layer, keys)), real(tile, layer, keys, **kw))[1]
    r = SimpleNamespace(synthetic=False, corpus=(store, freeze))
    p = PH.Passes(r, "flood")
    got = p.of_chip({"source": "corpus:kurosiwo/open"}, 30.0)
    assert got == {PH.ORBIT: "ascending", PH.PLATFORM: "SENTINEL-1A", PH.MATCH: "first_after", PH.PASS_DAYS: 3.0,
                   PH.PASS_DEPTH: 11.0, PH.RELATIVE_ORBIT: "88", PH.PASS_HOUR: pytest.approx(17 + 20 / 60 + 2.0)}
    assert p.of_chip({"source": "corpus:kurosiwo/open"}, float("nan")).get(PH.PASS_HOUR) is None
    assert p.of_chip({"source": "corpus:kurosiwo/sealed"}, 30.0) == {}          # a sealed role: never opened
    assert p.of_chip({"source": "corpus:kurosiwo/bare"}, 30.0) == {}            # no processed radar layer
    assert p.of_chip({"source": "corpus:kurosiwo/unknown"}, 30.0) == {}         # not in the frozen manifest
    assert p.of_chip({"source": "bench:k0001"}, 30.0) == {} and p.of_chip({}, 30.0) == {}
    assert reads == [("unified", [])]                                          # metadata only, once per tile
    assert dict(p.counts) == {"tiles read": 1, "chips with pass metadata": 2, "tiles: tile withheld by the guard": 2,
                              "tiles: tile without the processed radar layer": 1,
                              "chips of a tile that was not read": 3, "chips whose source is not a corpus tile": 2}
    assert not any("kurosiwo/" in k for k in p.counts)                         # no tile identifier in a count
    unguarded = PH.Passes(SimpleNamespace(synthetic=False, corpus=(SimpleNamespace(guard=None), freeze)), "flood")
    assert unguarded.of_chip({"source": "corpus:kurosiwo/open"}, 30.0) == {}
    assert unguarded.counts["tiles: no label guard on the store"] == 1
    assert PH.tile_of({"source": "corpus:a/b"}) == "a/b" and PH.tile_of({"source": "corpus:ab"}) is None
    assert PH.pass_covariates({"post_pass": {"orbit_state": "Descending", "relative_orbit": 7, "datetime": "2021-05-04"}}) \
        == {PH.ORBIT: "descending", PH.RELATIVE_ORBIT: "7"}
    assert PH.pass_covariates({"orbit_state": "sideways", "post_offset_days": None, "platform": "unknown"}) == {}


def test_without_a_corpus_the_pass_group_is_skipped_with_a_counted_reason():
    for r, hazard, why in ((SimpleNamespace(synthetic=False, corpus=None), "flood", "no corpus root"),
                           (SimpleNamespace(synthetic=True, corpus=("never", "touched")), "flood", "synthetic run"),
                           (SimpleNamespace(synthetic=False, corpus=("never", "touched")), "fire", "not cut from")):
        p = PH.Passes(r, hazard)
        assert p.store is None and why in p.reason
        assert p.of_chip({"source": "corpus:kurosiwo/open"}, 0.0) == {} and p.of_chip({}, 0.0) == {}
        assert list(p.counts.items()) == [(f"chips skipped: {p.reason}", 2)]


# ------------------------------------------------------------------------------------------- the stage
def test_settings_and_missing_inputs(tmp_path):
    r = run_context(tmp_path)
    s = r.stage_settings("physics", PH.DEFAULTS)
    assert s["cv_folds"] == 3 and s["min_fit_events"] == 6 and s["strong_decrease_db"] == 3.0     # the synthetic layer
    assert set(PH.CATEGORIES) <= {c for g in PH.GROUPS.values() for c in g}
    assert PH.SHARES <= {c for g in PH.GROUPS.values() for c in g} and "incidence angle" in PH.NO_INCIDENCE
    with pytest.raises(ValueError, match="unknown settings"):
        PH.run(run_context(tmp_path / "bad", "r12.physics.unknown=1"), tmp_path / "bad")
    with pytest.raises(MissingInput, match="tables"):
        PH.run(r, tmp_path / "out")


def test_the_stage_end_to_end_on_a_fabricated_run(tmp_path, requested):
    r = run_context(tmp_path, "r12.variants.seeds=1", "r12.variants.arch=", "r12.variants.source=false",
                    "r12.variants.time=false", "r12.bootstrap=100", "r12.physics.min_pixels=10")
    rng = np.random.default_rng(5)
    chips, events, pre = [], {}, {}
    for i in range(24):
        name = f"d:E{i:02d}"
        pre[name] = float(rng.normal(-11.0, 2.0))
        events[name] = []
        for j in range(3):
            arrays, meta = small_chip(name, j, pre=pre[name] + 0.1 * j, cover=10 if i % 2 else 40, jrc=i < 4,
                                      times={"pre_event": "2021-07-01T05:10:00", "event": "2021-07-13T05:10:00",
                                             "post_event": f"2021-07-{14 + i % 5}T17:40:00"})
            meta["post_time"] = meta["times"]["post_event"]
            chips.append((arrays, meta))
            events[name].append(meta["chip_id"])
    cs = write_set(r.chips_root, r.scopes()[0].corpus, chips)
    r.stage_dir("base").mkdir(parents=True)
    write_json(r.stage_dir("base") / "design.json", fake_design(cs, events, k=3))
    table = fake_table(list(events), [3] * 24, k=3)
    table.true = table.pred[:, 0] * np.exp(0.4 * (np.array([pre[n] for n in events]) + 11.0) + rng.normal(0, 0.2, 24))
    table.save(r.stage_dir("tables") / "flood")
    out = tmp_path / "out"
    out.mkdir()
    res = PH.run(r, out)
    assert res["verdict"] == "indicative_reported" and set(res["checks"]) == {"R8"} and res["label_arrays_opened"] == 0
    assert len(requested) == 72 and set(requested) == {PH.CHIP_KEYS}
    why = res["why"]
    assert "incidence angle is not stored" in why and "synthetic run: no corpus" in why and "terrain" in why
    assert res["groups_without_events"]["flood"] == [PH.PASS_GROUP, "terrain"]
    assert res["summary"]["flood"]["targets"]["flood"] == {"mean chip offset": "not available"}
    cov = read_csv(out / "covariates.csv")
    assert len(cov) == 24 and cov[0]["event"] == "d:E00" and cov[0]["hazard"] == "flood" and cov[0]["chips read"] == "3"
    assert float(cov[0]["pre VV median (dB)"]) == pytest.approx(pre["d:E00"] + 0.1, abs=0.02)
    assert float(cov[0][PH.EVENT_TO_POST]) == pytest.approx(36.5) and float(cov[1][PH.EVENT_TO_POST]) == pytest.approx(60.5)
    assert float(cov[0][PH.POST_HOUR]) == pytest.approx(17 + 40 / 60 + 10.01 / 15, abs=0.01) and cov[0][PH.CONTINENT] == "Europe"
    coverage = {(x["group"], x["covariate"]): x for x in read_csv(out / "coverage.csv")}
    assert coverage["water occurrence", PH.JRC]["events with it"] == "4"          # too few for a fit
    assert coverage["acquisition", PH.LAG_DAYS]["in the fits"] == "False"
    assert coverage["acquisition", "(every covariate in its fits)"]["events with it"] == "24"
    fits = {(x["target"], x["set"], x["covariates"]): x for x in read_csv(out / "fits.csv")}
    assert {t for t, _, _ in fits} == {"event score", "absolute score"}
    b = fits["event score", "backscatter before the event", "set"]
    assert b["fitted"] == "True" and b["events"] == "24" and float(b["cross-validated R2"]) > 0.5
    assert float(fits["event score", "backscatter before the event", "base"]["cross-validated R2"]) < 0.3
    assert fits["event score", "terrain", "set"]["fitted"] == "False"
    assert fits["event score", "water occurrence", "set"]["fitted"] == "False"
    assert fits["event score", "water occurrence", "set"]["events"] == "4"
    coefs = read_csv(out / "coefficients.csv")
    assert {x["set"].split(" (")[0] for x in coefs} >= {"backscatter before the event", "land cover", PH.ALL}
    for stem in ("r2_dots", "coefficients_dots", "scatter_flood"):
        assert (out / f"{stem}.png").is_file() and (out / f"{stem}.pdf").is_file() and (out / f"{stem}.csv").is_file()
    assert PH.run(r, out)["stamp"] == res["stamp"]                               # deterministic
