"""Sentinel-1 RTC chain: items and passes, post matching, same-orbit pre and archive, statistics and quantisation,
fetch groups, and the end-to-end group fetch (fake STAC JSON, local GeoTIFFs on another grid, DONE, resume)."""
from __future__ import annotations

import time
import warnings
from datetime import date, timedelta

import numpy as np
import pytest

from inputs_fixtures import (SceneFactory, FakeSearch, archive_scene, make_corpus, s1_feature, tile_grid, utc,
                             X0, Y0)
from obsflood.config import ConfigError
from obsflood.inputs import s1rtc
from obsflood.inputs.batch import TileInfo, make_groups, salted_order
from obsflood.inputs.s1rtc import (Anchor, Network, S1Settings, archive_passes, archive_stats, boxcar_power, coverage,
                                   group_passes, normalise_item, normalise_items, other_orbit_archive,
                                   placebo_selection, post_anchor, power_to_db, rank_post, run_s1, spread_indices)
from obsflood.inputs.sign import Signer
from obsflood.io import is_done, read_json, read_jsonl, write_json
from obsflood.store import ARCHIVE_DB_RANGE, TileStore, dequantise_db, quantise_db

BOX = (9.0, 45.0, 9.01, 45.01)
COVER = {"type": "Polygon", "coordinates": [[[8.9, 44.9], [9.1, 44.9], [9.1, 45.1], [8.9, 45.1], [8.9, 44.9]]]}
ELSEWHERE = {"type": "Polygon", "coordinates": [[[20.0, 0.0], [21.0, 0.0], [21.0, 1.0], [20.0, 1.0], [20.0, 0.0]]]}
HREFS = {"vv": "vv.tif", "vh": "vh.tif"}


def item(item_id, when, orbit=117, state="descending", platform="SENTINEL-1A", geometry=COVER, **kw):
    return normalise_item(s1_feature(item_id, when, orbit=orbit, state=state, hrefs=HREFS, geometry=geometry,
                                     platform=platform, **kw))[0]


def passes_of(*items):
    return group_passes([i for i in items if i is not None])


# ------------------------------------------------------------------ items and passes
def test_items_are_validated():
    good, reason = normalise_item(s1_feature("a", utc(2021, 5, 1), orbit=117, state="descending", hrefs=HREFS,
                                             geometry=COVER))
    assert reason == "" and good.relative_orbit == 117 and good.when.tzinfo is not None
    assert normalise_item(s1_feature("b", utc(2021, 5, 1), orbit=117, state="descending", hrefs={"vv": "x"},
                                     geometry=COVER))[1] == "not_dual_pol_vv_vh"
    assert normalise_item(s1_feature("c", utc(2021, 5, 1), orbit=117, state="descending", hrefs=HREFS,
                                     geometry=COVER, mode="EW"))[1] == "not_iw"
    broken = s1_feature("d", utc(2021, 5, 1), orbit=117, state="descending", hrefs=HREFS, geometry=COVER)
    del broken["properties"]["sat:relative_orbit"]
    items, dropped = normalise_items([broken, s1_feature("e", utc(2021, 5, 1), orbit=1, state="sideways",
                                                         hrefs=HREFS, geometry=COVER)])
    assert items == [] and dropped == {"no_relative_orbit": 1, "no_orbit_state": 1}
    assert s1rtc.parse_time("2021-05-01T05:30:00.123456789Z").microsecond == 123456


def test_items_group_into_passes():
    t = utc(2021, 5, 1, 5, 30)
    passes = passes_of(item("f2", t + timedelta(seconds=25)), item("f1", t),
                       item("late", t + timedelta(minutes=15)),
                       item("b", t, platform="SENTINEL-1B"), item("asc", t, orbit=117, state="ascending"))
    assert len(passes) == 4
    first = [p for p in passes if p.platform == "SENTINEL-1A" and p.orbit_state == "descending"][0]
    assert [i.id for i in first.items] == ["f1", "f2"] and first.pass_id == "SENTINEL-1A_DES_117_20210501T053000"
    assert first.record(1.0)["items"] == ["f1", "f2"] and first.date == date(2021, 5, 1)
    assert [p.start for p in passes] == sorted(p.start for p in passes)


def test_coverage_of_item_geometries():
    half = {"type": "Polygon", "coordinates": [[[8.0, 44.0], [9.005, 44.0], [9.005, 46.0], [8.0, 46.0]]]}
    assert coverage(BOX, [item("a", utc(2021, 5, 1))]) == 1.0
    assert coverage(BOX, [item("a", utc(2021, 5, 1), geometry=half)]) == pytest.approx(0.6)   # 3 of 5 columns
    holed = {"type": "Polygon", "coordinates": [COVER["coordinates"][0],
                                                [[8.95, 44.95], [9.05, 44.95], [9.05, 45.05], [8.95, 45.05]]]}
    assert coverage(BOX, [item("a", utc(2021, 5, 1), geometry=holed)]) == 0.0
    multi = {"type": "MultiPolygon", "coordinates": [ELSEWHERE["coordinates"], COVER["coordinates"]]}
    assert coverage(BOX, [item("a", utc(2021, 5, 1), geometry=multi)]) == 1.0
    no_geometry = s1_feature("n", utc(2021, 5, 1), orbit=1, state="ascending", hrefs=HREFS, geometry=None)
    no_geometry["bbox"] = [9.0, 44.0, 9.02, 46.0]
    assert coverage(BOX, [normalise_item(no_geometry)[0]]) == 1.0


# ------------------------------------------------------------------ post date and matching
def test_post_anchor_from_manifest_rows():
    exact = post_anchor({"post_date": "2021-05-01", "note": "post_date_source=s1rtc_t2"})
    assert exact == Anchor(date(2021, 5, 1), None, False, "s1rtc_t2")
    kuro = post_anchor({"post_date": "2021-05-01", "note": "footprint_source=x;post_date_source=flood_date | extra"})
    assert kuro.approximate and kuro.source == "flood_date"
    assert post_anchor({"post_date": "2021-05-01", "note": "post_date_source=event_time"}).approximate
    product = post_anchor({"post_date": "2021-05-01", "note": "post_date_source=flood_date",
                           "s1_products": "S1A_IW_GRDH_1SDV_20210501T053012_20210501T053037_037000_045000_ABCD"})
    assert product.instant == utc(2021, 5, 1, 5, 30, 12) and not product.approximate
    assert post_anchor({"post_date": "", "note": ""}) is None
    assert post_anchor({"post_date": "not a date"}) is None
    assert post_anchor({"post_date": "2021-05-01T17:20:00Z"}).instant.hour == 17


def test_post_time_note_picks_the_pass_of_the_labelled_acquisition_among_same_day_passes():
    """Regression: the note post_time (ImpactMesh t2 instant, GEOID post file-name time) was ignored, so with two
    passes on the post day the earlier won although the labels describe the later acquisition."""
    settings = S1Settings()
    cov = lambda p: coverage(BOX, p.items)  # noqa: E731
    passes = passes_of(item("morning", utc(2023, 9, 20, 5, 30), orbit=22),
                       item("evening", utc(2023, 9, 20, 17, 10), orbit=117, state="ascending"))
    row = {"post_date": "2023-09-20", "note": "post_date_source=s1rtc_t2;post_time=2023-09-20T17:10:42.000000000"}
    anchor = post_anchor(row)
    assert anchor.instant == utc(2023, 9, 20, 17, 10, 42) and not anchor.approximate and anchor.day == date(2023, 9, 20)
    ranked = rank_post(passes, anchor, cov, settings)
    assert [(c.pass_.items[0].id, c.match) for c in ranked] == [("evening", "exact"), ("morning", "exact")]
    geoid = post_anchor({"post_date": "2023-09-20", "note": "post_date_source=file_name;post_time=2023-09-20T17:10:00"})
    assert rank_post(passes, geoid, cov, settings)[0].pass_.items[0].id == "evening"
    # without the note the earlier pass of the day wins, as before
    plain = post_anchor({"post_date": "2023-09-20", "note": "post_date_source=s1rtc_t2"})
    assert rank_post(passes, plain, cov, settings)[0].pass_.items[0].id == "morning"
    # a midnight stamp, an instant of another day or an unreadable one is not an instant
    for noted in ("2023-09-20T00:00:00", "2023-09-21T17:10:00", "garbage"):
        assert post_anchor({"post_date": "2023-09-20",
                            "note": f"post_date_source=s1rtc_t2;post_time={noted}"}).instant is None
    # an empty post_date takes the day of the noted instant; a product stamp still wins over the note
    assert post_anchor({"post_date": "", "note": "post_time=2023-09-20T17:10:00"}).day == date(2023, 9, 20)
    stamped = post_anchor({"post_date": "2023-09-20", "note": "post_time=2023-09-20T17:10:00",
                           "s1_products": "S1A_IW_GRDH_1SDV_20230920T053012_20230920T053037_037000_045000_ABCD"})
    assert stamped.instant == utc(2023, 9, 20, 5, 30, 12)
    # an approximate source with a noted instant is matched to the exact pass
    assert not post_anchor({"post_date": "2023-09-20",
                            "note": "post_date_source=event_time;post_time=2023-09-20T17:10:00"}).approximate


def test_post_pass_ranking_exact_window_and_first_after():
    settings = S1Settings()
    day = utc(2021, 5, 1, 5, 30)
    passes = passes_of(item("same", day), item("next", day + timedelta(days=1), orbit=44, state="ascending"),
                       item("evening", day + timedelta(hours=12), orbit=88, state="ascending"),
                       item("away", day, orbit=5, geometry=ELSEWHERE),
                       item("later", day + timedelta(days=5), orbit=15))
    cov = lambda p: coverage(BOX, p.items)  # noqa: E731
    ranked = rank_post(passes, Anchor(date(2021, 5, 1), None, False, ""), cov, settings)
    assert [c.match for c in ranked] == ["exact", "exact", "window"]
    assert [c.pass_.items[0].id for c in ranked] == ["same", "evening", "next"]
    instant = Anchor(date(2021, 5, 1), utc(2021, 5, 1, 17, 0), False, "s1_product")
    assert rank_post(passes, instant, cov, settings)[0].pass_.items[0].id == "evening"
    approx = rank_post(passes, Anchor(date(2021, 4, 30), None, True, "flood_date"), cov, settings)
    assert approx[0].pass_.items[0].id == "same" and approx[0].match == "first_after"
    assert [c.offset_days for c in approx] == [1, 1, 2, 6]
    assert rank_post(passes, Anchor(date(2021, 3, 1), None, False, ""), cov, settings) == []
    assert rank_post(passes, Anchor(date(2021, 3, 1), None, True, ""), cov, settings) == []


def test_approximate_post_dates_take_a_pass_on_or_after_the_date_first():
    """Regression: for an approximate date d (Kuro Siwo flood_date, GEOID event_time) the earliest covering pass in
    [d - 1, d + 12] won, so an evening pass of d - 1 became the unified post although passes of d and later covered
    the tile. A pass before d is now a fallback only, labelled 'before_date'."""
    settings = S1Settings()
    cov = lambda p: coverage(BOX, p.items)  # noqa: E731
    kuro = Anchor(date(2019, 11, 13), None, True, "flood_date")
    evening = item("evening", utc(2019, 11, 12, 17, 5), orbit=117, state="ascending")
    morning = item("morning", utc(2019, 11, 14, 5, 5), orbit=22)
    later = item("later", utc(2019, 11, 18, 17, 5), orbit=44, state="ascending")
    ranked = rank_post(passes_of(evening, morning, later), kuro, cov, settings)
    assert [(c.pass_.items[0].id, c.match, c.offset_days) for c in ranked] == [
        ("morning", "first_after", 1), ("later", "first_after", 5), ("evening", "before_date", -1)]
    only = rank_post(passes_of(evening, later), Anchor(date(2019, 11, 13), None, True, "event_time"), cov,
                     S1Settings(approx_post_days=(-1, 3)))
    assert [(c.pass_.items[0].id, c.match, c.offset_days) for c in only] == [("evening", "before_date", -1)]
    # the day of the date beats the evening before (2021-07-15: 07-14 17:00 asc, 07-15 05:00 desc, 07-20)
    july = passes_of(item("eve", utc(2021, 7, 14, 17, 0), orbit=15, state="ascending"),
                     item("day", utc(2021, 7, 15, 5, 0), orbit=139), item("week", utc(2021, 7, 20, 5, 0), orbit=66))
    first = rank_post(july, Anchor(date(2021, 7, 15), None, True, "flood_date"), cov, settings)[0]
    assert (first.pass_.items[0].id, first.match, first.offset_days) == ("day", "first_after", 0)
    # inside each group a pass covering min_coverage first; a partial pass on d still beats a full one of d - 1
    sliver = {"type": "Polygon", "coordinates": [[[8.0, 44.0], [9.002, 44.0], [9.002, 46.0], [8.0, 46.0]]]}
    mixed = passes_of(item("full_before", utc(2021, 7, 14, 17, 0), orbit=15, state="ascending"),
                      item("part_day", utc(2021, 7, 15, 5, 0), orbit=139, geometry=sliver),
                      item("full_later", utc(2021, 7, 18, 5, 0), orbit=66))
    order = rank_post(mixed, Anchor(date(2021, 7, 15), None, True, "flood_date"), cov, settings)
    assert [c.pass_.items[0].id for c in order] == ["full_later", "part_day", "full_before"]
    assert order[1].coverage == pytest.approx(0.2)


def test_archive_same_orbit_span_gap_and_distinct_dates():
    settings = S1Settings(archive_months=6, archive_gap_days=30)
    post_day = utc(2021, 5, 1)
    items = [item("post", post_day), item("gap", post_day - timedelta(days=12)),
             item("other", post_day - timedelta(days=40), orbit=44, state="ascending"),
             item("asc117", post_day - timedelta(days=41), orbit=117, state="ascending"),
             item("old", post_day - timedelta(days=200))]
    for k in range(14):
        items.append(item(f"a{k}", post_day - timedelta(days=31 + 12 * k)))
    items.append(item("dup", post_day - timedelta(days=31, hours=-6), platform="SENTINEL-1B"))   # same date
    passes = passes_of(*items)
    post = [p for p in passes if p.items[0].id == "post"][0]
    cov = lambda p: coverage(BOX, p.items)  # noqa: E731
    archive = archive_passes(passes, post, cov, settings)
    days = [(post.date - p.date).days for p in archive]
    assert days == sorted(days, reverse=True) and min(days) == 31 and max(days) <= settings.archive_span_days
    assert len({p.date for p in archive}) == len(archive) == 13           # 31 + 12 k <= 183 days
    ids = {p.items[0].id for p in archive}
    assert not ids & {"gap", "other", "asc117", "old"} and archive[-1].items[0].id in ("a0", "dup")
    key, other = other_orbit_archive(passes, post, cov, settings)
    assert key == (44, "ascending") and [p.items[0].id for p in other] == ["other"]
    loose = archive_passes(passes, post, cov, S1Settings(archive_months=6, same_orbit=False))
    assert {"other", "asc117"} <= {p.items[0].id for p in loose}


def test_wrong_orbit_archive_prefers_an_orbit_that_covers_the_tile():
    """Regression: the placebo orbit was the one with most dates, so an orbit grazing the tile at its swath edge
    (coverage 0.2) beat an orbit covering it fully with one date fewer, and won ties by the smaller orbit number."""
    settings = S1Settings(archive_months=6, archive_gap_days=30)
    post_day = utc(2021, 5, 1)
    sliver = {"type": "Polygon", "coordinates": [[[8.0, 44.0], [9.002, 44.0], [9.002, 46.0], [8.0, 46.0]]]}
    cov = lambda p: coverage(BOX, p.items)  # noqa: E731

    def site(full_dates):
        items = [item("post", post_day)]
        items += [item(f"edge{k}", post_day - timedelta(days=31 + 12 * k, hours=12), orbit=66, state="ascending",
                       geometry=sliver) for k in range(12)]
        items += [item(f"full{k}", post_day - timedelta(days=33 + 12 * k), orbit=139) for k in range(full_dates)]
        passes = passes_of(*items)
        return passes, [p for p in passes if p.items[0].id == "post"][0]

    for full_dates in (11, 12):                                  # one date fewer, then a tie on dates
        passes, post = site(full_dates)
        key, other = other_orbit_archive(passes, post, cov, settings)
        assert key == (139, "descending") and len(other) == full_dates, full_dates
    passes, post = site(0)                                       # the grazing orbit is still the only other one
    assert other_orbit_archive(passes, post, cov, settings)[0] == (66, "ascending")


def test_placebo_subset_comes_from_the_frozen_scope_not_from_the_run(tmp_path):
    """Regression: the placebo subset was drawn from the run's tiles (after --datasets, --limit and the native-layer
    filter), so differently filtered fetches selected different tiles and their union kept growing."""
    from helpers import freeze_from, manifest_row
    tiles = [f"{d}/t{i:02d}" for d in ("impactmesh", "kurosiwo") for i in range(15)]
    roles = {t: "QUARANTINE" if t.endswith("t00") else "DEV" for t in tiles}
    freeze = freeze_from(tmp_path / "corpus", [manifest_row(t, event=t.replace("/", ":")) for t in tiles], roles,
                         pilot=set(tiles[::2]) | {"kurosiwo/t01"})
    settings = S1Settings(placebo_orbit_tiles=5)
    chosen = placebo_selection(freeze, "pilot", settings)
    dev = freeze.tiles("DEV", "pilot")
    assert chosen == set(salted_order(dev, settings.placebo_salt)[:5]) and chosen <= set(dev)
    assert placebo_selection(freeze, "dev", settings) == set(salted_order(freeze.tiles("DEV", "dev"),
                                                                          settings.placebo_salt)[:5])
    assert placebo_selection(freeze, "pilot", S1Settings()) == set()


def test_spread_indices_keep_first_and_latest():
    assert spread_indices(30, 12) == sorted(set(spread_indices(30, 12))) and len(spread_indices(30, 12)) == 12
    assert spread_indices(30, 12)[0] == 0 and spread_indices(30, 12)[-1] == 29
    assert spread_indices(5, 12) == [0, 1, 2, 3, 4] and spread_indices(5, 1) == [4]
    assert spread_indices(0, 3) == [] and spread_indices(4, 0) == []
    for n in range(2, 40):
        for k in range(2, n):
            assert len(spread_indices(n, k)) == k


# ------------------------------------------------------------------ radiometry
def test_boxcar_power_is_nan_aware_and_keeps_validity():
    power = np.full((2, 7, 7), 0.1, np.float32)
    assert np.allclose(boxcar_power(power, 5), 0.1)
    power[0, 3, 3] = np.nan
    power[0, 3, 4] = 1.0
    out = boxcar_power(power, 3)
    assert np.isnan(out[0, 3, 3]) and out[0, 2, 3] == pytest.approx((7 * 0.1 + 1.0) / 8)
    assert np.allclose(out[1], 0.1) and out[0, 0, 0] == pytest.approx(0.1)
    assert np.array_equal(boxcar_power(power, 1), power, equal_nan=True)


def test_power_to_db_and_archive_stats_match_numpy():
    assert np.allclose(power_to_db(np.array([0.1, 1e-9], np.float32)), [-10.0, -60.0], atol=1e-4)
    assert np.isnan(power_to_db(np.array([0.0, -1.0, np.nan]))).all()
    rng = np.random.default_rng(0)
    frames = rng.normal(-12.0, 2.0, (9, 2, 6, 5)).astype(np.float32)
    frames[2, 0, 1, 1] = np.nan                                   # VV missing: the frame drops at that pixel
    frames[:, :, 4, 4] = np.nan                                   # never valid
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats, depth = archive_stats(frames)
    assert stats.shape == (5, 2, 6, 5) and depth.dtype == np.uint8
    assert depth[0, 0] == 9 and depth[1, 1] == 8 and depth[4, 4] == 0 and np.isnan(stats[:, :, 4, 4]).all()
    pixel = np.delete(frames[:, :, 1, 1], 2, axis=0)
    expected = [pixel.mean(0), pixel.std(0), *np.percentile(pixel, [10, 50, 90], axis=0)]
    assert np.allclose(stats[:, :, 1, 1], np.stack(expected), atol=1e-5)
    assert np.allclose(stats[0, :, 0, 0], frames[:, :, 0, 0].mean(0), atol=1e-5)
    empty, none = archive_stats(np.zeros((0, 2, 3, 3), np.float32))
    assert np.isnan(empty).all() and none.max() == 0
    with pytest.raises(ValueError):
        archive_stats(np.zeros((3, 3, 3), np.float32))


def test_archive_quantiles_equal_nanpercentile_and_are_vectorised():
    """Regression: np.nanpercentile along the frame axis loops over every pixel in Python (about 4 s for the
    256 x 256 archive grid of a 512 px tile, holding the GIL); the quantiles are now computed vectorised with the
    same 'linear' values, also for pixels with 0, 1 and 2 valid frames."""
    rng = np.random.default_rng(1)
    frames = rng.normal(-12.0, 3.0, (12, 2, 30, 40)).astype(np.float32)
    keep = rng.random((12, 30, 40)) < 0.7
    keep[:, 0] = False                                            # no valid frame
    keep[:, 1] = False
    keep[4, 1] = True                                             # one valid frame
    keep[:, 2] = False
    keep[[2, 9], 2] = True                                        # two valid frames
    frames = np.where(keep[:, None], frames, np.nan)
    frames[5, 1, 7, 7] = np.nan                                   # VH missing: the frame drops for both
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats, depth = archive_stats(frames)
    joint = np.isfinite(frames).all(axis=1)
    data = np.where(joint[:, None], frames, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN pixels
        expected = np.nanpercentile(data, [10.0, 50.0, 90.0], axis=0)
    assert (depth[0] == 0).all() and (depth[1] == 1).all() and (depth[2] == 2).all()
    assert np.array_equal(np.isnan(stats[2:]), np.isnan(expected))
    assert np.allclose(stats[2:], expected, atol=1e-5, equal_nan=True)
    assert np.allclose(stats[2:, :, 1], frames[4, :, 1][None], atol=1e-6)     # one frame: every quantile is it
    big = rng.normal(-10.0, 1.0, (12, 2, 256, 256)).astype(np.float32)
    big[3, :, :10] = np.nan
    started = time.perf_counter()
    stats, depth = archive_stats(big)
    assert time.perf_counter() - started < 1.0 and stats.shape == (5, 2, 256, 256) and depth.max() == 12


def test_archive_quantisation_round_trip():
    db = np.linspace(-29.5, 4.5, 50, dtype=np.float32).reshape(1, 2, 5, 5)
    db[0, 0, 0, 0] = np.nan
    q = quantise_db(db)
    back = dequantise_db(q)
    step = (ARCHIVE_DB_RANGE[1] - ARCHIVE_DB_RANGE[0]) / 254.0
    assert q[0, 0, 0, 0] == 255 and np.isnan(back[0, 0, 0, 0])
    assert np.nanmax(np.abs(back - db)) <= step / 2 + 1e-5


# ------------------------------------------------------------------ groups and settings
def test_fetch_groups_split_events_into_blocks():
    def info(tile, event, x0):
        grid = tile_grid(x0=x0)
        return TileInfo(tile, tile.split("/")[0], event, grid, grid.lonlat_bounds())
    infos = {"kurosiwo/a": info("kurosiwo/a", "kurosiwo:1", X0), "kurosiwo/b": info("kurosiwo/b", "kurosiwo:1",
                                                                                    X0 + 2000),
             "kurosiwo/far": info("kurosiwo/far", "kurosiwo:1", X0 + 150000),
             "geoid/c": info("geoid/c", "geoid:EMSR1", X0)}
    groups = make_groups(infos, 50.0)
    assert sorted(len(g.tiles) for g in groups) == [1, 1, 2]
    pair = [g for g in groups if len(g.tiles) == 2][0]
    assert pair.tiles == ["kurosiwo/a", "kurosiwo/b"] and pair.group_id.startswith("kurosiwo_1__b")
    assert len({g.group_id for g in groups}) == 3 and make_groups(infos, 50.0)[0].group_id == groups[0].group_id
    with pytest.raises(ConfigError):
        make_groups(infos, 0)
    assert salted_order(["a", "b", "c"], "s") == salted_order(["c", "b", "a"], "s")


def test_settings_from_config_and_validation():
    from obsflood.config import load_config
    settings = S1Settings.from_config(load_config("configs/data.yaml"))
    assert settings.stats_frames == 12 and settings.placebo_orbit_tiles == 300 and settings.smooth_px == 5
    assert settings.archive_span_days == 730 and settings.post_window_days == (-1, 1)
    with pytest.raises(ConfigError):
        S1Settings.from_config(load_config("configs/data.yaml", ["inputs.s1.post_window_days=[2, 1]"]))
    with pytest.raises(ConfigError):
        S1Settings.from_config(load_config("configs/data.yaml", ["inputs.s1.archive_months=0.5"]))


# ------------------------------------------------------------------ end to end
OVERRIDES = ["inputs.s1.stats_frames=6", "inputs.s1.archive_frames=4", "inputs.s1.min_archive_frames=6",
             "inputs.s1.placebo_orbit_tiles=1", "inputs.fetch.workers=2"]


def _network(features, opener=None):
    def no_tokens(url):
        raise AssertionError("local files need no token")
    return Network(search=FakeSearch(features), signer=Signer(fetch=no_tokens, use_library=False),
                   opener=opener, sleep=lambda s: None)


def _site(tmp_path):
    factory = SceneFactory(tmp_path / "scenes")
    post = utc(2021, 5, 1, 5, 30)
    features, truth = archive_scene(factory, post=post)
    tiles = {"impactmesh/a": {"grid": tile_grid(), "event": "impactmesh:EMSR1"},
             "impactmesh/b": {"grid": tile_grid(x0=X0 + 320.0), "event": "impactmesh:EMSR1"},
             "kurosiwo/k": {"grid": tile_grid(x0=X0 + 160.0, y0=Y0 - 320.0), "event": "kurosiwo:7",
                            "post_date": "2021-04-29", "note": "post_date_source=flood_date"},
             "geoid/far": {"grid": tile_grid(x0=X0 + 100000.0), "event": "geoid:EMSR9"},
             "geoid/nodate": {"grid": tile_grid(x0=X0 + 160.0), "event": "geoid:EMSR9", "post_date": ""},
             "sen1floods11/q": {"grid": tile_grid(), "event": "sen1floods11:x", "role": "QUARANTINE"}}
    return factory, features, truth, tiles


def test_group_fetch_writes_unified_and_placebo_and_resumes(tmp_path):
    factory, features, truth, tiles = _site(tmp_path)
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES)
    network = _network(features)
    summary = run_s1(ctx, "pilot", network=network)
    store = TileStore(ctx.corpus_root)
    assert summary["ok"] == 3 and summary["failed"] == 2 and summary["errors"] == 0
    assert not store.has("sen1floods11/q", "unified")                    # QUARANTINE tiles are never fetched
    data = store.read("impactmesh/a", "unified")
    meta = data["meta"]
    assert data["post"].shape == (2, 32, 32) and data["post"].dtype == np.float16
    assert np.allclose(data["post"].astype(np.float32), [[[-20.0]], [[-26.0]]], atol=0.02)
    assert np.allclose(data["post_smooth"].astype(np.float32), [[[-20.0]], [[-26.0]]], atol=0.02)
    assert data["post_valid"].all()
    latest = truth["latest_archive"]
    assert np.allclose(data["pre"].astype(np.float32), [[[truth["archive_vv"][latest]]],
                                                        [[truth["archive_vh"][latest]]]], atol=0.02)
    assert meta["pre_pass"]["date"] == latest and meta["post_match"] == "exact"
    assert meta["relative_orbit"] == 117 and meta["orbit_state"] == "descending"
    assert meta["archive_available"] == 14 and meta["archive_depth"] == 6 and meta["archive_stored"] == 4
    assert meta["stats_dates"][-1] == latest and meta["archive_dates"][-1] == latest
    assert "S1A_gap" not in str(meta["archive_passes"]) and meta["archive_res_m"] == 20.0
    assert data["archive"].shape == (4, 2, 16, 16) and data["archive"].dtype == np.uint8
    assert data["stats"].shape == (5, 2, 16, 16) and (data["stats_depth"] == 6).all()
    days = data["archive_days"].tolist()
    assert days == sorted(days, reverse=True) and days[-1] == 31
    vv = np.array([truth["archive_vv"][d] for d in meta["stats_dates"]])
    assert np.allclose(data["stats"][0, 0].astype(np.float32), vv.mean(), atol=0.02)
    assert np.allclose(data["stats"][1, 0].astype(np.float32), vv.std(), atol=0.02)
    assert np.allclose(data["stats"][3, 0].astype(np.float32), np.median(vv), atol=0.02)
    stored = dequantise_db(data["archive"])
    expected = [truth["archive_vv"][d] for d in meta["archive_dates"]]
    assert np.allclose(stored[:, 0, 5, 5], expected, atol=0.08)
    assert meta["grid"] == tile_grid().to_dict() and meta["archive_grid"]["width"] == 16
    # the approximate Kuro Siwo flood date takes the first covering pass in [d - 1, d + 12]
    kuro = store.read("kurosiwo/k", "unified", keys=[])["meta"]
    assert kuro["post_match"] == "first_after" and kuro["post_pass"]["date"] == "2021-05-01"
    # placebo: the deterministic DEV subset gets the other orbit's archive
    placebo = [t for t in ("impactmesh/a", "impactmesh/b", "kurosiwo/k") if store.has(t, "placebo")]
    assert len(placebo) == 1
    other = store.read(placebo[0], "placebo")
    assert other["meta"]["relative_orbit"] == 44 and other["meta"]["placebo"] == "wrong_orbit"
    assert other["meta"]["placebo_coverage"] == 1.0 and other["meta"]["placebo_valid_fraction"] == 1.0
    assert np.allclose(other["stats"][0, 0].astype(np.float32), -7.0, atol=0.02)
    # final failures are recorded and their groups still finish
    errors = {r["tile"]: r for r in read_jsonl(ctx.corpus_root / "build" / "inputs_s1_errors.jsonl")}
    assert errors["geoid/far"]["reason"] == "no_post_pass" and errors["geoid/nodate"]["reason"] == "no_post_date"
    groups = sorted((ctx.local.cache_root / "inputs" / "s1").iterdir())
    assert len(groups) == 4 and all(is_done(g) for g in groups)          # geoid far is its own block
    body = network.search.bodies[0]
    assert body["collections"] == ["sentinel-1-rtc"] and body["intersects"]["type"] == "Polygon"
    start, end = body["datetime"].split("/")
    assert start <= "2019-05-01" and end >= "2021-05-02"
    assert read_json(ctx.corpus_root / "build" / "inputs_s1_summary.json")["ok"] == 3
    # a rerun skips finished groups without searching again
    again = _network(features)
    rerun = run_s1(ctx, "pilot", network=again)
    assert again.search.bodies == [] and rerun["skipped"] == 5 and rerun["ok"] == 0
    # --force rebuilds
    forced = _network(features)
    assert run_s1(ctx, "pilot", network=forced, force=True, datasets=["impactmesh"])["ok"] == 2


def test_transient_read_failures_leave_the_group_for_the_next_run(tmp_path):
    from rasterio.errors import RasterioIOError
    factory, features, truth, tiles = _site(tmp_path)
    tiles = {k: v for k, v in tiles.items() if k.startswith("impactmesh/")}
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES + ["inputs.fetch.retries=2"])
    import rasterio

    def flaky(href):
        if "arch00_vv" in str(href):
            raise RasterioIOError("HTTP response code: 503")
        return rasterio.open(href)

    summary = run_s1(ctx, "pilot", network=_network(features, opener=flaky))
    assert summary["errors"] == 2 and summary["ok"] == 0
    errors = read_jsonl(ctx.corpus_root / "build" / "inputs_s1_errors.jsonl")
    assert {e["reason"] for e in errors} == {"read"} and "503" in errors[0]["error"]
    group = next((ctx.local.cache_root / "inputs" / "s1").iterdir())
    assert not is_done(group) and (group / "errors.jsonl").read_text().count("\n") == 2
    healed = run_s1(ctx, "pilot", network=_network(features))
    assert healed["ok"] == 2 and healed["failed"] == 0 and is_done(group)


def test_scope_needs_native_layers_and_valid_roles(tmp_path):
    from obsflood.inputs.batch import scope_tiles
    factory, features, truth, tiles = _site(tmp_path)
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES)
    store = TileStore(ctx.corpus_root)
    store.path("impactmesh/b", "native").unlink()
    have, missing = scope_tiles(ctx.freeze, store, "pilot")
    assert "impactmesh/b" not in have and missing == {"impactmesh": 1} and "sen1floods11/q" not in have
    with pytest.raises(ConfigError):
        scope_tiles(ctx.freeze, store, "pilot", roles=("QUARANTINE",))
    with pytest.raises(ConfigError):
        scope_tiles(ctx.freeze, store, "everything")
    with pytest.raises(ConfigError):
        scope_tiles(ctx.freeze, store, "pilot", limit=0)


def test_empty_post_reads_fall_back_to_the_next_candidate_then_fail_as_no_coverage(tmp_path):
    factory = SceneFactory(tmp_path / "scenes")
    post = utc(2021, 5, 1, 5, 30)
    empty = factory.pair("empty", -20.0, -26.0, nodata_rows=factory.size)
    window = factory.pair("next_day", -19.0, -25.0)
    archive = [s1_feature(f"arch{i}", post - timedelta(days=31 + 12 * i), orbit=44, state="ascending",
                          hrefs=factory.pair(f"arch{i}", -9.0, -15.0), geometry=factory.geometry) for i in range(3)]
    features = [s1_feature("empty_post", post, orbit=117, state="descending", hrefs=empty, geometry=factory.geometry),
                s1_feature("window", post + timedelta(days=1), orbit=44, state="ascending", hrefs=window,
                           geometry=factory.geometry)] + archive
    tiles = {"impactmesh/a": {"grid": tile_grid(), "event": "impactmesh:EMSR1"},
             "geoid/b": {"grid": tile_grid(), "event": "geoid:EMSR2", "post_date": "2021-04-20"}}
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES)
    later = features + [s1_feature("empty_b", utc(2021, 4, 20), orbit=117, state="descending", hrefs=empty,
                                   geometry=factory.geometry)]
    summary = run_s1(ctx, "pilot", network=_network(later))
    meta = TileStore(ctx.corpus_root).read("impactmesh/a", "unified", keys=[])["meta"]
    assert meta["post_match"] == "window" and meta["post_pass"]["relative_orbit"] == 44
    assert [c["match"] for c in meta["post_candidates"]] == ["exact", "window"]
    assert meta["archive_depth"] == 3 and "shallow_archive" in meta["flags"]
    errors = read_jsonl(ctx.corpus_root / "build" / "inputs_s1_errors.jsonl")
    assert [(e["tile"], e["reason"]) for e in errors] == [("geoid/b", "no_coverage")] and summary["failed"] == 1


def test_placebo_only_reruns_keep_the_unified_layer(tmp_path):
    factory, features, truth, tiles = _site(tmp_path)
    tiles = {"impactmesh/a": tiles["impactmesh/a"]}
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES[:3] + ["inputs.s1.placebo_orbit_tiles=0"])
    run_s1(ctx, "pilot", network=_network(features))
    store = TileStore(ctx.corpus_root)
    before = store.path("impactmesh/a", "unified").stat().st_mtime_ns
    assert not store.has("impactmesh/a", "placebo")
    ctx.cfg["inputs"]["s1"]["placebo_orbit_tiles"] = 5
    rerun = run_s1(ctx, "pilot", network=_network(features))
    assert rerun["ok"] == 1 and store.has("impactmesh/a", "placebo")
    assert store.path("impactmesh/a", "unified").stat().st_mtime_ns == before
    assert run_s1(ctx, "pilot", network=_network(features))["skipped"] == 1


def test_layers_built_with_other_settings_are_rebuilt_on_resume(tmp_path):
    """Regression: resume looked only at whether a layer existed, so the full study (stats 24 / min 12 frames) kept
    the pilot's unified and placebo layers (12 / 9) on the pilot tiles. Layers record their settings digest now; a
    layer with another digest (or none) is rebuilt, its placebo with it, and DONE markers carry the digest."""
    factory, features, truth, tiles = _site(tmp_path)
    tiles = {k: tiles[k] for k in ("impactmesh/a", "impactmesh/b")}
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES[:3] + ["inputs.s1.placebo_orbit_tiles=5"])
    store = TileStore(ctx.corpus_root)
    assert run_s1(ctx, "pilot", network=_network(features))["ok"] == 2
    first = S1Settings.from_config(ctx.cfg)
    meta = store.read("impactmesh/a", "unified", keys=[])["meta"]
    assert meta["settings_fp"] == first.fingerprint("unified") and len(meta["stats_dates"]) == 6
    assert store.read("impactmesh/a", "placebo", keys=[])["meta"]["settings_fp"] == first.fingerprint("placebo")
    ctx.cfg["inputs"]["s1"]["stats_frames"] = 9                   # the full study's settings
    ctx.cfg["inputs"]["s1"]["min_archive_frames"] = 8
    second = S1Settings.from_config(ctx.cfg)
    assert second.fingerprint("unified") != first.fingerprint("unified")
    network = _network(features)
    rerun = run_s1(ctx, "pilot", network=network)
    assert rerun["ok"] == 2 and rerun["skipped"] == 0 and rerun["stale"] == 2 and network.search.bodies
    for tile in tiles:
        meta = store.read(tile, "unified", keys=[])["meta"]
        assert meta["settings_fp"] == second.fingerprint("unified") and len(meta["stats_dates"]) == 9, tile
        assert meta["min_archive_frames"] == 8 and meta["settings"]["stats_frames"] == 9
        placebo = store.read(tile, "placebo", keys=[])["meta"]
        assert placebo["settings_fp"] == second.fingerprint("placebo") and len(placebo["stats_dates"]) == 8
        assert placebo["post_pass"]["id"] == meta["post_pass"]["id"]
    again = _network(features)
    assert run_s1(ctx, "pilot", network=again)["skipped"] == 2 and again.search.bodies == []
    # a layer written before digests existed (or by older code) counts as stale
    old = store.read("impactmesh/b", "unified")
    store.write("impactmesh/b", "unified", {k: v for k, v in old.items() if k != "meta"},
                {k: v for k, v in old["meta"].items() if k != "settings_fp"})
    done = next((ctx.local.cache_root / "inputs" / "s1").iterdir()) / "DONE"
    record = read_json(done)
    record.pop("settings_fp")
    write_json(done, record)                                      # an older DONE marker
    healed = run_s1(ctx, "pilot", network=_network(features))
    assert healed["ok"] == 1 and healed["stale"] == 1 and healed["skipped"] == 1
    assert store.read("impactmesh/b", "unified", keys=[])["meta"]["settings_fp"] == second.fingerprint("unified")
    # tiles no longer selected for a placebo: a placebo of other settings goes with the rebuilt unified layer
    ctx.cfg["inputs"]["s1"]["placebo_orbit_tiles"] = 0
    ctx.cfg["inputs"]["s1"]["stats_frames"] = 7
    assert run_s1(ctx, "pilot", network=_network(features))["stale"] == 2
    assert not any(store.has(t, "placebo") for t in tiles)


def test_placebo_tiles_do_not_depend_on_dataset_filters(tmp_path):
    """Regression: per-dataset fetches each drew placebo_orbit_tiles tiles from their own tiles, so the tiles with a
    'placebo' layer depended on the fetch history; every run now fetches only the scope's frozen selection."""
    factory, features, truth, tiles = _site(tmp_path)
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES[:3] + ["inputs.s1.placebo_orbit_tiles=2"])
    store = TileStore(ctx.corpus_root)
    order = salted_order(ctx.freeze.tiles("DEV", "pilot"), "obsflood-placebo-orbit")
    chosen = set(order[:2])
    assert "kurosiwo/k" not in chosen and len(chosen & {"impactmesh/a", "impactmesh/b"}) == 1   # the design
    run_s1(ctx, "pilot", network=_network(features), datasets=["kurosiwo"])
    run_s1(ctx, "pilot", network=_network(features), datasets=["impactmesh"])
    run_s1(ctx, "pilot", network=_network(features), limit=3)
    run_s1(ctx, "pilot", network=_network(features))
    with_layer = {t for t in tiles if store.has(t, "placebo")}
    assert with_layer == chosen & {"impactmesh/a", "impactmesh/b"}
    meta = store.read(sorted(with_layer)[0], "placebo", keys=[])["meta"]
    assert meta["selection"] == {"salt": "obsflood-placebo-orbit", "tiles": 2, "scope": "pilot"}
    assert meta["placebo_coverage"] == 1.0 and meta["placebo_valid_fraction"] == 1.0


def test_a_mostly_empty_wrong_orbit_archive_is_not_written(tmp_path):
    """Regression: a wrong-orbit archive valid on a sliver of the tile was written as the placebo, so most of its
    pixels compared 'no archive' instead of 'another geometry'."""
    factory = SceneFactory(tmp_path / "scenes")
    post = utc(2021, 5, 1, 5, 30)
    edge = [s1_feature(f"S1B_edge{i:02d}", post - timedelta(days=33 + 12 * i), orbit=66, state="ascending",
                       hrefs=factory.pair(f"edge{i:02d}", -7.0, -13.0, nodata_rows=45), geometry=factory.geometry,
                       platform="SENTINEL-1B") for i in range(6)]
    features, truth = archive_scene(factory, post=post, n_other=0, extra=edge)
    tiles = {"impactmesh/a": {"grid": tile_grid(), "event": "impactmesh:EMSR1"}}
    ctx = make_corpus(tmp_path, tiles, overrides=OVERRIDES[:3] + ["inputs.s1.placebo_orbit_tiles=5"])
    summary = run_s1(ctx, "pilot", network=_network(features))
    store = TileStore(ctx.corpus_root)
    assert summary["ok"] == 1 and store.has("impactmesh/a", "unified") and not store.has("impactmesh/a", "placebo")
    record = read_json(next((ctx.local.cache_root / "inputs" / "s1").iterdir()) / "DONE")
    assert record["placebo_none"] == ["impactmesh/a"]


def test_a_crashing_worker_marks_its_tiles_and_leaves_no_done(tmp_path):
    from obsflood.inputs.batch import FetchGroup, run_groups

    def process(group, emit, stop):
        raise RuntimeError("bug in a worker")

    groups = [FetchGroup("g1", "e", (0, 0), ["kurosiwo/a", "kurosiwo/b"])]
    outcomes = run_groups("inputs_test", "test", groups, process, workers=2, cache_root=tmp_path / "cache",
                          corpus_root=tmp_path / "corpus")
    assert [(o.status, o.reason) for o in outcomes] == [("error", "worker")] * 2
    assert not is_done(tmp_path / "cache" / "inputs" / "test" / "g1")
    assert len(read_jsonl(tmp_path / "corpus" / "build" / "inputs_test_errors.jsonl")) == 2
