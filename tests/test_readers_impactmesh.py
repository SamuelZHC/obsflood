"""ImpactMesh reader: name grammar and neighbour-zone EPSG resolution, the zarr-free reader and time decoding, the
cached member index, name-only metadata for sealed codes (no tar member opened), the sealed stage of name-only tiles
(S1RTC / DEM for the label-free T1 build only, the MASK only inside a covering SealedSession), the t2 instant kept
as post_time, inputs (validity, duplicate pre, post2, dem) and MASK codes behind the guard."""
from __future__ import annotations

import tarfile

import numpy as np
import pytest

from obsflood.corpus.readers import ImpactMeshReader, SealedCodes
from obsflood.corpus.readers import impactmesh as im
from obsflood.corpus.readers.base import parse_note
from obsflood.schema import DRY, MANIFEST_COLUMNS, NEW, OLD, UNKNOWN
from obsflood.io import read_jsonl
from obsflood.store import LabelGuard, SealedAccessError
from readers_fixtures import IM_DEV_TIMES, IM_SIZE, OpenRecorder, local_paths, make_im_hf, write_store

class SealedSession:
    """A sealed T1 session as the store's LabelGuard reads it (roles, covers(tile), session_id): the interface of the
    round-2 SealedSession (legacy/round4/obsflood/seal/final.py), whose sealed read is archived."""

    roles = frozenset({"T1"})

    def __init__(self, tiles, session_id: str = "seal-test"):
        self._tiles = frozenset(str(t) for t in tiles)
        self.session_id = session_id

    def covers(self, tile: str) -> bool:
        return str(tile) in self._tiles

    def __len__(self) -> int:
        return len(self._tiles)


DEV_A = [f"EMSR700_1_33TWL_x{500005 + 2560 * k}_y4800005" for k in range(2)]
NEIGHBOUR = "EMSR287_5_32UQA_x292605_y5594015"           # MGRS zone 32, data in zone 33
DUP_TIME = "EMSR703_1_33TWL_x510245_y4800005"
DUP_BANDS = "EMSR704_1_33TWL_x512805_y4800005"
NO_T2 = "EMSR705_1_33TWL_x515365_y4800005"
KURO_TEST = "EMSR321_2_16PDV_x500005_y1700005"           # a name-only code (Kuro TEST)
GEOID_SEALED = "EMSR864_1_38KQE_x700005_y7600005"        # a name-only code (GEOID reserved)
HOLD = "EMSR860_2_29UNU_x505125_y5900005"
SPLITS = {"train": DEV_A + [NEIGHBOUR, GEOID_SEALED, DUP_TIME], "val": [DUP_BANDS],
          "test": [NO_T2, KURO_TEST, HOLD], "holdout": [KURO_TEST, HOLD]}
TIMES = {"EMSR700": IM_DEV_TIMES, "EMSR287": IM_DEV_TIMES, "EMSR704": IM_DEV_TIMES,
         "EMSR703": [IM_DEV_TIMES[1], *IM_DEV_TIMES[1:]],
         "EMSR705": [*IM_DEV_TIMES[:2], "", IM_DEV_TIMES[3]],
         "EMSR860": ["2025-12-20T06:00:00", "2026-01-20T06:00:00", "2026-01-31T06:00:00", ""]}


@pytest.fixture(scope="module")
def hf_tree(tmp_path_factory):
    base = tmp_path_factory.mktemp("impactmesh")
    hf = make_im_hf(base, SPLITS, TIMES, sealed=(KURO_TEST, GEOID_SEALED),
                    tile_kwargs={DUP_BANDS: {"duplicate_bands": True}})
    return base, hf


def make_reader(base, hf, sealed=None):
    local = local_paths(base, {"impactmesh_hf": hf})
    return ImpactMeshReader(local, {}, sealed or SealedCodes.defaults())


def sealed_offsets(reader) -> set:
    out = set()
    for split in im.IM_SPLITS:
        for mod in ("S1RTC", "DEM", "MASK"):
            for pid, (offset, _size) in reader.index(split, mod).items():
                if pid in (KURO_TEST, GEOID_SEALED):
                    out.add((str(reader.root / split / f"{mod}.tar"), offset))
    return out


class MemberLog:
    def __init__(self, monkeypatch):
        self.opened = []
        original = im.MemberFile

        class Spy(original):
            def __init__(inner, path, offset, size):
                self.opened.append((str(path), int(offset)))
                super().__init__(path, offset, size)
        monkeypatch.setattr(im, "MemberFile", Spy)
        self.extracted = []
        original_extract = tarfile.TarFile.extractfile

        def spy(tar, member):
            self.extracted.append(member)
            return original_extract(tar, member)
        monkeypatch.setattr(tarfile.TarFile, "extractfile", spy)


# ------------------------------------------------------------------ names and zones
def test_patch_names_and_neighbour_zone_resolution():
    p = im.parse_patch_id("EMSR424_2_38KRF_x203695_y8057825")
    assert (p["event"], p["aoi"], p["mgrs"], p["mgrs_epsg"]) == ("EMSR424", 2, "38KRF", 32738)
    for bad in ("EMSR424_2_38IRF_x1_y2", "EMSR424_38KRF_x1_y2", "emsr424_2_38KRF_x1_y2", "EMSR424_2_61KRF_x1_y2"):
        with pytest.raises(ValueError):
            im.parse_patch_id(bad)
    observed = {"EMSR243_4_19QHA_x199655_y2014075": 32620, NEIGHBOUR: 32633,
                "EMSR419_5_40RHP_x264775_y2801365": 32641, "EMSR184_2_55HEC_x543495_y6273855": 32755,
                "EMSR848_4_48QYD_x755655_y1833965": 32648}
    assert im.resolve_epsgs(observed) == observed
    counts = im.crs_resolution(observed)
    assert (counts["name_zone"], counts["east_neighbour"], counts["tiles"]) == (2, 3, 5)
    crs, (x0, y0, x1, y1) = im.name_bounds("EMSR424_2_38KRF_x203695_y8057825")
    assert crs == "EPSG:32739" and (x1 - x0, y1 - y0) == (3 * 2560.0, 3 * 2560.0)
    bad = "EMSR700_1_33TAL_x500005_y4800005"                     # column A is not a zone-33 letter
    with pytest.raises(ValueError, match="not resolved from the name"):
        im.resolve_epsgs([bad])
    assert im.resolve_epsgs([bad], strict=False) == {bad: None}


# ------------------------------------------------------------------ zarr reader
def test_zarr_reader_chunks_times_and_band_checks(tmp_path):
    rng = np.random.default_rng(1)
    bands = rng.normal(-10, 2, (4, 2, 40, 30)).astype(np.float32)
    times = ["2021-01-05T05:12:33", "2021-02-01T05:12:40", "", "2021-03-01T05:13:00"]
    a = write_store(tmp_path / "a.zarr.zip", bands, times, compressor="zlib", chunks=(1, 2, 16, 16))
    b = write_store(tmp_path / "b.zarr.zip", bands, times, compressor=None, consolidated=False, x=np.arange(30.0),
                    y=np.arange(40.0), epsg=32633)
    for path in (a, b):
        got, decoded, meta = im.read_im_zarr(path)
        assert np.array_equal(got, bands) and decoded == times and meta["band_names"] == ["VV", "VH"]
    assert im.read_im_zarr(b)[2]["epsg"] == 32633 and im.read_im_zarr(a)[2]["epsg"] is None
    c = write_store(tmp_path / "c.zarr.zip", bands, times, time_array=False)
    assert im.read_im_zarr(c)[1] == times and im.read_im_zarr(c)[2]["time_source"] == "attrs_datetime"
    assert im.decode_times(np.asarray([0, 31]), {"units": "days since 2020-01-01"}) == \
        ["2020-01-01T00:00:00", "2020-02-01T00:00:00"]
    with pytest.raises(ValueError):
        im.decode_times(np.asarray([0]), {"units": "days since 1990-01-01"})       # outside the year guard
    with pytest.raises(ValueError):
        im.decode_times(np.asarray(["2021-01-01T00:00:00+02:00"], dtype=object))   # non-UTC offset
    meta = im.read_im_metadata(a)
    assert meta["times"] == times and meta["bands_info"]["shape"] == [4, 2, 40, 30]
    info = {"dtype": "<f4", "fill_value": "NaN"}
    im.check_bands(info, {"units": "dB"}, "x")
    for attrs, match in (({"units": "linear power"}, "units"), ({"scale_factor": 0.1}, "CF-packed"),
                         ({"valid_min": -50}, "CF-masked")):
        with pytest.raises(ValueError, match=match):
            im.check_bands(info, attrs, "x")
    with pytest.raises(ValueError, match="dtype"):
        im.check_bands({"dtype": "<i2", "fill_value": 0}, {}, "x")
    with pytest.raises(ValueError, match="not NaN"):
        im.check_bands({"dtype": "<f4", "fill_value": None}, {}, "x")


# ------------------------------------------------------------------ discovery
def test_discovery_rows_name_only_codes_and_member_cache(hf_tree, monkeypatch):
    base, hf = hf_tree
    reader = make_reader(base, hf)
    log = MemberLog(monkeypatch)
    opened = OpenRecorder(monkeypatch)
    rows = {r["native_id"]: r for r in reader.discover()}
    assert set(rows) == {p for s in ("train", "val", "test") for p in SPLITS[s]} and reader.errors == []
    for row in rows.values():
        assert set(row) == set(MANIFEST_COLUMNS) and row["asserts"] == "DON" and row["label_source"] == "cems_mixed"
    dev = rows[DEV_A[0]]
    assert dev["event_id"] == "impactmesh:EMSR700" and dev["emsr"] == "EMSR700" and dev["aoi"] == "EMSR700_1"
    assert dev["post_date"] == "2021-06-01" and dev["pre_dates"] == "2021-04-20;2021-05-20"
    assert dev["crs"] == "EPSG:32633" and dev["transform"].split(";")[2] == repr(500000.0)
    assert parse_note(dev["note"])["post2_date"] == "2021-06-15" and dev["official_split"] == "train"
    assert rows[NEIGHBOUR]["crs"] == "EPSG:32633"                        # the zone east of its MGRS square
    assert rows[DUP_TIME]["pre_dates"] == "2021-05-20"                   # t0 repeats t1: dropped
    assert parse_note(rows[NO_T2]["note"])["EXCLUDED"] == "no_post_time" and rows[NO_T2]["post_date"] == ""
    assert rows[HOLD]["official_split"] == "holdout" and rows[HOLD]["part"] == "test"
    kuro = rows[KURO_TEST]
    assert parse_note(kuro["note"]) == {"footprint": "name_bounds_padded", "name_only": "1",
                                        "post_date_source": "catalogue"}
    assert kuro["post_date"] == "2018-10-06" and kuro["crs"] == "EPSG:32616" and kuro["official_split"] == "holdout"
    assert rows[GEOID_SEALED]["post_date"] == "" and rows[GEOID_SEALED]["crs"] == "EPSG:32738"
    # sealed tiles: no member window and no GDAL read of theirs; members are never read through tarfile
    assert not set(log.opened) & sealed_offsets(reader) and log.extracted == []
    assert not opened.paths
    assert len(log.opened) == len(rows) - 2
    caches = {p.name for p in (base / "cache" / "impactmesh").iterdir()}
    assert {"test_S1RTC.json", "train_S1RTC.json", "val_S1RTC.json"} <= caches
    monkeypatch.setattr(tarfile, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("tar scanned")))
    again = {r["native_id"]: r for r in make_reader(base, hf).discover()}       # the cached index serves
    assert again[DEV_A[0]] == dev


def test_split_lists_are_strict(tmp_path):
    hf = tmp_path / "hf"
    for split, ids in {"train": [DEV_A[0]], "val": [DEV_A[0]], "test": [HOLD], "holdout": [HOLD]}.items():
        path = hf / im.IM_SPLIT_FILES[split]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{ids[0]}\n")
    with pytest.raises(ValueError, match="share"):
        im.read_split_lists(hf)
    (hf / im.IM_SPLIT_FILES["val"]).write_text(f"{DEV_A[1]}\n")
    (hf / im.IM_SPLIT_FILES["holdout"]).write_text(f"{DEV_A[1]}\n")
    with pytest.raises(ValueError, match="outside the test list"):
        im.read_split_lists(hf)


# ------------------------------------------------------------------ inputs
def test_inputs_validity_pre_post2_and_dem(hf_tree):
    base, hf = hf_tree
    reader = make_reader(base, hf)
    rows = {r["native_id"]: r for r in reader.discover()}
    inputs = reader.load_inputs(rows[DEV_A[0]])
    assert inputs.post.shape == (2, IM_SIZE, IM_SIZE) and inputs.pre.shape == (2, 2, IM_SIZE, IM_SIZE)
    assert inputs.pre_dates == ["2021-04-20", "2021-05-20"] and inputs.post_date == "2021-06-01"
    valid = inputs.valid
    assert not valid[0, :5].any() and not valid[1, :5].any() and not valid[2, 0] and valid[2, 1]
    assert inputs.meta["implausible_db_pixels"]["event"] == 1
    assert np.nanmean(inputs.post[0, 100:140]) < np.nanmean(inputs.pre[1][0, 100:140]) - 5   # flood dark at t2
    assert inputs.extra["post2"].shape == (2, IM_SIZE, IM_SIZE)
    assert np.isnan(inputs.extra["dem"][0, 0]) and inputs.extra["dem"][5, 5] == 120.0
    assert inputs.grid.crs == "EPSG:32633" and inputs.meta["checks"]["dem_grid_offset_px"] == 0.0
    same_time = reader.load_inputs(rows[DUP_TIME])
    assert same_time.pre.shape[0] == 1 and same_time.meta["notes"]["pre_duplicate"] == "same_time"
    equal = reader.load_inputs(rows[DUP_BANDS])
    assert equal.pre.shape[0] == 1 and equal.pre_dates == ["2021-05-20"]
    assert equal.meta["notes"]["pre_duplicate"] == "equal_bands"
    hold = reader.load_inputs(rows[HOLD])
    assert "post2" not in hold.extra                                     # t3 NaT: no second post image
    with pytest.raises(ValueError, match="t2"):
        reader.load_inputs(rows[NO_T2])
    assert reader.load_inputs(rows[NEIGHBOUR]).grid.crs == "EPSG:32633"


def test_name_only_tiles_are_never_opened(hf_tree, monkeypatch):
    base, hf = hf_tree
    reader = make_reader(base, hf)
    rows = {r["native_id"]: r for r in reader.discover()}
    log = MemberLog(monkeypatch)
    opened = OpenRecorder(monkeypatch)
    for pid in (KURO_TEST, GEOID_SEALED):
        with pytest.raises(SealedAccessError):
            reader.load_inputs(rows[pid])
        allowing = LabelGuard({rows[pid]["tile_id"]: "DEV"})
        with pytest.raises(SealedAccessError, match="name-only"):
            reader.load_labels(rows[pid], allowing)
    assert log.opened == [] and opened.paths == [] and log.extracted == []


# ------------------------------------------------------------------ labels
def test_mask_codes_and_unknown_codes(hf_tree, tmp_path):
    base, hf = hf_tree
    reader = make_reader(base, hf)
    rows = {r["native_id"]: r for r in reader.discover()}
    guard = LabelGuard({r["tile_id"]: "DEV" for r in rows.values()})
    labels = reader.load_labels(rows[DEV_A[0]], guard)
    assert (labels.label[:40] == OLD).all() and (labels.label[100:140] == NEW).all()
    assert (labels.label[-4:] == UNKNOWN).all() and (labels.label[40:100] == DRY).all()
    assert labels.meta["code_counts"][-1] == 4 * IM_SIZE and labels.label_source == "cems_mixed"
    name, size = reader.raw_label_source(rows[DEV_A[0]])               # the MASK member's index entry only
    assert name == f"train/MASK.tar:{DEV_A[0]}" and size > 0
    with pytest.raises(SealedAccessError):
        reader.load_labels(rows[DEV_A[0]], LabelGuard({rows[DEV_A[0]]["tile_id"]: "QUARANTINE"}))
    bad = "EMSR706_1_33TWL_x517925_y4800005"
    hf2 = make_im_hf(tmp_path, {"train": [bad], "val": [], "test": [], "holdout": []},
                     {"EMSR706": IM_DEV_TIMES}, tile_kwargs={bad: {"mask_code": 3}})
    other = make_reader(tmp_path, hf2)
    row = next(other.discover())
    with pytest.raises(ValueError, match="unregistered label codes \\[3\\]"):
        other.load_labels(row, LabelGuard({row["tile_id"]: "DEV"}))


# ------------------------------------------------------------------ the sealed stage of name-only tiles
def test_name_only_tile_opens_only_in_the_sealed_stage(tmp_path, monkeypatch):
    """A name-only (Kuro TEST) tile whose members hold real bytes: refused everywhere outside the sealed stage
    (before any member opens); its S1RTC and DEM open for the label-free T1 build (sealed_inputs), never its MASK;
    the MASK decodes only inside a SealedSession covering the T1 tile, and that read is logged."""
    pid = "EMSR445_1_33TWL_x500005_y4800005"
    hf = make_im_hf(tmp_path, {"train": [], "val": [], "test": [pid], "holdout": []}, {"EMSR445": IM_DEV_TIMES})
    reader = make_reader(tmp_path, hf)
    row = next(reader.discover())
    tile = row["tile_id"]
    assert parse_note(row["note"])["name_only"] == "1"
    mask = (str(reader.root / "test" / "MASK.tar"), reader.index("test", "MASK")[pid][0])
    log = MemberLog(monkeypatch)
    opened = OpenRecorder(monkeypatch)
    access = tmp_path / "access.jsonl"
    with pytest.raises(SealedAccessError):
        reader.load_inputs(row)
    for modality in ("MASK", "S1RTC", "DEM"):
        with pytest.raises(SealedAccessError, match="name-only"):
            reader.member("test", modality, pid)
    for guard in (LabelGuard({tile: "T1"}, access_log=access),                              # no session
                  LabelGuard({tile: "T1"}, access_log=access, session=SealedSession(["impactmesh/x"])),
                  LabelGuard({tile: "DEV"}, access_log=access, session=SealedSession([tile]))):
        with pytest.raises(SealedAccessError):
            reader.load_labels(row, guard)
    assert log.opened == [] and opened.paths == [] and not read_jsonl(access)
    assert reader.label_source_exists(row) and log.opened == [] and opened.paths == []     # existence only
    reader.sealed_inputs = True                                     # the label-free T1 build of the sealed stage
    inputs = reader.load_inputs(row)
    assert inputs.post.shape == (2, IM_SIZE, IM_SIZE) and inputs.post_date == IM_DEV_TIMES[2][:10]
    assert inputs.grid.to_dict() == im.name_grid(pid, im.resolve_epsg(pid)).to_dict()
    assert mask not in log.opened and not opened.any("MASK") and opened.any("DEM")
    session = SealedSession([tile], session_id="sealed-1")
    labels = reader.load_labels(row, LabelGuard({tile: "T1"}, access_log=access, session=session))
    assert (labels.label[:40] == OLD).all() and (labels.label[100:140] == NEW).all()
    assert opened.any("MASK") and [(e["tile"], e["session"]) for e in read_jsonl(access)] == [(tile, "sealed-1")]


def test_post_time_keeps_the_t2_instant(hf_tree):
    """The manifest keeps the t2 acquisition instant (note post_time) next to its day, for the same-day pass choice
    of the unified chain; rows without t2 and name-only rows carry none."""
    base, hf = hf_tree
    rows = {r["native_id"]: r for r in make_reader(base, hf).discover()}
    note = parse_note(rows[DEV_A[0]]["note"])
    assert note["post_time"] == IM_DEV_TIMES[2] and rows[DEV_A[0]]["post_date"] == IM_DEV_TIMES[2][:10]
    assert parse_note(rows[HOLD]["note"])["post_time"] == "2026-01-31T06:00:00"
    assert "post_time" not in parse_note(rows[NO_T2]["note"]) and "post_time" not in parse_note(rows[KURO_TEST]["note"])


def test_prepare_workers_indexes_the_needed_tars_once(tmp_path):
    """The build calls prepare_workers in the main process: the tars its rows open are indexed there once, so the
    worker processes load the cached index instead of each indexing the same tar (and logging it)."""
    base = tmp_path / "im"
    hf = make_im_hf(base, SPLITS, TIMES, sealed=(KURO_TEST, GEOID_SEALED))
    reader = make_reader(base, hf)
    rows = [r for r in reader.discover() if r["native_id"] not in (KURO_TEST, GEOID_SEALED)]
    for cache in reader.cache_dir.glob("*.json"):
        cache.unlink()
    reader = make_reader(base, hf)                                # a fresh process: nothing indexed in memory
    split = reader.membership()[rows[0]["native_id"]][0]
    reader.prepare_workers([rows[0]], inputs=True, labels=False)
    assert sorted(p.name for p in reader.cache_dir.glob("*.json")) == [f"{split}_DEM.json", f"{split}_S1RTC.json"]
    reader.prepare_workers([rows[0]], inputs=False, labels=True)
    assert (reader.cache_dir / f"{split}_MASK.json").is_file()
