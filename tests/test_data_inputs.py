"""data.inputs, data.normalize and data.sampler: channels, layer filtering, archive upsampling, NaN handling, the
auxiliary arrays (VH d', geom, absolute DEM), the landcover group (one-hot, nearest fill), normalisation statistics
and their JSON round trip, dataset-balanced sampling."""


from __future__ import annotations


import numpy as np


import pytest


from helpers import grid_dict


from data_fixtures import BRIGHT, DRY_DB, FLOOD, LAKE, LANDCOVER, WATER_DB, build_store, geom_bits, worldcover


from obsflood.data import inputs as di


from obsflood.schema import COVER_UNKNOWN, OBS_EXCLUDED


from obsflood.store import TileStore


NO_LANDCOVER = "sen1floods11/bol_1"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    freeze, store, tiles = build_store(root, skip={"impactmesh/EMSR2_1": ["derived", "terrain"],
                                                   "kurosiwo/3_1": ["unified"], NO_LANDCOVER: ["landcover"]})
    return freeze, store, tiles


def test_channel_names_and_required_layers():
    assert di.channel_names(["post", "pre"]) == ["post_VV", "post_VH", "pre_VV", "pre_VH"]
    assert len(di.channel_names(["post", "pre", "archive", "terrain", "optical"])) == 18
    assert di.group_slices(["post", "archive"]) == {"post": slice(0, 2), "archive": slice(2, 6)}
    from obsflood.models.common import DEFAULT_NAMES
    assert {g: tuple(n) for g, n in DEFAULT_NAMES.items()} == di.CHANNELS       # the models parse these names
    assert di.required_layers(["post", "pre"], "native") == ["native", "labels"]
    assert di.required_layers(["post", "archive"], "native", labels=False) == ["native", "unified"]
    assert di.required_layers(["post"], "unified", {"dem_abs", "archive_frames"}) == \
        ["labels", "unified", "terrain"]
    assert di.required_layers(["post"], "unified", {"archive_frames"}) == ["labels", "unified"]
    with pytest.raises(ValueError, match="unknown model needs"):            # ObsNet's terrain branch is retired
        di.required_layers(["post"], "unified", {"terrain_branch"})
    assert di.required_layers(["post"], "unified", {"raw"}, archive_layer="placebo") == \
        ["labels", "unified", "placebo"]
    assert di.GROUPS == tuple(di.CHANNELS) and "dem_abs" in di.NEEDS
    assert di.channel_names(["post", "landcover"]) == ["post_VV", "post_VH", "lc_tree", "lc_shrub", "lc_grass",
                                                       "lc_crop", "lc_built", "lc_bare"]
    assert len(di.channel_names(["post", "pre", "archive", "terrain", "landcover"])) == 18
    assert di.group_slices(["post", "landcover"])["landcover"] == slice(2, 8)
    assert di.required_layers(["post", "landcover"], "unified", labels=False) == ["unified", "landcover"]
    assert di.required_layers(["post", "pre", "archive", "terrain", "landcover"], "native") == \
        ["native", "labels", "unified", "terrain", "landcover"]
    assert di.required_layers(["post"], "unified", {"dem_abs"}, labels=False) == ["unified", "terrain"]
    assert len(di.WORLDCOVER_CLASSES) == len(di.CHANNELS["landcover"])
    with pytest.raises(ValueError):
        di.channel_names(["post", "lidar"])
    with pytest.raises(ValueError):
        di.check_chain("s2")
    with pytest.raises(ValueError):
        di.check_needs({"telepathy"})
    with pytest.raises(ValueError):
        di.check_groups(["post", "post"])


def test_available_tiles_drops_missing_layers_and_reports(corpus):
    _, store, tiles = corpus
    report: dict = {}
    kept = di.available_tiles(store, tiles + ["kurosiwo/sealed_0"], ["post", "archive"], "unified", report=report)
    assert "kurosiwo/3_1" not in kept and "kurosiwo/sealed_0" not in kept and len(kept) == len(tiles) - 1
    assert report["missing"]["unified"] == {"kurosiwo": 2} and report["missing"]["labels"] == {"kurosiwo": 1}
    assert report["without_soft"] == {"derived": 1, "terrain": 1}
    native = di.available_tiles(store, tiles, ["post", "pre"], "native")
    assert native == tiles                                     # the native chain does not need unified
    assert "impactmesh/EMSR2_1" not in di.available_tiles(store, tiles, ["post"], "unified", {"dem_abs"})
    landcover: dict = {}
    kept = di.available_tiles(store, tiles, ["post", "landcover"], "native", report=landcover)
    assert NO_LANDCOVER not in kept and landcover["missing"] == {"landcover": {"sen1floods11": 1}}


def test_upsample_to_nearest_and_bilinear():
    coarse = np.arange(16, dtype=np.float32).reshape(4, 4)
    near = di.upsample_to(coarse, (8, 8), nearest=True)
    assert near.shape == (8, 8) and np.array_equal(near[::2, ::2], coarse) and np.array_equal(near[1::2, 1::2], coarse)
    smooth = di.upsample_to(coarse, (8, 8))
    assert smooth.dtype == np.float32 and np.allclose(smooth.mean(), coarse.mean(), atol=1e-5)
    assert smooth[0, 0] == coarse[0, 0]                       # edge pixels replicate the archive edge
    assert smooth[2, 2] == pytest.approx(3.75, abs=1e-5)      # fine (2, 2) sits at archive (0.75, 0.75)
    odd = di.upsample_to(np.ones((2, 3, 3), np.float32), (5, 6))      # h = ceil(5 / 2), w = 6 / 2
    assert odd.shape == (2, 5, 6) and np.allclose(odd, 1.0)
    holes = coarse.copy()
    holes[1, 1] = np.nan
    out = di.upsample_to(holes, (8, 8))
    assert np.isnan(out[2:4, 2:4]).all()                      # the nearest archive pixel is missing
    assert np.isfinite(out[4, 2]) and np.isfinite(out[1, 2])  # neighbours are renormalised, not NaN
    assert di.upsample_to(coarse, (12, 12), factor=3.0).shape == (12, 12)
    codes = di.upsample_to(np.array([[1, 2], [3, 255]], np.uint8), (4, 4), nearest=True)
    assert codes.dtype == np.uint8 and codes[3, 3] == 255


def test_read_tile_groups_nan_and_auxiliary_arrays(corpus):
    _, store, tiles = corpus
    tile = tiles[0]
    data = di.read_tile(store, tile, ["post", "pre", "archive", "terrain"], "unified",
                        needs={"raw", "archive_frames"})
    x, valid = data["x"], data["valid"]
    assert x.shape == (12, 64, 64) and x.dtype == np.float32 and data["names"][4] == "archive_mean_VV"
    assert not valid[-3:, :5].any() and valid[10:20, 10:20].all()
    assert np.isnan(x[0][~valid]).all() and np.isfinite(x[0][valid]).all()
    assert abs(np.nanmean(x[0][FLOOD]) - WATER_DB[0]) < 0.5 and abs(np.nanmean(x[2][FLOOD]) - DRY_DB[0]) < 0.5
    assert abs(np.nanmean(x[4][LAKE]) - WATER_DB[0]) < 1.5                         # archive mean sees the lake
    assert np.nanmedian(data["dem"]) == pytest.approx(0.0, abs=0.5)               # metres minus the tile median
    assert np.isnan(data["dem"][0, :4]).all() and not data["terrain_valid"][0, :4].any()
    assert np.nanmax(x[10]) <= di.HAND_MAX_M
    assert data["raw"].shape == (6, 64, 64) and np.allclose(data["raw"][:2], x[:2], equal_nan=True)
    assert data["frames"].shape == (4, 2, 64, 64) and data["frame_days"].tolist() == [48, 36, 24, 12]
    assert data["dprime"].shape == (64, 64) and data["dprime_valid"][FLOOD].all()
    x2, valid2 = di.load_inputs(store, tile, ["post"], "native")
    assert x2.shape == (2, 64, 64) and np.array_equal(valid2, valid)
    pre = di.read_sar(store, tile, "native")["pre"]                    # native.pre[-1]
    assert np.allclose(pre, x[2:4], atol=0.02, equal_nan=True)
    stored = store.read(tile, "derived", ["dprime"])["dprime"].astype(np.float32)
    assert np.array_equal(data["dprime_vh"], stored[1], equal_nan=True)
    assert np.array_equal(data["dprime"], stored[0], equal_nan=True)
    assert np.array_equal(data["dprime_vh_valid"], np.isfinite(stored[1]))
    assert not data["dprime_vh_valid"][-3:, :5].any()
    assert (data["dprime"][BRIGHT] < -2).mean() > 0.9 and (data["dprime_vh"][BRIGHT] < -2).mean() > 0.9   # brighter
    assert data["geom"].dtype == np.uint8 and np.array_equal(data["geom"], geom_bits(64))
    dem = store.read(tile, "terrain", ["dem"])["dem"]
    assert np.array_equal(data["dem_abs"], dem, equal_nan=True) and np.isnan(data["dem_abs"][0, :4]).all()
    finite = np.isfinite(dem)
    assert np.allclose((data["dem_abs"] - data["dem"])[finite], data["dem_median"], atol=1e-4)
    assert data["dem_median"] == pytest.approx(float(np.nanmedian(dem)))


def test_native_sar_not_in_db_is_refused_by_name(tmp_path):
    """Regression: GF-FloodNet's native layer (GF-3 DN in channel 0, NaN in channel 1; meta sar_units dn) was read as
    dB [VV, VH] with no valid pixel; the native chain now refuses it naming the units."""
    from obsflood.store import TileStore
    store = TileStore(tmp_path / "corpus")
    post = np.stack([np.full((8, 8), 400.0, np.float32), np.full((8, 8), np.nan, np.float32)])
    store.write("gf_floodnet/a", "native", {"post": post, "valid": np.ones((8, 8), np.uint8)},
                {"grid": {}, "sar_units": "dn", "valid_channels": [0]})
    with pytest.raises(ValueError, match="in dn .*not dB"):
        di.read_sar(store, "gf_floodnet/a", "native")
    store.write("gf_floodnet/b", "native", {"post": np.full((2, 8, 8), -12.0, np.float32),
                                            "valid": np.ones((8, 8), np.uint8)}, {"grid": {}, "sar_units": "db"})
    assert di.read_sar(store, "gf_floodnet/b", "native")["valid"].all()


def test_soft_layers_get_neutral_values(corpus):
    _, store, _ = corpus
    data = di.read_tile(store, "impactmesh/EMSR2_1", ["post"], "unified")
    assert (data["obs"] == OBS_EXCLUDED).all() and (data["cover"] == COVER_UNKNOWN).all()
    assert (data["refwater"] == 255).all() and not data["dprime_valid"].any() and not data["terrain_valid"].any()
    assert not data["dprime_vh_valid"].any() and np.isnan(data["dprime_vh"]).all()
    assert (data["geom"] == 0).all() and data["geom"].dtype == np.uint8 and np.isnan(data["dem_abs"]).all()
    assert data["layers"] == {"terrain": False, "derived": False}
    with pytest.raises(FileNotFoundError):
        di.read_tile(store, "impactmesh/EMSR2_1", ["post", "terrain"], "unified")
    with pytest.raises(FileNotFoundError, match="terrain"):
        di.read_tile(store, "impactmesh/EMSR2_1", ["post"], "unified", needs={"dem_abs"})
    with pytest.raises(FileNotFoundError):
        di.read_tile(store, "kurosiwo/3_1", ["post", "archive"], "native")


def test_terrain_geom_and_derived_shapes_are_checked(tmp_path):
    store = TileStore(tmp_path / "corpus")
    tile = "kurosiwo/a"
    store.write(tile, "native", {"post": np.full((2, 8, 8), -10.0, np.float16)}, {"grid": grid_dict(8)})
    dem = np.full((8, 8), 50.0, np.float32)
    dem[0, 0] = -9999.0                                                 # a GLO-30 fill value
    terrain = {"dem": dem, "slope": np.ones((8, 8), np.float16), "hand": np.ones((8, 8), np.float16)}
    store.write(tile, "terrain", terrain)
    out = di.read_terrain(store, tile, (8, 8))
    assert (out["geom"] == 0).all() and np.isnan(out["dem_abs"][0, 0]) and out["dem_abs"][1, 1] == 50.0
    assert out["dem"][1, 1] == 0.0 and not out["terrain_valid"][0, 0]
    store.write(tile, "terrain", {**terrain, "geom": np.full((8, 8), 4, np.uint8)})     # not a layover/shadow bit
    with pytest.raises(ValueError, match="geom"):
        di.read_terrain(store, tile, (8, 8))
    store.write(tile, "terrain", {**terrain, "geom": np.full((4, 4), 1, np.uint8)})     # another grid
    with pytest.raises(ValueError, match="terrain.geom"):
        di.read_terrain(store, tile, (8, 8))
    store.write(tile, "derived", {"dprime": np.zeros((3, 8, 8), np.float16)})
    with pytest.raises(ValueError, match="derived.dprime"):
        di.read_derived(store, tile, (8, 8))
    store.write(tile, "derived", {"dprime": np.zeros((8, 8), np.float16)})             # VV only
    vv_only = di.read_derived(store, tile, (8, 8))
    assert (vv_only["dprime"] == 0).all() and np.isnan(vv_only["dprime_vh"]).all()


def landcover_brute_force(wc: np.ndarray) -> list[set[int]]:
    """Per pixel (row-major): the channels any nearest land pixel may give (all candidates at the minimum
    Euclidean distance; ties are allowed either way)."""
    channel = {v: c for c, classes in enumerate(di.WORLDCOVER_CLASSES) for v in classes}
    land = [(r, c, channel[int(wc[r, c])]) for r in range(wc.shape[0]) for c in range(wc.shape[1])
            if int(wc[r, c]) in channel]
    out = []
    for r in range(wc.shape[0]):
        for c in range(wc.shape[1]):
            if int(wc[r, c]) in channel:
                out.append({channel[int(wc[r, c])]})
                continue
            d = [(lr - r) ** 2 + (lc - c) ** 2 for lr, lc, _ in land]
            best = min(d)
            out.append({k for (_, _, k), dd in zip(land, d) if dd == best})
    return out


def test_landcover_one_hot_with_nearest_fill():
    wc = np.array([[10, 95, 80, 80, 20],
                   [30, 100, 90, 0, 40],
                   [50, 60, 70, 80, 80],
                   [80, 80, 80, 80, 80]], np.uint8)
    onehot = di.landcover_onehot(wc)
    assert onehot.shape == (6, 4, 5) and onehot.dtype == np.float32
    assert np.array_equal(onehot.sum(0), np.ones((4, 5), np.float32))           # exactly one class everywhere
    got = onehot.argmax(0).reshape(-1)
    for i, allowed in enumerate(landcover_brute_force(wc)):
        assert int(got[i]) in allowed, (divmod(i, 5), allowed)
    assert onehot[:, 0, 0].argmax() == onehot[:, 0, 1].argmax() == 0           # 10 and 95: tree
    assert onehot[2, 1, 0] == onehot[2, 1, 1] == 1 and onehot[5, 2, 1] == onehot[5, 2, 2] == 1
    assert onehot[4, 3, 0] == 1                                                 # water below built: built
    rng = np.random.default_rng(0)
    classes = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], np.uint8)
    for _ in range(3):
        noisy = classes[rng.integers(0, len(classes), (9, 11))]
        noisy[rng.random((9, 11)) < 0.5] = 80                                    # half of it water
        out = di.landcover_onehot(noisy).argmax(0).reshape(-1)
        assert all(int(k) in allowed for k, allowed in zip(out, landcover_brute_force(noisy)))
    for empty in (np.full((6, 6), 80, np.uint8), np.full((6, 6), 0, np.uint8),
                  np.where(np.eye(6, dtype=bool), 90, 80).astype(np.uint8)):     # no land pixel: all zero
        assert not di.landcover_onehot(empty).any()
    with pytest.raises(ValueError, match="legend"):
        di.landcover_onehot(np.array([[10, 255]], np.uint8))
    with pytest.raises(ValueError, match="legend"):
        di.landcover_onehot(np.array([[10, 15]], np.uint8))
    with pytest.raises(ValueError):
        di.landcover_onehot(np.zeros((2, 2), np.float32))


def test_archive_frames_are_dequantised_and_upsampled(corpus):
    _, store, tiles = corpus
    frames = di.load_archive_frames(store, tiles[1])
    assert frames.shape == (4, 2, 64, 64) and frames.dtype == np.float32
    assert np.array_equal(frames[:, :, 0, 0], frames[:, :, 1, 1])     # nearest: 2 x 2 blocks
    assert abs(np.nanmean(frames[:, 0, 30:40, 50:60]) - DRY_DB[0]) < 1.0
    with pytest.raises(ValueError):
        di.load_archive_frames(store, tiles[1], layer="derived")
