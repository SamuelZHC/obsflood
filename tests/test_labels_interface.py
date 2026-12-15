"""labels.interface: codes from masks, targets, the NR target and the amodal trust table."""
from __future__ import annotations

import numpy as np
import pytest

from obsflood.labels.interface import (amodal_label, amodal_mask, amodal_trust, nr_target, targets, three_class,
                                       trust_lut)
from obsflood.schema import (COVER_BUILT, COVER_CANOPY, COVER_OTHER, COVER_UNKNOWN, DRY, NEW, OBS_AMBIGUOUS,
                             OBS_EXCLUDED, OBS_HIDDEN, OBS_VISIBLE, OLD, UNKNOWN, WATER)


def test_three_class_codes_and_contradictions():
    water = np.array([[1, 1, 0, 1]], bool)
    flood = np.array([[1, 0, 0, 0]], bool)
    unknown = np.array([[0, 0, 0, 1]], bool)
    assert three_class(water, flood, unknown).tolist() == [[NEW, OLD, DRY, UNKNOWN]]
    assert three_class(water).tolist() == [[WATER, WATER, DRY, WATER]]
    with pytest.raises(ValueError):
        three_class(np.zeros((1, 2), bool), np.ones((1, 2), bool))           # flood outside water
    with pytest.raises(ValueError):
        three_class(np.array([[2, 0]]))
    assert three_class(np.array([[1, 0]], np.uint8)).dtype == np.uint8


def test_targets_per_assertion():
    label = np.array([[DRY, OLD, NEW, WATER, UNKNOWN]], np.uint8)
    don = targets(label, "DON")
    assert don["W"][0].tolist() == [[False, True, True, True, False]]
    assert don["W"][1].tolist() == [[True, False, False, False, False]]
    assert don["N"][0].tolist() == [[False, False, True, False, False]]
    assert don["N"][1].tolist() == [[True, True, False, False, False]]           # W is neither for N
    dw = targets(np.array([[DRY, WATER, UNKNOWN]], np.uint8), "DW")
    assert dw["N"] is None and dw["W"][0].tolist() == [[False, True, False]]
    with pytest.raises(ValueError):
        targets(np.array([[OLD]], np.uint8), "DW")                           # an age DW does not assert
    with pytest.raises(ValueError):
        targets(label, "XX")
    with pytest.raises(ValueError):
        targets(np.array([[7]], np.uint8), "DON")


def test_nr_target_against_reference_water():
    label = np.array([[NEW, OLD, DRY, NEW, DRY, UNKNOWN, WATER]], np.uint8)
    ref = np.array([[0, 1, 0, 255, 1, 0, 1]], np.uint8)
    pos, neg = nr_target(label, ref)
    assert pos.tolist() == [[True, False, False, False, False, False, False]]
    assert neg.tolist() == [[False, True, True, False, True, False, True]]
    with pytest.raises(ValueError):
        nr_target(label, np.full((1, 7), 7, np.uint8))
    with pytest.raises(ValueError):
        nr_target(label, ref[:, :3])


def test_amodal_trust_defaults_and_overrides():
    table = amodal_trust()
    for protocol in ("sar_expert", "s1_side"):
        assert table[protocol]["hidden"]["canopy"]["D"] is False and table[protocol]["hidden"]["built"]["D"] is False
    assert table["sar_expert"]["hidden"]["canopy"]["N"] is True and table["sar_expert"]["visible"]["canopy"]["D"]
    assert all(v for row in table["*"].values() for cover in row.values() for v in cover.values())
    label = np.array([[DRY, DRY, NEW, DRY, UNKNOWN]], np.uint8)
    obs = np.array([[OBS_HIDDEN, OBS_VISIBLE, OBS_HIDDEN, OBS_EXCLUDED, OBS_HIDDEN]], np.uint8)
    canopy = np.full(label.shape, COVER_CANOPY, np.uint8)
    assert amodal_mask(label, obs, "sar_expert", cover=canopy).tolist() == [[False, True, True, True, False]]
    assert amodal_mask(label, obs, "cems_mixed", cover=canopy).tolist() == [[True, True, True, True, False]]
    assert amodal_label(label, obs, "s1_side", cover=canopy).tolist() == [[UNKNOWN, DRY, NEW, DRY, UNKNOWN]]
    cfg = {"labels": {"amodal_trust": {"cems_mixed": {"ambiguous": {"D": False}}, "*": {"excluded": {"O": False}},
                                       "sar_expert": {"hidden": {"D": True}},
                                       "s1_side": {"hidden": {"unknown": {"D": False}}}}}}
    table = amodal_trust(cfg)
    assert table["cems_mixed"]["ambiguous"]["open"]["D"] is False
    assert table["cems_mixed"]["excluded"]["built"]["O"] is False
    assert all(table["sar_expert"]["hidden"][c]["D"] for c in ("open", "canopy", "built", "unknown"))  # rule off
    assert table["s1_side"]["hidden"]["unknown"]["D"] is False and table["s1_side"]["hidden"]["canopy"]["D"] is False
    lut = trust_lut(["", "sar_expert", "cems_mixed", "hand"], cfg)
    assert lut.shape == (4, 4, 4, 256) and not lut[..., UNKNOWN].any()
    assert not lut[2, OBS_AMBIGUOUS, :, DRY].any() and lut[0, OBS_AMBIGUOUS, :, DRY].all()
    assert not lut[3, OBS_EXCLUDED, :, OLD].any()
    for bad in ({"labels": {"amodal_trust": {"x": {"nowhere": {"D": False}}}}},
                {"labels": {"amodal_trust": {"x": {"hidden": {"Q": False}}}}},
                {"labels": {"amodal_trust": {"x": {"hidden": {"D": "no"}}}}},
                {"labels": {"amodal_trust": {"x": {"hidden": {"canopy": False}}}}},
                {"labels": {"amodal_trust": {"x": {"hidden": {"canopy": {"D": "no"}}}}}}):
        with pytest.raises(ValueError):
            amodal_trust(bad)
    with pytest.raises(ValueError):
        amodal_mask(label, obs, "sar_expert", cover=np.full(label.shape, 9, np.uint8))


def test_amodal_trust_keeps_sar_only_dry_on_open_land_of_the_hidden_stratum():
    # the hidden stratum (d' < 1) holds ordinary unchanged land; only canopy / built-up hides water from the SAR
    label = np.array([[DRY, DRY, DRY, DRY]], np.uint8)
    obs = np.full(label.shape, OBS_HIDDEN, np.uint8)
    cover = np.array([[COVER_OTHER, COVER_CANOPY, COVER_BUILT, COVER_UNKNOWN]], np.uint8)
    for protocol in ("sar_expert", "s1_side"):
        assert amodal_mask(label, obs, protocol, cover=cover).tolist() == [[True, False, False, True]], protocol
        assert amodal_mask(label, obs, protocol).all()                       # no cover given: unknown, trusted
    assert amodal_mask(label, obs, "hand", cover=cover).all()
