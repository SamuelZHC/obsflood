"""Chip format, evidence tiers, exposure ledger, anchors, metrics and statistics."""


from __future__ import annotations


import json


import numpy as np


import pytest


from obsflood import evidence, ledger


from obsflood.chips import format as fmt


from obsflood.learn import metrics as M


def _chip(h=40, w=40, **extra):
    arrays = {"sar": np.full((2, h, w), -10.0, np.float32), "valid": np.ones((h, w), np.uint8)}
    arrays.update(extra)
    meta = {"dataset": "t", "chip_id": "t__c0", "event": "t:E0", "split": "train", "sar_channels": ["post_vv", "post_vh"],
            "label_scheme": "water2"}
    return arrays, meta


def test_chip_validation_casts_and_refuses(tmp_path):
    arrays, meta = _chip(label=np.zeros((40, 40), np.int64))
    clean = fmt.validate(arrays, meta)
    assert clean["sar"].dtype == np.float16 and clean["label"].dtype == np.uint8
    with pytest.raises(fmt.ChipError):
        fmt.validate({**arrays, "label": np.full((40, 40), 7)}, meta)               # outside the scheme
    with pytest.raises(fmt.ChipError):
        fmt.validate({**arrays, "valid": np.ones((40, 41), np.uint8)}, meta)        # another grid
    with pytest.raises(fmt.ChipError):
        fmt.validate({**arrays, "jrc": np.full((40, 40), 150)}, meta)               # occurrence > 100
    with pytest.raises(fmt.ChipError):
        fmt.validate({**arrays, "bogus": np.zeros((40, 40))}, meta)
    with pytest.raises(fmt.ChipError):
        fmt.validate(arrays, {**meta, "sar_channels": ["post_vv"]})                 # channel count
    with pytest.raises(fmt.ChipError):
        fmt.validate({**arrays, "optical": np.zeros((6, 40, 40))}, {**meta, "optical_bands": list(fmt.OPTICAL_BANDS)})


def test_water_of_every_scheme():
    lab = np.array([[0, 1, 2, 255]], np.uint8)
    assert fmt.water_of(lab, "kuro3").tolist() == [[0, 1, 1, 255]]
    assert fmt.water_of(lab, "don3").tolist() == [[0, 1, 1, 255]]
    assert fmt.water_of(np.array([[0, 1, 255]], np.uint8), "water2").tolist() == [[0, 1, 255]]
    with pytest.raises(fmt.ChipError):
        fmt.water_of(lab, "nope")


def test_writer_set_and_resume(tmp_path):
    w = fmt.open_writer(tmp_path, "s", "test")
    for i in range(3):
        arrays, meta = _chip(label=np.zeros((40, 40), np.uint8))
        meta.update(chip_id=f"t__c{i}", event=f"t:E{i % 2}", split="train" if i else "val")
        w.add(arrays, meta)
    with pytest.raises(fmt.ChipError):
        w.add(*_chip())                                                              # duplicate id t__c0
    cs = w.close()
    assert len(cs) == 3 and cs.info["splits"] == {"train": 2, "val": 1} and cs.info["events"] == 2
    assert [r["chip_id"] for r in cs.select(split="train")] == ["t__c1", "t__c2"]
    assert set(cs.events()) == {"t:E0", "t:E1"} and cs.load("t__c1")["meta"]["event"] == "t:E1"
    with pytest.raises(fmt.ChipError):
        fmt.open_writer(tmp_path, "s", "test")                                       # complete: needs force
    # an interrupted build resumes with its finished chips
    w = fmt.open_writer(tmp_path, "r", "test")
    w.add(*_chip())
    w2 = fmt.resume_writer(tmp_path, "r", "test")
    assert w2.has("t__c0") and len(w2.rows) == 1


def test_tiers_follow_the_definition():
    dvv = np.array([2.5, 1.5, 0.5, 0.5, np.nan, 3.0, -3.0], np.float32)
    dvh = np.array([0.0, 0.0, 2.5, 0.2, 1.0, 3.0, -3.0], np.float32)
    excl = np.array([0, 0, 0, 0, 0, 1, 0], bool)
    t = evidence.tiers(dvv, dvh, excl)
    assert t.tolist() == [evidence.VISIBLE, evidence.WEAK, evidence.WEAK, evidence.NONE, evidence.EXCLUDED,
                          evidence.EXCLUDED, evidence.NONE]
    assert evidence.bright_mask(dvv, dvh).tolist() == [False] * 6 + [True]
    d = evidence.dprime(np.array([-20.0]), np.array([-10.0]), np.array([0.1]), 0.5)
    assert d[0] == pytest.approx(20.0)                                               # the std floor
    ex = evidence.excluded_mask(np.zeros(3), np.zeros(3), geom=np.array([0, 1, 2]), depth=np.array([12, 12, 3]))
    assert ex.tolist() == [False, True, True]
    with pytest.raises(ValueError):
        evidence.settings({"weak": 3.0})


def test_ledger_chain_and_tamper(tmp_path):
    path = ledger.ledger_path(tmp_path)
    r1 = ledger.append(path, dataset="kurosiwo", split="test", purpose="k0", ids=["b", "a"])
    ledger.append(path, dataset="ufo", split="reference", purpose="k2", ids=["x"])
    assert ledger.verify(path) == 2 and r1["chip_digest"] == ledger.ids_digest(["a", "b"])
    text = path.read_text()
    assert '"a"' not in text and '"b"' not in text and '"x"' not in text            # ids are never written
    assert [e["dataset"] for e in ledger.entries(path, split="test")] == ["kurosiwo"]
    lines = path.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["chips"] = 99
    path.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    with pytest.raises(ledger.LedgerError):
        ledger.verify(path)
    with pytest.raises(ledger.LedgerError):
        ledger.append(path, dataset="x", split="y", purpose="z", ids=[])


def test_kuro_and_s11_conventions():
    cm = np.array([[90, 5, 5], [2, 8, 0], [3, 0, 7]])
    m = M.kuro_metrics(cm)
    assert m["f1_flood"] == pytest.approx(100 * 2 * 7 / (2 * 7 + 5 + 3))
    water = M.binary_from(cm, (1, 2))
    assert water.tolist() == [[90, 10], [5, 15]]
    empty = np.array([[10, 0], [0, 0]])
    s = M.s11_metrics([np.array([[5, 1], [1, 3]]), empty])
    assert s["chips_scored"] == 1 and s["chips_empty_union"] == 1 and s["mean_iou"] == pytest.approx(3 / 5)
