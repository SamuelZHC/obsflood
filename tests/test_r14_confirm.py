"""Stage `confirm` (checks C1, C2, C3; docs/dev/R14_SPEC.md section 5) on the synthetic world: the opt-in, the
registration, the once-only markers, the anonymous outputs, the rule of judgement, and that the stage's own code
gives the development events the numbers the stages of rounds 12 and 13 give them."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from obsflood.config import load_config
from obsflood.io import read_csv, read_json, sha256_file
from obsflood.r12 import confirm as C
from obsflood.r12 import intervals as IV
from obsflood.r12 import tables as TB
from obsflood.r12.core import R12
from obsflood.r12.stages import ENGINE

OVERRIDES = ["r12.bootstrap=100", "r12.variants.seeds=1", "r12.variants.arch=", "r12.variants.source=false",
             "r12.variants.time=false"]


def context(root, *extra) -> R12:
    r = R12.build(load_config("configs/r12.yaml", []), profile="full", synthetic=True, runs_root=root,
                  overrides=OVERRIDES + list(extra))
    r.out.mkdir(parents=True, exist_ok=True)
    return r


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One synthetic run: the stage without the opt-in, without a registration, then registered and read."""
    root = tmp_path_factory.mktemp("confirm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        closed = ENGINE.run(context(root), only=["confirm"])["confirm"]
        nothing = sorted(p.name for p in C.folder(context(root)).glob("*")) if C.folder(context(root)).is_dir() else []
        unregistered = ENGINE.run(context(root, "r12.confirm.read=true"), only=["confirm"])["confirm"]
        registration = C.register(context(root))
        r = context(root, "r12.confirm.read=true")
        read = ENGINE.run(r, only=["confirm"])["confirm"]
    return {"root": root, "r": r, "closed": closed, "nothing": nothing, "unregistered": unregistered,
            "registration": registration, "read": read}


def test_nothing_is_opened_without_the_opt_in_or_without_a_registration(world):
    assert world["closed"]["status"] == "skipped" and "r12.confirm.read" in world["closed"]["why"]
    assert world["nothing"] == []
    assert world["unregistered"]["status"] == "error" and "no registration" in world["unregistered"]["why"]


def test_the_read_reports_the_three_checks_and_leaves_its_markers(world):
    res, r = world["read"], world["r"]
    assert set(res["checks"]) == {"C1", "C2", "C3"} and res["verdict"].startswith("indicative_")
    assert all(v["verdict"].startswith("indicative_") and v["why"] for v in res["checks"].values())
    assert res["states"] == {"flood": "read now", "fire": "read now"}
    home = C.folder(r)
    assert {p.name for p in home.iterdir()} == {"registration.json", "attempts.jsonl", "STARTED_flood.json",
                                                "STARTED_fire.json", "DONE_flood.json", "DONE_fire.json",
                                                "rows_flood.json", "rows_fire.json"}
    assert read_json(home / "DONE_fire.json")["registration_sha256"] == world["registration"]["sha256"]
    summary = read_csv(r.stage_dir("confirm") / "summary.csv")
    for hazard in ("flood", "fire"):
        got = {(x["check"], x["method"], int(x["n"])) for x in summary if x["hazard"] == hazard}
        assert {("C1", C.TWO, 0), ("C3", C.OUTER, 0), ("C2", C.WILSON, 25), ("C2", C.WILSON, 50), ("C2", C.DIFF, 25),
                ("C2", C.DIFF, 50)} <= got
    info = res["parts"]
    assert info["flood"]["events_scored"] == 2 and info["fire"]["events_scored"] == 9
    # the synthetic confirmation events lie on development events (same place, no date): each takes the fold of the
    # linked group it is tied to, none a hashed fold
    assert info["flood"]["units one fold"] == info["flood"]["units"] and info["flood"]["units not linked"] == 0


def test_the_outputs_name_no_event(world):
    r = world["r"]
    names = set()
    for name in (C.settings(r)["sets"]["flood"], C.settings(r)["sets"]["fire"]):
        cs = r.require_set(name)
        names |= {str(x[k]) for x in cs.rows for k in ("event", "cluster", "chip_id")}
    files = list(r.stage_dir("confirm").glob("*")) + [p for p in C.folder(r).glob("*")]
    assert len(files) > 8
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert not [n for n in names if n in text], p.name
    rows = read_csv(r.stage_dir("confirm") / "events.csv")
    assert all(x["event"].startswith("e") and x["unit"].startswith("u") for x in rows)


def test_a_part_that_is_done_is_never_read_again(world):
    r, home = world["r"], C.folder(world["r"])
    before = {p.name: sha256_file(p) for p in home.iterdir()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = ENGINE.run(context(world["root"], "r12.confirm.read=true"), only=["confirm"], force=["confirm"])["confirm"]
    assert set(again["states"].values()) == {"read earlier; the stored rows are reported"}
    assert again["checks"] == world["read"]["checks"]
    # a finished read is reported without the opt-in, and after the registered state has moved on (a later commit,
    # a changed setting): nothing is read, so nothing needs to be verified
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        later = ENGINE.run(context(world["root"], "r12.confirm.draws=77"), only=["confirm"])["confirm"]
    assert later["checks"] == world["read"]["checks"] and later["level"] == world["read"]["level"]
    assert {p.name: sha256_file(p) for p in home.iterdir()} == before
    with pytest.raises(C.ConfirmError, match="done"):
        C.register(r)
    with pytest.raises(C.ConfirmError, match="done"):
        C.register(r, supersede="a reason does not reopen a finished read")


def test_a_changed_setting_or_pipeline_file_breaks_the_registration(world):
    changed = context(world["root"], "r12.confirm.read=true", "r12.confirm.draws=41")
    with pytest.raises(C.ConfirmError, match="settings"):
        C.verify(changed, C.settings(changed))
    r = world["r"]
    s = C.settings(r)
    assert C.verify(r, s)[0].sha256 == world["registration"]["sha256"]
    path = r.stage_dir("calib") / "folds.json"
    text = path.read_text(encoding="utf-8")
    try:
        path.write_text(text + " ", encoding="utf-8")
        with pytest.raises(C.ConfirmError, match="parts"):
            C.verify(r, s)
    finally:
        path.write_text(text, encoding="utf-8")
    assert C.verify(r, s)[0].sha256 == world["registration"]["sha256"]


def test_markers_of_a_part(tmp_path):
    class Run:
        ledger = tmp_path / "ledger" / "exposure.jsonl"
    C.folder(Run).mkdir(parents=True)
    assert C.claim(Run, "flood", "a" * 64) == 1
    assert C.claim(Run, "flood", "a" * 64) == 2                 # the same registration: an interrupted read goes on
    with pytest.raises(C.ConfirmError, match="another registration"):
        C.claim(Run, "flood", "b" * 64)
    assert C.claim(Run, "fire", "b" * 64) == 1


def test_the_stage_gives_development_events_the_numbers_of_the_earlier_stages(world):
    """The confirmation code on the development events of one fold: the event summaries from a fresh prediction equal
    the stored ones, and the two-sided intervals cover exactly the events the stage intervals covers."""
    r = world["r"]
    level = float(r.setting("units", {}).get("level", 0.9))
    for hazard in ("flood", "fire"):
        scope = C.scope_of(r, hazard)
        dev = C.development(r, scope)
        store = dev["store"]
        cs = r.require_set(scope.corpus)
        fold = {n: store.events[n].fold for n in dev["loaded"] if store.events[n].fold == 1}
        rows = [cs.row(c) for n in fold for c in store.events[n].chips]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fresh = C.readings(r, scope, cs, rows, fold, sources={n: store.events[n].source for n in fold})
        assert set(fresh) == set(fold)
        for n, rd in fresh.items():
            want = dev["loaded"][n].target()
            assert rd.pred == pytest.approx(want.pred, rel=1e-6) and np.array_equal(rd.hist, want.hist)
            assert rd.true == want.true and rd.pixels == want.pixels
        # with the stored readings (whose cut is that of the event's own source) the intervals are those of round 12
        stored = {n: dev["loaded"][n].target() for n in fold}
        got = C.evaluate(r, scope, C.settings(r), stored, dev, level)
        table = TB.Table.load(r.stage_dir("tables") / scope.name)
        ref = IV.run_table(table, r.stage_settings("intervals", IV.DEFAULTS), level, [level], r.seed, extras=False)["rows"]
        for method in (C.TWO, C.SYM, C.STARTED_LOG):
            want = {x["event"]: (x["covered"], x["rel_width"]) for x in ref
                    if x["method"] == method and x["fold"] == 1 and x["set"] == "corpus"}
            have = {x["event"]: (bool(x["value"]), x["width"]) for x in got if x["method"] == method}
            assert set(have) == set(want) and len(have) >= 3
            for n in have:
                assert have[n][0] == want[n][0]
                assert have[n][1] == pytest.approx(want[n][1], rel=1e-9, nan_ok=True) or not np.isfinite(want[n][1])


def test_the_rule_of_judgement():
    level = 0.9
    row = lambda mean, hi, events=40: {"hazard": "flood", "check": "C1", "method": C.TWO, "n": 0, "events": events,
                                       "units": 30, "mean": mean, "lo": mean - 0.1, "hi": hi, "median width": 1.0,
                                       "unbounded": 0}
    assert C.covers(row(0.90, 0.97), level) is True
    assert C.covers(row(0.83, 0.91), level) is True             # low, but not shown to be below the level
    assert C.covers(row(0.83, 0.89), level) is False            # the interval lies below the level
    assert C.covers(row(0.80, 0.93), level) is False            # below the floor whatever the interval
    assert C.covers(row(1.00, 1.00), level) is True             # conservative is not a failure of validity
    assert C.covers(None, level) is None and C.covers(row(float("nan"), float("nan")), level) is None
    s = {"min_events": 20, "budgets": [50]}
    j = C.judge([row(0.9, 0.97)], ["flood"], s, level)
    assert j["C1"]["state"] is True and j["C2"]["state"] is None and j["C3"]["state"] is None
    assert C.judge([row(0.9, 0.97, events=19)], ["flood"], s, level)["C1"]["state"] is None      # too few events
    two = [row(0.9, 0.97), {**row(0.7, 0.8), "hazard": "fire"}]
    assert C.judge(two, ["flood", "fire"], s, level)["C1"] | {"why": ""} == {"state": False, "why": "",
                                                                            "parts": {"flood": True, "fire": False}}
    outer = {**row(0.2, 0.3), "check": "C3", "method": C.OUTER, "inner map empty": 0}
    assert C.judge([outer], ["flood"], s, level)["C3"]["state"] is False
    assert C.judge([{**outer, "mean": 0.12}], ["flood"], s, level)["C3"]["state"] is True
    assert {C.hashed_fold(f"c{i}", 5, 0) for i in range(200)} == set(range(5))
    assert C.hashed_fold("c1", 5, 0) == C.hashed_fold("c1", 5, 0)


def test_anonymous_rows_keep_the_grouping_and_drop_the_names():
    rows = [{"event": "ds:A", "value": 1.0}, {"event": "ds:B", "value": 0.0}, {"event": "ds:A", "value": 0.5}]
    out = C.anonymous(rows, {"ds:A": "clu_1", "ds:B": "clu_1"}, "flood")
    assert out[0]["event"] == out[2]["event"] != out[1]["event"] and {x["unit"] for x in out} == {"u000"}
    assert "ds:" not in json.dumps(out) and "clu" not in json.dumps(out)
