"""labels.cems all-products fetch: kind / revision / monitoring tags, every vector package of every AOI downloaded
(maps skipped, the size cap, resume, offline), the deny-list hook of the measurement seal, and run_cems's own outputs
left untouched."""


from __future__ import annotations


import hashlib


import io


import json


import sys


import types


import zipfile


from pathlib import Path


from labels_fixtures import ctx_for, grid64


from references_fixtures import MAP, PRODUCTS, FakeCems, corpus, default_package, product_bodies, url


from obsflood.labels import cems


from obsflood.labels.cems import (aoi_of, all_package_groups, base_kind, deny_list, monitoring_number, package_tags,
                                  product_kind, revision_number, run_cems, run_cems_all, s1s2_source)


from obsflood.store import TileStore


def never(*args, **kwargs):
    raise AssertionError("the network was touched")


def quiet(text: str) -> None:
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_kind_revision_monitoring_and_aoi_tags():
    # port of the round-4 product_kind: MONIT first, then DEL, GRA, FEP / FIRST
    assert product_kind("EMSR300_AOI02_DEL_MONIT01_r1_VECTORS.zip") == "monitoring"
    assert base_kind("EMSR300_AOI02_DEL_MONIT01_r1_VECTORS.zip") == "delineation"
    assert base_kind("EMSR300_AOI02_GRA_MONIT03_r2_VECTORS.zip") == "grading"
    assert product_kind("emsr300_aoi01_del_product.r1") == "delineation"
    assert product_kind("EMSR300_AOI01_GRADING_MAP") == "grading" and product_kind("EMSR300_AOI03_FEP_r1") == \
        "first_estimate"
    assert product_kind("EMSR300_FIRSTESTIMATE") == "first_estimate" and product_kind("EMSR300_REF") == "other"
    assert product_kind("") == "na" and base_kind("EMSR300_AOI01_DEL_PRODUCT") == "delineation"
    # numbers, not strings: r9 < r10, MONIT02 < MONIT10
    assert revision_number("EMSR300_AOI01_DEL_PRODUCT_r9_VECTORS.zip") == 9
    assert revision_number("EMSR300_AOI01_DEL_PRODUCT_r10_VECTORS.zip") == 10
    assert revision_number("EMSR300_AOI01", "emsr300_aoi01_del_product.r3") == 3
    assert revision_number("EMSR300_AOI01_DEL_PRODUCT") == 0
    assert monitoring_number("EMSR300_AOI01_DEL_MONIT10_r1") == 10 and monitoring_number("EMSR300_DEL") == 0
    assert aoi_of("EMSR300_AOI7_DEL") == "AOI07" and aoi_of("EMSR349_01TOWN_DELINEATION") == "AOI01"
    assert aoi_of("emsr300_aoi02_fep.r1") == "AOI02" and aoi_of("EMSR300_products.zip") is None
    assert s1s2_source({"sensor_class": "s1", "name": "Sentinel-1A"})
    assert s1s2_source({"sensor_class": "optical", "name": "Sentinel-2B", "platform": "s2b"})
    assert s1s2_source({"sensor_class": "optical", "name": "S2", "platform": None})
    assert not s1s2_source({"sensor_class": "optical", "name": "Sentinel-2A + SPOT7"})
    assert not s1s2_source({"sensor_class": "optical", "name": "Pleiades-1B", "platform": "pleiades1b"})
    assert not s1s2_source({"sensor_class": "sar_other", "name": "COSMO-SkyMed"})
    package = {"package": "x_x", "sources": [
        {"product_id": "emsr300_aoi01_del_monit02.r1", "sensor_class": "optical", "name": "Sentinel-2B",
         "platform": "s2b", "phase": "Post-event"},
        {"product_id": "emsr300_aoi01_del_monit02.r1", "sensor_class": "optical", "name": "Pleiades-1A",
         "platform": "pleiades1a", "phase": "Pre-event"}]}
    tags = package_tags(package, "EMSR300_AOI01_DEL_MONIT02_r1_VECTORS.zip")
    assert tags == {"aoi": "AOI01", "kind": "monitoring", "base_kind": "delineation", "revision": 1, "monit": 2,
                    "sensors": ["optical"], "s1s2": True}                    # the pre-event Pleiades is left out
    assert package_tags(package, "EMSR300_bundle.zip")["kind"] == "monitoring"   # from the product ids


def test_all_package_groups_keep_every_vector_package():
    links = [url(n) for n in [*PRODUCTS, MAP, "EMSR300_products.zip"]]
    groups, left, bundles, maps = all_package_groups(links, 40)
    assert maps == 1 and bundles == 1 and left == []
    assert sorted(groups) == ["AOI01", "AOI02"]
    assert sorted(u.rsplit("/", 1)[1] for u in groups["AOI01"]) == sorted(n for n in PRODUCTS if "AOI01" in n)
    assert groups["AOI02"] == [url("EMSR300_AOI02_FEP_r1_VECTORS.zip")]
    assert not any(MAP in u for us in groups.values() for u in us)
    capped, left, _, _ = all_package_groups(links, 1)
    assert list(capped) == ["AOI01"] and left == ["AOI02"]


def _parsed(tmp_path) -> dict:
    return json.loads((tmp_path / "cems" / "EMSR300" / "all" / "parsed.json").read_text())


def test_every_vector_package_is_fetched_parsed_and_tagged(tmp_path):
    freeze = corpus(tmp_path)
    bodies = product_bodies(tmp_path)
    big = "EMSR300_AOI02_GRA_PRODUCT_r1_VECTORS.zip"
    bodies[big] = b"PK\x03\x04" + b"x" * 300_000                       # over the cap below
    fake = FakeCems(bodies, {"EMSR300": [*PRODUCTS, MAP, big]})
    cfg = {"labels": {"cems": {"retries": 0, "max_package_mb": 0.2}}}
    lines = []
    out = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", opener=fake, sleep=lambda s: None,
                       log=lines.append, workers=2)
    assert out["activations"] == 1 and out["parsed"] == 1 and out["incomplete"] == 1 and out["failed"] == 0
    assert all(fake.requested(n) == 1 for n in PRODUCTS) and fake.requested(MAP) == 0 and fake.requested(big) == 1
    assert not any("EMSR500" in c for c in fake.calls)                    # not a pilot activation
    assert len(lines) == 1 and lines[0].startswith("EMSR300: ") and "map(s) skipped" in lines[0]
    parsed = _parsed(tmp_path)
    assert parsed["complete"] is False and len(parsed["failed"]) == 1 and "larger than" in parsed["failed"][0]
    by_file = {p["file"]: p for p in parsed["packages"]}
    assert sorted(by_file) == sorted(PRODUCTS)
    tags = {n: {k: by_file[n][k] for k in cems.TAG_KEYS} for n in by_file}
    assert tags["EMSR300_AOI01_DEL_PRODUCT_r10_VECTORS.zip"] == {
        "aoi": "AOI01", "kind": "delineation", "base_kind": "delineation", "revision": 10, "monit": 0,
        "sensors": ["s1"], "s1s2": True}
    assert tags["EMSR300_AOI01_DEL_MONIT10_r1_VECTORS.zip"] == {
        "aoi": "AOI01", "kind": "monitoring", "base_kind": "delineation", "revision": 1, "monit": 10,
        "sensors": ["optical"], "s1s2": True}
    assert tags["EMSR300_AOI01_GRA_PRODUCT_r1_VECTORS.zip"]["sensors"] == ["optical"] and \
        not tags["EMSR300_AOI01_GRA_PRODUCT_r1_VECTORS.zip"]["s1s2"]
    assert tags["EMSR300_AOI02_FEP_r1_VECTORS.zip"]["kind"] == "first_estimate"
    folder = tmp_path / "cems" / "EMSR300" / "all" / "packages"
    for package in parsed["packages"]:                                     # sha256 of the kept zip
        assert sha(folder / package["zip"]) == package["sha256"] and package["url"] == url(package["file"])
        assert package["polygons"] and package["domains"]
    assert parsed["window"] == {"tiles": ["geoid/g1", "kurosiwo/k1"]}
    index = json.loads((tmp_path / "cems" / "EMSR300" / "all" / "packages.json").read_text())
    assert sorted(e["file"] for e in index) == sorted(PRODUCTS)
    # run_cems's outputs are never written by the all-products fetch
    assert not (tmp_path / "cems" / "EMSR300" / "parsed.json").exists()
    assert not TileStore(tmp_path).has("kurosiwo/k1", "cems") and not (tmp_path / "tables" / "provenance.csv").exists()

    # resume: the saved record and the kept zips are not requested again; the refused package is tried again
    calls = len(fake.calls)
    again = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", opener=fake, sleep=lambda s: None, log=quiet)
    new = fake.calls[calls:]
    assert again["incomplete"] == 1 and new == [url(big)]
    # a larger cap: the activation completes; afterwards nothing is requested at all
    cfg["labels"]["cems"]["max_package_mb"] = 1.0
    bodies[big] = bodies["EMSR300_AOI02_FEP_r1_VECTORS.zip"]
    fake.bodies = bodies
    third = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", opener=fake, sleep=lambda s: None, log=quiet)
    assert third["incomplete"] == 0 and _parsed(tmp_path)["complete"] is True
    assert len(_parsed(tmp_path)["packages"]) == len(PRODUCTS) + 1
    calls = len(fake.calls)
    fourth = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", opener=fake, sleep=lambda s: None, log=quiet)
    assert fourth["reused"] == 1 and fourth["parsed"] == 0 and len(fake.calls) == calls
    # offline: parsed again from the kept zips, without the network, with their URLs from packages.json
    offline = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", offline=True, force=True, opener=never,
                           sleep=never, log=quiet)
    assert offline["parsed"] == 1 and offline["failed"] == 0
    assert {p["file"] for p in _parsed(tmp_path)["packages"]} == {*PRODUCTS, big}
    assert all(p["url"] for p in _parsed(tmp_path)["packages"])


def test_a_package_naming_another_code_is_refused_and_the_rest_read(tmp_path):
    freeze = corpus(tmp_path)
    bodies = product_bodies(tmp_path)
    name = "EMSR300_AOI01_DEL_PRODUCT_r10_VECTORS.zip"
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        with zipfile.ZipFile(io.BytesIO(bodies[name])) as src:
            for member in src.infolist():
                z.writestr(member, src.read(member))
        z.writestr("notes.txt", "see EMSR858")                              # a registered sealed code
    bodies[name] = (tmp_path / "x.zip").read_bytes()
    fake = FakeCems(bodies, {"EMSR300": list(PRODUCTS)})
    out = run_cems_all(ctx_for(tmp_path, freeze, cfg={"labels": {"cems": {"retries": 0}}}), "pilot", opener=fake,
                       sleep=lambda s: None, log=quiet)
    parsed = _parsed(tmp_path)
    assert out["failed"] == 0 and parsed["refused_counts"] == {"packages": 1, "deny_list": 1}
    assert name not in {p["file"] for p in parsed["packages"]} and len(parsed["packages"]) == len(PRODUCTS) - 1
    assert "858" not in json.dumps(parsed["refused"])                        # counts only


def test_the_measurement_seal_hook_refuses_its_codes(tmp_path, monkeypatch):
    freeze = corpus(tmp_path)
    seen = []
    seal = types.ModuleType("obsflood.measure.seal")

    def denied_codes(corpus_root, frozen):
        seen.append((Path(corpus_root), frozen.freeze_id))
        return {"emsr0300", "not a code"}
    seal.denied_codes = denied_codes
    monkeypatch.setitem(sys.modules, "obsflood.measure.seal", seal)
    assert "EMSR300" in deny_list(freeze) and seen[-1] == (tmp_path, freeze.freeze_id)
    ctx = ctx_for(tmp_path, freeze)
    out = run_cems_all(ctx, "pilot", codes=["EMSR300"], opener=never, sleep=never, log=quiet)
    assert out["refused"] == 1 and out["activations"] == 0
    assert run_cems(ctx, "pilot", codes=["EMSR300"], opener=never, sleep=never)["refused"] == 1
    assert not (tmp_path / "cems" / "EMSR300").exists()
    # a seal module without the function (or none at all): nothing added
    monkeypatch.setitem(sys.modules, "obsflood.measure.seal", types.ModuleType("obsflood.measure.seal"))
    assert "EMSR300" not in deny_list(freeze)
    monkeypatch.setitem(sys.modules, "obsflood.measure.seal", None)          # import raises ImportError
    assert "EMSR300" not in deny_list(freeze) and cems.measure_sealed_codes(tmp_path, freeze) == set()


def test_run_cems_outputs_are_left_untouched(tmp_path):
    freeze = corpus(tmp_path)
    bodies = product_bodies(tmp_path)
    fake = FakeCems(bodies, {"EMSR300": [*PRODUCTS, MAP]})
    ctx = ctx_for(tmp_path, freeze, cfg={"labels": {"cems": {"retries": 0}}})
    first = run_cems(ctx, "pilot", opener=fake, sleep=lambda s: None)
    assert first["failed"] == 0
    folder = tmp_path / "cems" / "EMSR300"
    kept = [folder / "parsed.json", folder / "parsed.state.json", folder / "provenance.json", folder / "DONE",
            tmp_path / "tables" / "provenance.csv", TileStore(tmp_path).path("kurosiwo/k1", "cems"),
            TileStore(tmp_path).path("geoid/g1", "cems"), *sorted((folder / "packages").glob("*.zip"))]
    before = {p: (sha(p), p.stat().st_mtime_ns) for p in kept}
    chosen = [n for n in PRODUCTS if fake.requested(n)]                      # one package per AOI
    assert len(chosen) == 2
    calls = len(fake.calls)
    out = run_cems_all(ctx, "pilot", opener=fake, sleep=lambda s: None, log=quiet)
    assert out["failed"] == 0 and out["incomplete"] == 0
    assert {p: (sha(p), p.stat().st_mtime_ns) for p in kept} == before
    new = fake.calls[calls:]
    assert not any(c.endswith(tuple(chosen)) for c in new)                   # linked from packages/, not fetched
    assert json.loads((folder / "all" / "parsed.json").read_text())["status"]["linked"] == 2
    again = run_cems(ctx, "pilot", opener=fake, sleep=lambda s: None)        # and run_cems still resumes
    layers = [p for p in kept if p.suffix == ".npz"]
    assert again["failed"] == 0
    assert {p: (sha(p), p.stat().st_mtime_ns) for p in layers} == {p: before[p] for p in layers}
    assert {p: sha(p) for p in kept if p.name != "DONE"} == {p: before[p][0] for p in kept if p.name != "DONE"}


def test_hand_placed_zips_are_read_offline(tmp_path):
    freeze = corpus(tmp_path)
    manual = tmp_path / "cems" / "EMSR300" / "manual"
    manual.mkdir(parents=True)
    (manual / "EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip").write_bytes(default_package(tmp_path, grid64()))
    out = run_cems_all(ctx_for(tmp_path, freeze), "pilot", offline=True, opener=never, sleep=never, log=quiet)
    parsed = _parsed(tmp_path)
    assert out["parsed"] == 1 and parsed["complete"] is True and len(parsed["packages"]) == 1
    package = parsed["packages"][0]
    assert package["manual"] is True and package["url"] is None and package["kind"] == "delineation"
    assert package["revision"] == 1 and package["aoi"] == "AOI01" and package["sensors"] == ["s1"]
    assert not (tmp_path / "cems" / "EMSR300" / "parsed.json").exists()


def test_offline_without_packages_writes_nothing(tmp_path):
    freeze = corpus(tmp_path)
    out = run_cems_all(ctx_for(tmp_path, freeze), "pilot", offline=True, opener=never, sleep=never, log=quiet)
    assert out["incomplete"] == 1 and out["parsed"] == 0 and out["failed"] == 0
    assert not (tmp_path / "cems" / "EMSR300" / "all" / "parsed.json").exists()


def test_an_offline_parse_never_completes_an_incomplete_fetch(tmp_path):
    freeze = corpus(tmp_path)
    bodies = product_bodies(tmp_path)
    big = "EMSR300_AOI01_DEL_PRODUCT_r11_VECTORS.zip"                      # the latest delineation: over the cap
    bodies[big] = b"PK\x03\x04" + b"x" * 300_000
    fake = FakeCems(bodies, {"EMSR300": [*PRODUCTS, MAP, big]})
    cfg = {"labels": {"cems": {"retries": 0, "max_package_mb": 0.2}}}
    first = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", opener=fake, sleep=lambda s: None, log=quiet)
    assert first["incomplete"] == 1
    state = tmp_path / "cems" / "EMSR300" / "all" / "parsed.state.json"
    assert json.loads(state.read_text())["online"] is True
    legacy = {k: v for k, v in json.loads(state.read_text()).items() if k not in ("failed", "online")}
    state.write_text(json.dumps(legacy))                                    # a state file without them: parsed.json
    for _ in range(2):                                                      # offline, twice: still incomplete
        off = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", offline=True, opener=never, sleep=never,
                           log=quiet)
        parsed = _parsed(tmp_path)
        assert off["parsed"] == 1 and off["incomplete"] == 1 and parsed["complete"] is False
        assert len(parsed["failed"]) == 1 and parsed["failed"][0].startswith(cems.EARLIER + big)
        assert "larger than" in parsed["failed"][0] and json.loads(state.read_text())["online"] is False
        assert {p["file"] for p in parsed["packages"]} == set(PRODUCTS)
    # the next online run is not reused: it fetches the missing package, and the fetch completes
    cfg["labels"]["cems"]["max_package_mb"] = 1.0
    bodies[big] = bodies["EMSR300_AOI02_FEP_r1_VECTORS.zip"]
    fake.bodies = bodies
    calls = len(fake.calls)
    again = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", opener=fake, sleep=lambda s: None, log=quiet)
    assert again["reused"] == 0 and again["incomplete"] == 0 and fake.calls[calls:] == [url(big)]
    assert _parsed(tmp_path)["complete"] is True and big in {p["file"] for p in _parsed(tmp_path)["packages"]}
    # offline after a complete fetch: complete, nothing carried
    off = run_cems_all(ctx_for(tmp_path, freeze, cfg=cfg), "pilot", offline=True, force=True, opener=never,
                       sleep=never, log=quiet)
    assert off["incomplete"] == 0 and _parsed(tmp_path)["complete"] is True and _parsed(tmp_path)["failed"] == []


def test_offline_parse_failures_are_not_carried(tmp_path):
    freeze = corpus(tmp_path)
    manual = tmp_path / "cems" / "EMSR300" / "manual"
    manual.mkdir(parents=True)
    (manual / "EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip").write_bytes(default_package(tmp_path, grid64()))
    broken = manual / "EMSR300_AOI02_FEP_r1_VECTORS.zip"
    broken.write_bytes(b"PK\x03\x04broken")
    first = run_cems_all(ctx_for(tmp_path, freeze), "pilot", offline=True, opener=never, sleep=never, log=quiet)
    assert first["incomplete"] == 1 and _parsed(tmp_path)["complete"] is False
    broken.unlink()                                                         # fixed by hand: offline completes it
    second = run_cems_all(ctx_for(tmp_path, freeze), "pilot", offline=True, opener=never, sleep=never, log=quiet)
    assert second["incomplete"] == 0 and _parsed(tmp_path)["complete"] is True and _parsed(tmp_path)["failed"] == []
