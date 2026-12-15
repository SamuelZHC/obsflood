"""labels.cems: the deny-list (refused before any network call), screening, package choice and safety, the strict
parser (built-in shapefile reader and an injected record source), rasterisation, provenance and the offline job."""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from helpers import freeze_from, manifest_row
from labels_fixtures import ctx_for, grid64, write_dbf, write_layer, write_product, write_shp
from obsflood.io import read_csv, read_jsonl
from obsflood.labels import cems
from obsflood.labels.cems import (CEMS_AOI, CEMS_FLOOD, CEMS_HYDRO, CEMS_OUTSIDE, CemsClient, CodeGate, HttpError,
                                  Response, ShapeTable, cems_settings, choose, delta_days, deny_list, named,
                                  package_codes, package_name, polygon_geometry, post_pass_time, products_of,
                                  provenance_class, provenance_rows, rasterise_products, read_dbf, read_package,
                                  read_shp, run_cems, safe_extract, sensor_class, time_evidence)
from obsflood.store import SealedAccessError, TileStore


def never(*args, **kwargs):
    raise AssertionError("the network was touched")


def _freeze(tmp_path):
    rows = [manifest_row("kurosiwo/k1", event="kurosiwo:300", emsr="EMSR300"),
            manifest_row("impactmesh/a", event="impactmesh:EMSR500", emsr="EMSR500"),
            manifest_row("geoid/x", event="geoid:EMSR9858", emsr="EMSR9858", exposure="sealed"),
            manifest_row("impactmesh/y", event="impactmesh:EMSR9858", emsr="EMSR9858"),
            manifest_row("impactmesh/z", event="impactmesh:EMSR777", emsr="EMSR777"),
            manifest_row("sen1floods11/s", event="sen1floods11:Spain", asserts="DW")]
    roles = {"kurosiwo/k1": "DEV", "impactmesh/a": "DEV", "geoid/x": "T1", "impactmesh/y": "QUARANTINE",
             "impactmesh/z": "QUARANTINE", "sen1floods11/s": "COMPARE"}
    clusters = {"kurosiwo/k1": "c1", "impactmesh/a": "c2", "geoid/x": "c3", "impactmesh/y": "c3",
                "impactmesh/z": "c3", "sen1floods11/s": "c4"}
    return freeze_from(tmp_path, rows, roles, clusters=clusters, pilot={"kurosiwo/k1", "sen1floods11/s"})


def test_deny_list_and_gate_refuse_before_any_request(tmp_path):
    freeze = _freeze(tmp_path)
    denied = deny_list(freeze)
    assert {"EMSR9858", "EMSR777", "EMSR858", "EMSR205"} <= denied               # clusters + registered facts
    assert "EMSR300" not in denied and "EMSR500" not in denied
    gate = CodeGate(["EMSR300", "EMSR500", "EMSR777"], denied)
    assert gate.check("emsr0300") == "EMSR300" and "EMSR777" not in gate.allowed
    for code in ("EMSR777", "EMSR9858", "EMSR999", "nonsense"):
        with pytest.raises(SealedAccessError):
            gate.check(code)
    client = CemsClient(tmp_path / "cems", gate, cems_settings({}), opener=never, sleep=never)
    for call in (lambda: client.record("EMSR777"), lambda: client.legacy("EMSR9858"),
                 lambda: client.download("https://x.eu/EMSR777_AOI01.zip", tmp_path / "p.zip", "EMSR777"),
                 lambda: client.get("https://x.eu/EMSR777/", "EMSR777")):
        with pytest.raises(SealedAccessError):
            call()
    with pytest.raises(SealedAccessError):                     # an allowed code, a URL naming another code
        client.get("https://x.eu/EMSR300/EMSR777.zip", "EMSR300")
    with pytest.raises(SealedAccessError):
        read_package(tmp_path, activation="EMSR777", allowed=["EMSR300"], denied=denied)
    assert not (tmp_path / "cems").exists()


def test_run_cems_refuses_a_denied_code_without_network(tmp_path):
    freeze = _freeze(tmp_path)
    out = run_cems(ctx_for(tmp_path, freeze), "dev", codes=["EMSR777", "EMSR9858"], opener=never, sleep=never)
    assert out["refused"] == 2 and out["activations"] == 0
    assert not any((tmp_path / "cems").glob("EMSR*"))
    assert read_csv(tmp_path / "tables" / "provenance.csv") == []


def test_screening_of_responses_and_pages():
    gate = CodeGate(["EMSR300"], ["EMSR858"])
    payload = {"count": 1, "results": [{"activationCode": "EMSR300", "link": "https://x.eu/EMSR300_AOI01.zip"}]}
    kept, status = gate.screen("EMSR300", payload)
    assert status == "found" and kept["count"] == 1
    assert gate.screen("EMSR300", {"results": [{"a": "EMSR%38%35%38"}]})[0] is None        # %-escaped sealed code
    assert gate.screen("EMSR300", {"results": [{"emsr_code": 858}]})[1].startswith("sealed")
    assert gate.screen("EMSR300", {"results": [{"x": "EMSR<b>412</b>"}]})[1].startswith("foreign")
    loose = gate.screen("EMSR300", {"results": [{"x": "EMSR412"}, {"y": "EMSR300"}]}, refuse_foreign=False)[0]
    assert loose["count"] == 1
    assert named("emsr0858 &amp; EMSR&#51;00") == {"EMSR858", "EMSR300"}


def test_record_falls_back_to_the_legacy_portal_and_retries(tmp_path):
    gate = CodeGate(["EMSR300"], ["EMSR858"])
    calls = []
    page = ('<a href="/ems-product-component/EMSR300_AOI01_DEL_PRODUCT/">p</a>'
            '<a href="https://cems-mapping-website.s3.eu/EMSR300_AOI02_GRA_MAP_300dpi.zip">z</a>'  # no vector zip
            '<a href="https://cems-mapping-website.s3.eu/EMSR412_AOI01.zip">other</a>')
    product = '<a href="https://cems-mapping-website.s3.eu/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip">v</a>'

    def opener(url, *, code, timeout, max_bytes=None):
        calls.append(url)
        if "dashboard-api" in url:
            if len([c for c in calls if "dashboard-api" in c]) == 1:
                raise HttpError(503, url)
            raise HttpError(404, url)
        if "ems-product-component" in url:
            return Response(url, 200, {}, product.encode())
        return Response(url, 200, {}, page.encode())
    waits = []
    client = CemsClient(tmp_path, gate, cems_settings({}), opener=opener, sleep=waits.append)
    record, status = client.record("EMSR300")
    assert "legacy" in status and waits[0] == 2.0                           # one retry after HTTP 503
    links = cems.record_links(record, "EMSR300")
    assert len(links) == 2 and not any("EMSR412" in u for u in links)
    assert (tmp_path / "EMSR300" / "record.json").is_file()
    again, status = client.record("EMSR300")                               # a final saved record: no request
    assert status == "found (saved)" and again["results"] == record["results"]


def test_package_choice_names_and_download_checks(tmp_path):
    links = ["https://h/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip", "https://h/EMSR300_AOI01_DEL_PRODUCT_r2_VECTORS.zip",
             "https://h/EMSR300_AOI01_GRA_PRODUCT_r1_VECTORS.zip", "https://h/EMSR300_AOI01_DEL_MAP_300dpi.zip",
             "https://h/EMSR300_AOI02_DEL_MONIT01_r1_VECTORS.zip", "https://h/EMSR300_AOI03_FEP_r1_VECTORS.zip"]
    chosen, left = choose(links, 2)
    assert chosen == ["https://h/EMSR300_AOI01_DEL_PRODUCT_r2_VECTORS.zip",
                      "https://h/EMSR300_AOI02_DEL_MONIT01_r1_VECTORS.zip"] and left == ["AOI03"]
    assert package_name(links[0]).startswith("EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS_") and \
        package_name(links[0]).endswith(".zip")
    gate = CodeGate(["EMSR300"], [])
    body = {"u": b"<html>terms</html>"}

    def opener(url, *, code, timeout, max_bytes=None):
        return Response(url, 200, {"Content-Type": "text/html"}, body["u"])
    client = CemsClient(tmp_path, gate, cems_settings({"labels": {"cems": {"max_package_mb": 0.001}}}),
                        opener=opener, sleep=never)
    with pytest.raises(ValueError, match="not a zip"):
        client.download(links[0], tmp_path / "a.zip", "EMSR300")
    body["u"] = b"PK" + b"x" * 5000
    with pytest.raises(ValueError, match="larger than"):
        client.download(links[0], tmp_path / "a.zip", "EMSR300")
    body["u"] = b"PK\x03\x04small"
    assert client.download(links[0], tmp_path / "a.zip", "EMSR300").read_bytes() == body["u"]
    assert not list(tmp_path.glob("*.tmp"))


def test_safe_extract_refuses_escaping_members(tmp_path):
    good, bad = tmp_path / "good.zip", tmp_path / "bad.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("dir/a.txt", "EMSR300")
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape.txt", "x")
    out = safe_extract(good, tmp_path / "good_x", 1e6)
    assert (out / "dir" / "a.txt").read_text() == "EMSR300"
    with pytest.raises(ValueError, match="leaves"):
        safe_extract(bad, tmp_path / "bad_x", 1e6)
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "bad_x").exists()
    with pytest.raises(ValueError, match="exceeds"):
        safe_extract(good, tmp_path / "small_x", 3)


def test_safe_extract_retries_transient_directory_promotion_lock(tmp_path, monkeypatch):
    from obsflood import io as atomic_io

    archive, target = tmp_path / "locked.zip", tmp_path / "locked_x"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("dir/a.txt", "synthetic package")
    real_replace = atomic_io.os.replace
    calls, waits = [], []

    def briefly_locked(source, destination):
        calls.append((Path(source), Path(destination)))
        assert (Path(source) / "dir" / "a.txt").read_text() == "synthetic package"
        assert not Path(destination).exists()  # a partial extraction is never published
        if len(calls) <= 2:
            raise PermissionError("synthetic temporary directory lock")
        return real_replace(source, destination)

    monkeypatch.setattr(atomic_io.os, "replace", briefly_locked)
    monkeypatch.setattr(atomic_io.time, "sleep", waits.append)
    assert safe_extract(archive, target, 1e6) == target
    assert len(calls) == 3 and waits == [0.2, 0.4]
    assert (target / "dir" / "a.txt").read_text() == "synthetic package"
    assert not target.with_name(target.name + ".part").exists()


def test_safe_extract_permanent_directory_promotion_denial_still_fails(tmp_path, monkeypatch):
    from obsflood import io as atomic_io

    archive, target = tmp_path / "denied.zip", tmp_path / "denied_x"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("dir/a.txt", "synthetic package")
    calls, waits = [], []

    def permanently_locked(source, destination):
        calls.append((Path(source), Path(destination)))
        raise PermissionError("synthetic permanent directory denial")

    monkeypatch.setattr(atomic_io.os, "replace", permanently_locked)
    monkeypatch.setattr(atomic_io.time, "sleep", waits.append)
    with pytest.raises(PermissionError, match="synthetic permanent directory denial"):
        safe_extract(archive, target, 1e6)
    assert len(calls) == 5 and len(waits) == 4
    assert not target.exists()  # an exhausted retry never reports the package as complete


def test_time_evidence_and_sensor_classes():
    assert time_evidence("02/05/2021", "05:30:12") == {"value": "2021-05-02T05:30:12Z", "precision": "seconds",
                                                       "timezone_evidence": "assumed_utc", "reason": "parsed"}
    assert time_evidence("2021-05-02")["precision"] == "date"
    assert time_evidence("2021-05-02T00:00:00")["precision"] == "date"                # midnight field: a date
    assert time_evidence("2021-05-02", "05:30")["precision"] == "minutes"
    assert time_evidence("2021-05-02", "25:99") == {"value": "2021-05-02", "precision": "date",
                                                    "timezone_evidence": None, "reason": "invalid_clock"}
    assert time_evidence("")["precision"] == "unknown"
    assert time_evidence("2021-05-02T07:30:00+02:00")["value"] == "2021-05-02T05:30:00Z"
    assert sensor_class("Sentinel-1A") == "s1" and sensor_class("COSMO-SkyMed") == "sar_other"
    assert sensor_class("Pléiades 1B") == "optical" and sensor_class("Sentinel-1 + SPOT7") == "optical"
    assert sensor_class("Spotlight") == "unknown" and sensor_class(None) == "unknown"
    assert sensor_class("GaoFen-3") == "sar_other"


def test_builtin_shapefile_reader_roundtrip(tmp_path):
    from datetime import date
    fields = [("name", "C", 12, 0), ("n", "N", 6, 0), ("x", "N", 8, 2), ("d", "D", 8, 0), ("ok", "L", 1, 0)]
    records = [{"name": "Flooded", "n": 3, "x": 1.5, "d": date(2021, 5, 2), "ok": True},
               {"name": "", "n": None, "x": None, "d": None, "ok": False}]
    write_dbf(tmp_path / "t.dbf", fields, records)
    names, rows = read_dbf((tmp_path / "t.dbf").read_bytes())
    assert names == ["name", "n", "x", "d", "ok"]
    assert rows[0] == {"name": "Flooded", "n": 3, "x": 1.5, "d": date(2021, 5, 2), "ok": True}
    assert rows[1] == {"name": "", "n": None, "x": None, "d": None, "ok": False}
    write_dbf(tmp_path / "del.dbf", fields, records, deleted=(1,))
    with pytest.raises(ValueError, match="deleted"):
        read_dbf((tmp_path / "del.dbf").read_bytes())
    outer = [(0.0, 10.0), (10.0, 10.0), (10.0, 0.0), (0.0, 0.0), (0.0, 10.0)]          # clockwise
    hole = [(2.0, 2.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0), (2.0, 2.0)]                # counter-clockwise
    other = [(20.0, 10.0), (30.0, 10.0), (30.0, 0.0), (20.0, 0.0), (20.0, 10.0)]
    write_shp(tmp_path / "t", [[outer, hole], None, [outer, other]])
    shapes = read_shp((tmp_path / "t.shp").read_bytes())
    assert [s.shapeType for s in shapes] == [5, 0, 5]
    assert shapes[0].__geo_interface__["type"] == "Polygon" and len(shapes[0].__geo_interface__["coordinates"]) == 2
    assert shapes[2].__geo_interface__["type"] == "MultiPolygon"
    assert polygon_geometry(hole, [0])["type"] == "Polygon"                            # an orphan hole stays
    with pytest.raises(ValueError):
        read_shp(b"not a shapefile")


def _package(tmp_path, grid, **kw):
    folder = tmp_path / "pkg" / "EMSR300_AOI01_DEL_PRODUCT_VECTORS"
    write_product(folder, grid, **kw)
    return folder.parent


def test_parser_and_rasterisation_with_the_builtin_reader(tmp_path):
    grid = grid64()
    root = _package(tmp_path, grid)
    parsed = read_package(root, activation="EMSR300", allowed=["EMSR300"], denied=["EMSR858"],
                          table_reader=cems.shapefile_reader("builtin"))
    assert parsed["audit"]["polygon_status_counts"] == {"resolved": 1, "unknown": 1, "ambiguous": 0}
    assert {d["layer_kind"] for d in parsed["domains"]} == {"aoi", "hydro"}
    assert all(p["crs"] == "EPSG:4326" for p in parsed["polygons"])
    resolved = next(p for p in parsed["polygons"] if p["source_status"] == "resolved")
    assert resolved["resolved_source"]["sensor_class"] == "s1"
    assert resolved["resolved_source"]["time"]["value"] == "2021-05-02T05:30:12Z"
    unknown = next(p for p in parsed["polygons"] if p["source_status"] == "unknown")
    assert unknown["source_reason"] == "source_id_not_found_in_product_version"
    products = products_of([parsed])
    assert list(products) == [("emsr300_aoi01_del_product_vectors/emsr300_aoi01_del_product.r1", "r1")]
    code, records = rasterise_products(products, grid)
    assert code[16, 16] == CEMS_FLOOD and code[12, 35] == CEMS_FLOOD and code[44, 16] == CEMS_HYDRO
    assert code[30, 30] == CEMS_AOI and code[30, 60] == CEMS_OUTSIDE and code[5, 60] == CEMS_OUTSIDE
    assert records[0]["flood_px"] == 16 * 16 + 8 * 10 and records[0]["hydro_px"] == 8 * 16
    assert records[0]["flood_classes"] == {"Flood trace": 80, "Flooded area": 256}
    excluded, _ = rasterise_products(products, grid, exclude_classes=["trace"])
    assert excluded[12, 35] == CEMS_AOI and excluded[16, 16] == CEMS_FLOOD
    from obsflood.labels.cems import class_label, class_text, flood_class_excluded, polygon_class_rows
    # a placeholder notation never stands for a class; exclusions match every informative class field
    na_flood = {"class_value": "Not Applicable", "fields": {"NOTATION": "Not Applicable", "event_type": "5-Flood",
                                                             "obj_desc": "Riverine flood"}}
    na_mud = {"class_value": "Not Applicable", "fields": {"notation": "Not Applicable", "event_type": "6-Mass movement",
                                                           "obj_desc": "Mudflow"}}
    assert class_label(na_flood) == "Riverine flood" and "Not Applicable" not in class_text(na_flood)
    assert not flood_class_excluded(class_text(na_flood), ["applicable", "trace"])
    assert class_label(na_mud) == "Mudflow" and flood_class_excluded(class_text(na_mud), ["mudflow"])
    assert class_label({"class_value": "Flood trace"}) == "Flood trace"
    audit = polygon_class_rows([parsed], "geoid", "a1")
    assert sorted(r["class_value"] for r in audit) == ["Flood trace", "Flooded area"]
    assert all(r["class_field"] and r[r["class_field"]] == r["class_value"] for r in audit)
    masked, _ = rasterise_products(products, grid, exclude_classes=["trace"], exclude_mode="mask")
    assert masked[12, 35] == CEMS_OUTSIDE and masked[16, 16] == CEMS_FLOOD and masked[30, 30] == CEMS_AOI
    far = grid64(x0=600000.0)                                                     # a tile the product misses
    empty, none = rasterise_products(products, far)
    assert (empty == CEMS_OUTSIDE).all() and none == []


def test_parser_with_an_injected_record_source(tmp_path):
    """The parser's logic without any shapefile: files hold JSON, the injected reader returns ShapeTables."""
    folder = tmp_path / "pkg"
    folder.mkdir()
    ring = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
    layers = {
        "EMSR300_AOI01_DEL_PRODUCT_observedEventA_r1": {
            "fields": ["notation", "dmg_src_id"],
            "records": [{"notation": "Flooded area", "dmg_src_id": "7"},
                        {"notation": "Flooded area", "dmg_src_id": "7;8"}], "shapes": 2},
        "EMSR300_AOI01_DEL_PRODUCT_source_r1": {
            "fields": ["src_id", "source_nam", "src_date", "eventphase"],
            "records": [{"src_id": 7, "source_nam": "RADARSAT-2", "src_date": "2021-05-03", "eventphase": "Post"},
                        {"src_id": 8, "source_nam": "Sentinel-2B", "src_date": "2021-05-04",
                         "eventphase": "Post-event"}], "shapes": None}}
    for stem, spec in layers.items():
        (folder / f"{stem}.dbf").write_text(json.dumps(spec))
        if spec["shapes"]:
            (folder / f"{stem}.shp").write_text("{}")
            (folder / f"{stem}.prj").write_text('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
                                                '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",'
                                                '0.0174532925199433]]')

    def reader(handles):
        spec = json.loads(handles["dbf"])
        shapes = [cems.Shape(5, [tuple(p) for p in ring], [0])] * spec["shapes"] if spec["shapes"] else None
        return ShapeTable(spec["fields"], spec["records"], shapes)
    parsed = read_package(folder, activation="EMSR300", allowed=["EMSR300"], table_reader=reader)
    statuses = [p["source_status"] for p in parsed["polygons"]]
    assert statuses == ["resolved", "ambiguous"]
    assert parsed["polygons"][0]["resolved_source"]["sensor_class"] == "sar_other"
    assert parsed["polygons"][1]["source_reason"] == "multiple_post_event_sources"
    lonlat = cems.Grid("EPSG:4326", (0.25, 0.0, -0.5, 0.0, -0.25, 1.5), 8, 8)       # 0.25 degree pixels
    code, records = rasterise_products(products_of([parsed]), lonlat)
    assert code[2:6, 2:6].tolist() == [[CEMS_FLOOD] * 4] * 4 and code[0, 0] == CEMS_OUTSIDE
    assert [s["reason"] for s in records[0]["sources"]] == ["flood_polygon_source", "multiple_post_event_sources"]
    (folder / "notes_EMSR412.txt").write_text("x")
    with pytest.raises(ValueError, match="other activation"):
        read_package(folder, activation="EMSR300", allowed=["EMSR300"], table_reader=reader)


def test_package_screening_finds_codes_in_tables_and_sidecars(tmp_path):
    folder = tmp_path / "x"
    write_layer(folder / "EMSR300_source", [("emsr", "N", 6, 0), ("name", "C", 10, 0)], [{"emsr": 300, "name": "a"}],
                None)
    assert package_codes(folder, "EMSR300") == set()
    write_layer(folder / "EMSR300_more", [("emsr", "N", 6, 0)], [{"emsr": 858}], None)
    assert package_codes(folder, "EMSR300") == {"EMSR858"}
    (folder / "EMSR300_more.dbf").unlink()
    (folder / "meta.xml").write_text("<a>EMSR<b>412</b></a>")
    assert package_codes(folder, "EMSR300") == {"EMSR412"}


def test_provenance_delta_days_and_classes():
    post = post_pass_time({"passes": [{"role": "pre", "datetime": "2021-04-20T17:30:00Z"},
                                      {"role": "post", "datetime": "2021-05-01T17:30:00Z"}]})
    assert post == {"value": "2021-05-01T17:30:00Z", "precision": "seconds"}
    assert post_pass_time({"post_datetime": "2021-05-01"}) == {"value": "2021-05-01", "precision": "date"}
    chain = {"post_date": "2021-04-28", "post_pass": {"datetime": "2021-05-01T17:30:00.123456Z", "date": "2021-05-01"}}
    assert post_pass_time(chain) == {"value": "2021-05-01T17:30:00Z", "precision": "seconds"}
    assert post_pass_time({"post_date": "2021-04-28"})["precision"] == "unknown"     # a dataset date is no pass
    assert post_pass_time({}) == {"value": None, "precision": "unknown"}
    image = {"value": "2021-05-02T05:30:12Z", "precision": "seconds"}
    assert abs(delta_days(image, post) - (12 * 3600 + 12) / 86400) < 1e-9
    assert delta_days({"value": "2021-05-05", "precision": "date"}, post) == 4.0
    assert delta_days({"value": None, "precision": "unknown"}, post) is None
    assert [provenance_class(d, 1.0, 3.0) for d in (0.5, -1.0, 2.5, -3.5, None)] == \
        ["same_pass", "same_pass", "near", "far", "unknown"]
    source = {"identity": "a", "sensor_class": "optical", "name": "WorldView-3", "phase": "post",
              "time": {"value": "2021-05-03", "precision": "date"}}
    records = [{"product": "p", "version": "r1", "product_px": 100, "sources": [], "product_sources": [source]},
               {"product": "q", "version": None, "product_px": 50,
                "sources": [{"source": None, "flood_px": 9, "reason": "missing_polygon_source_link"}],
                "product_sources": []}]
    rows = provenance_rows("kurosiwo/k1", "EMSR300", records, post, cems_settings({}))
    assert [(r["basis"], r["class"], r["delta_days"], r["sensor_class"]) for r in rows] == [
        ("product_single_post_source", "near", 2.0, "optical"),
        ("missing_polygon_source_link", "unknown", None, "unknown")]


def test_run_cems_offline_with_a_hand_placed_package(tmp_path):
    freeze = _freeze(tmp_path)
    grid = grid64()
    store = TileStore(tmp_path)
    store.write("kurosiwo/k1", "native", {"post": np.zeros((2, 64, 64), np.float16),
                                          "valid": np.ones((64, 64), np.uint8)}, {"grid": grid.to_dict()})
    store.write("kurosiwo/k1", "unified", {"post": np.zeros((2, 64, 64), np.float16)},
                {"post_pass": {"datetime": "2021-05-01T17:30:00Z"}})
    root = _package(tmp_path / "src", grid)
    manual = tmp_path / "cems" / "EMSR300" / "manual"
    manual.mkdir(parents=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root).as_posix())
    (manual / "EMSR300_AOI01_DEL_PRODUCT_VECTORS.zip").write_bytes(buffer.getvalue())
    (manual / "EMSR412_other.zip").write_bytes(buffer.getvalue())             # names another code: ignored
    ctx = ctx_for(tmp_path, freeze)
    out = run_cems(ctx, "dev", offline=True, opener=never, sleep=never)
    assert out["failed"] == 0 and out["refused"] == 0 and out["activations"] == 2   # EMSR300, EMSR500
    layer = store.read("kurosiwo/k1", "cems")
    assert layer["cems"][16, 16] == CEMS_FLOOD and layer["cems"][30, 60] == CEMS_OUTSIDE
    assert layer["meta"]["sensors"] == ["s1", "unknown"]                     # the unresolved trace polygon
    assert layer["meta"]["classes"] == ["same_pass", "unknown"]
    rows = read_csv(tmp_path / "tables" / "provenance.csv")
    assert {r["class"] for r in rows} == {"same_pass", "unknown"} and all(r["tile_id"] == "kurosiwo/k1" for r in rows)
    same = next(r for r in rows if r["class"] == "same_pass")
    assert same["sensor_class"] == "s1" and abs(float(same["delta_days"]) - 0.5001) < 1e-3
    assert (tmp_path / "cems" / "EMSR300" / "DONE").is_file()
    # EMSR500 has no package: recorded, the run goes on
    parsed500 = json.loads((tmp_path / "cems" / "EMSR500" / "parsed.json").read_text())
    assert parsed500["packages"] == []
    # resumable: nothing is parsed or rasterised again
    again = run_cems(ctx, "dev", offline=True, opener=never, sleep=never)
    assert again["failed"] == 0 and len(read_csv(tmp_path / "tables" / "provenance.csv")) == len(rows)
    assert read_jsonl(tmp_path / "build" / "cems_errors.jsonl") == []


def test_run_cems_records_a_failing_activation_and_continues(tmp_path, monkeypatch):
    freeze = _freeze(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("synthetic parse failure")
    monkeypatch.setattr(cems, "parse_activation", broken)
    out = run_cems(ctx_for(tmp_path, freeze), "dev", offline=True, opener=never, sleep=never)
    assert out["failed"] == 2 and out["failed_activations"] == 2
    errors = read_jsonl(tmp_path / "build" / "cems_errors.jsonl")
    assert {e["emsr"] for e in errors} == {"EMSR300", "EMSR500"}
    assert Path(out["provenance"]).is_file()


def test_open_package_screens_before_parsing(tmp_path):
    grid = grid64()
    root = _package(tmp_path / "src", grid)
    gate = CodeGate(["EMSR300"], ["EMSR858"])

    def make(name: str, extra: dict) -> Path:
        path = tmp_path / "dl" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as z:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    z.write(file, file.relative_to(root).as_posix())
            for member, text in extra.items():
                z.writestr(member, text)
        return path
    strict, lenient = cems_settings({}), cems_settings({"labels": {"cems": {"refuse_foreign": False}}})
    reader = cems.shapefile_reader("builtin")
    sealed = make("EMSR300_a.zip", {"notes.txt": "see emsr0858"})
    assert cems.open_package(sealed, "EMSR300", gate, lenient, manual=False, table_reader=reader) is None
    assert not sealed.exists() and not (tmp_path / "dl" / "EMSR300_a_x").exists()     # downloaded: deleted
    hand = make("EMSR300_b.zip", {"notes.txt": "EMSR858"})
    assert cems.open_package(hand, "EMSR300", gate, strict, manual=True, table_reader=reader) is None
    assert hand.exists()                                                              # placed by hand: kept
    foreign = make("EMSR300_c.zip", {"notes.txt": "related to EMSR412"})
    assert cems.open_package(foreign, "EMSR300", gate, strict, manual=False, table_reader=reader) is None
    foreign = make("EMSR300_d.zip", {"notes.txt": "related to EMSR412"})
    parsed = cems.open_package(foreign, "EMSR300", gate, lenient, manual=False, table_reader=reader)
    assert parsed is not None and len(parsed["polygons"]) == 2
    named_member = make("EMSR300_e.zip", {"EMSR412_extra.txt": "x"})                   # a member path names it
    parsed = cems.open_package(named_member, "EMSR300", gate, lenient, manual=False, table_reader=reader)
    assert parsed is not None


def test_run_cems_online_retries_an_incomplete_activation(tmp_path):
    freeze = _freeze(tmp_path)
    grid = grid64()
    TileStore(tmp_path).write("kurosiwo/k1", "native", {"post": np.zeros((2, 64, 64), np.float16)},
                              {"grid": grid.to_dict()})
    root = _package(tmp_path / "src", grid)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root).as_posix())
    url = "https://cems.example.eu/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"
    state = {"zip_fails": True, "calls": []}

    def opener(link, *, code, timeout, max_bytes=None):
        state["calls"].append(link)
        assert code in ("EMSR300", "EMSR500")
        if "dashboard-api" in link:
            body = {"count": 1, "results": [{"activationCode": code, "products": [{"link": url}] if code == "EMSR300"
                                             else []}]}
            return Response(link, 200, {}, json.dumps(body).encode())
        if link == url:
            if state["zip_fails"]:
                raise HttpError(500, link)
            return Response(link, 200, {"Content-Type": "application/zip"}, buffer.getvalue())
        raise HttpError(404, link)                              # legacy portal pages
    cfg = {"labels": {"cems": {"retries": 0}}}
    ctx = ctx_for(tmp_path, freeze, cfg=cfg)
    first = run_cems(ctx, "pilot", opener=opener, sleep=lambda s: None)          # pilot: EMSR300 only
    assert first["failed"] == 1 and not (tmp_path / "cems" / "EMSR300" / "DONE").exists()
    assert json.loads((tmp_path / "cems" / "EMSR300" / "parsed.json").read_text())["complete"] is False
    assert not any("EMSR500" in c for c in state["calls"])
    state["zip_fails"] = False
    second = run_cems(ctx, "pilot", opener=opener, sleep=lambda s: None)
    assert second["failed"] == 0 and (tmp_path / "cems" / "EMSR300" / "DONE").is_file()
    assert TileStore(tmp_path).read("kurosiwo/k1", "cems")["cems"][16, 16] == CEMS_FLOOD
    calls = len(state["calls"])
    third = run_cems(ctx, "pilot", opener=opener, sleep=lambda s: None)            # complete: nothing requested
    assert third["failed"] == 0 and len(state["calls"]) == calls


@pytest.fixture
def served(monkeypatch):
    """A loopback HTTP server of `files` (Range answered with 206 unless the name is in ignore_range; drop_after
    ends the body early once; trickle sends 8 bytes every 50 ms) and the requests it saw (name, Range)."""
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    state = {"files": {}, "requests": [], "drop_after": {}, "trickle": set(), "ignore_range": set()}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name, ask = self.path.lstrip("/"), self.headers.get("Range")
            state["requests"].append((name, ask))
            body = state["files"].get(name)
            if body is None:
                self.send_error(404)
                return
            start = int(ask.split("=")[1].split("-")[0]) if ask and name not in state["ignore_range"] else 0
            if start >= len(body) > 0:
                self.send_response(416)
                self.end_headers()
                return
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Type", "application/zip" if body[:2] == b"PK" else "text/html")
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            payload = body[start:]
            cut = state["drop_after"].pop(name, None)
            try:
                if cut is not None:
                    self.wfile.write(payload[:cut])
                    self.close_connection = True
                elif name in state["trickle"]:
                    for i in range(0, len(payload), 8):
                        self.wfile.write(payload[i:i + 8])
                        self.wfile.flush()
                        time.sleep(0.05)
                else:
                    self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", state
    server.shutdown()
    server.server_close()


def _streaming_client(root, **cfg):
    settings = cems_settings({"labels": {"cems": {"retries": 1, "backoff_s": 0, "timeout_s": 5, **cfg}}})
    return CemsClient(root, CodeGate(["EMSR300"], []), settings, sleep=lambda s: None)


def test_download_streams_resumes_an_early_end_and_refuses_bad_bodies(tmp_path, served):
    base, state = served
    body = b"PK\x03\x04" + bytes(range(256)) * 800
    name = "EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"
    state["files"][name] = body
    state["drop_after"][name] = 50_000
    client = _streaming_client(tmp_path)
    dest = tmp_path / "EMSR300" / "packages" / "a.zip"
    assert client.download(f"{base}/{name}", dest, "EMSR300").read_bytes() == body
    assert state["requests"] == [(name, None), (name, "bytes=50000-")]           # resumed, not restarted
    assert not list(dest.parent.glob("*.part"))
    other = "EMSR300_AOI02_DEL_PRODUCT_r1_VECTORS.zip"                          # a server that ignores Range
    state["files"][other], state["drop_after"][other] = body, 50_000
    state["ignore_range"].add(other)
    assert client.download(f"{base}/{other}", tmp_path / "b.zip", "EMSR300").read_bytes() == body
    page = "EMSR300_AOI03_DEL_PRODUCT_r1_VECTORS.zip"
    state["files"][page] = b"<html>terms</html>"
    with pytest.raises(ValueError, match="not a zip"):
        client.download(f"{base}/{page}", tmp_path / "c.zip", "EMSR300")
    assert not (tmp_path / "c.zip").exists() and not (tmp_path / "c.zip.part").exists()
    small = _streaming_client(tmp_path, max_package_mb=0.1)                     # Content-Length over the cap
    with pytest.raises(ValueError, match="larger than"):
        small.download(f"{base}/{name}", tmp_path / "d.zip", "EMSR300")
    assert not (tmp_path / "d.zip.part").exists()


def test_a_stalled_download_keeps_its_part_and_the_next_run_resumes_it(tmp_path, served):
    base, state = served
    body = b"PK\x03\x04" + b"z" * 20_000
    name = "EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"
    state["files"][name] = body
    state["trickle"].add(name)
    slow = _streaming_client(tmp_path, retries=0, stall_s=0.3, stall_kb=1)
    dest = tmp_path / "a.zip"
    with pytest.raises(TimeoutError, match="stalled"):
        slow.download(f"{base}/{name}", dest, "EMSR300")
    kept = (tmp_path / "a.zip.part").stat().st_size
    assert 0 < kept < len(body) and not dest.exists()
    state["trickle"].clear()
    assert _streaming_client(tmp_path).download(f"{base}/{name}", dest, "EMSR300").read_bytes() == body
    assert state["requests"][-1] == (name, f"bytes={kept}-")


def test_a_stop_ends_a_download_and_keeps_its_part(tmp_path):
    body = b"PK" + b"x" * 1000
    offsets = []
    client = CemsClient(tmp_path, CodeGate(["EMSR300"], []), cems_settings({}), sleep=lambda s: None)

    @contextlib.contextmanager
    def streamer(url, *, code, timeout, offset=0, max_bytes=None):
        offsets.append(offset)

        def chunks():
            for i in range(offset, len(body), 100):
                yield body[i:i + 100]
                if len(offsets) == 1 and i >= 300:
                    client.stop.set()
        headers = {"Content-Length": str(len(body) - offset)}
        if offset:
            headers["Content-Range"] = f"bytes {offset}-{len(body) - 1}/{len(body)}"
        yield cems.Stream(url, 206 if offset else 200, headers, chunks())
    client.streamer = streamer
    url = "https://cems.example.eu/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"
    with pytest.raises(cems._Stopped):
        client.download(url, tmp_path / "a.zip", "EMSR300")
    assert (tmp_path / "a.zip.part").stat().st_size == 400
    client.stop.clear()
    assert client.download(url, tmp_path / "a.zip", "EMSR300").read_bytes() == body and offsets == [0, 400]


def test_proxy_text_shows_host_and_port_only(monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    assert cems.proxy_text().startswith("none")
    monkeypatch.setenv("HTTPS_PROXY", "http://user:secret@127.0.0.1:7897")
    text = cems.proxy_text()
    assert text == "https via 127.0.0.1:7897" and "secret" not in text
    assert cems.content_range("bytes 100-999/1000") == (100, 1000)
    assert cems.content_range("bytes 5-9/*") == (5, None) and cems.content_range("nonsense") == (None, None)


def test_run_cems_fetches_activations_on_background_workers(tmp_path):
    freeze = _freeze(tmp_path)
    grid = grid64()
    for tile in ("kurosiwo/k1", "impactmesh/a"):
        TileStore(tmp_path).write(tile, "native", {"post": np.zeros((2, 64, 64), np.float16)},
                                  {"grid": grid.to_dict()})
    root = _package(tmp_path / "src", grid)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root).as_posix())
    url = "https://cems.example.eu/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"
    threads = []

    def opener(link, *, code, timeout, max_bytes=None):
        threads.append(threading.current_thread().name)
        if "dashboard-api" in link:
            body = {"count": 1, "results": [{"activationCode": code, "products": [{"link": url}] if code == "EMSR300"
                                             else []}]}
            return Response(link, 200, {}, json.dumps(body).encode())
        if link == url:
            return Response(link, 200, {"Content-Type": "application/zip"}, buffer.getvalue())
        raise HttpError(404, link)
    ctx = ctx_for(tmp_path, freeze)
    out = run_cems(ctx, "dev", workers=2, opener=opener, sleep=lambda s: None)
    assert out["failed"] == 0 and threads and all(t.startswith("cems-fetch-") for t in threads)
    assert (tmp_path / "cems" / "EMSR300" / "DONE").is_file() and (tmp_path / "cems" / "EMSR500" / "DONE").is_file()
    status = json.loads((tmp_path / "cems" / "EMSR300" / "parsed.json").read_text())["status"]
    assert status["downloaded"] == 1 and status["mb"] > 0 and status["kept"] == 0
    assert TileStore(tmp_path).read("kurosiwo/k1", "cems")["cems"][16, 16] == CEMS_FLOOD
    calls = len(threads)
    layer = tmp_path / "tiles" / "impactmesh" / "a" / "cems.npz"                  # no product: no provenance rows
    built = layer.stat().st_mtime_ns
    again = run_cems(ctx, "dev", workers=2, opener=opener, sleep=lambda s: None)   # complete: nothing fetched
    assert again["failed"] == 0 and len(threads) == calls
    assert layer.stat().st_mtime_ns == built                                      # and nothing rasterised again
    with pytest.raises(cems.ConfigError):
        run_cems(ctx, "dev", workers=0, opener=never, sleep=never)


def test_dbf_screening_still_decodes_escaped_codes(tmp_path):
    folder = tmp_path / "pkg"
    folder.mkdir()
    for i, text in enumerate(["EMSR&#56;58", "EMS%52412", "plain text", "emsr<b>9</b>77"]):
        write_layer(folder / f"EMSR300_t{i}", [("note", "C", 20, 0)], [{"note": "river"}, {"note": text}], None)
    assert package_codes(folder, "EMSR300") == {"EMSR858", "EMSR412", "EMSR977"}


def _old_polygon_geometry(points, parts):
    """The pure-Python assembly the vectorised one replaces (every exterior tested, in order)."""
    def area(ring):
        return 0.5 * sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]))

    def inside(point, ring):
        x, y = point
        hit = False
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
            if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / ((y1 - y0) or 1e-300) + x0:
                hit = not hit
        return hit
    bounds = list(parts) + [len(points)]
    rings = [[tuple(p[:2]) for p in points[a:b]] for a, b in zip(bounds, bounds[1:]) if b - a >= 3]
    exteriors, holes = [], []
    for ring in rings:
        (exteriors if area(ring) < 0 else holes).append(ring)
    polygons = [[ring] for ring in exteriors]
    for hole in holes:
        owner = next((poly for poly in polygons if inside(hole[0], poly[0])), None)
        if owner is None:
            polygons.append([hole])
        else:
            owner.append(hole)
    coords = [[[list(p) for p in ring] for ring in poly] for poly in polygons]
    return {"type": "Polygon", "coordinates": coords[0]} if len(coords) == 1 else \
        {"type": "MultiPolygon", "coordinates": coords}


def test_vectorised_ring_assembly_matches_the_reference():
    rng = np.random.default_rng(7)
    for _ in range(40):
        points, parts = [], []
        for k in range(int(rng.integers(1, 12))):
            cx, cy, r = rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0.2, 3)
            n = int(rng.integers(3, 30))
            angles = np.sort(rng.uniform(0, 2 * np.pi, n))
            ring = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in angles]     # counter-clockwise: a hole
            if rng.random() < 0.5:
                ring = ring[::-1]                                                 # clockwise: an exterior
            parts.append(len(points))
            points += ring + [ring[0]]
        assert polygon_geometry(points, parts) == _old_polygon_geometry(points, parts)


def test_a_tile_window_keeps_only_polygons_that_meet_the_tiles(tmp_path):
    grid = grid64()
    root = _package(tmp_path, grid)
    reader = cems.shapefile_reader("builtin")
    full = read_package(root, activation="EMSR300", allowed=["EMSR300"], table_reader=reader)
    near = read_package(root, activation="EMSR300", allowed=["EMSR300"], table_reader=reader,
                        window=cems.tile_window([grid]))
    assert near["polygons"] == full["polygons"] and near["domains"] == full["domains"]
    assert near["audit"]["outside_window"] == 0 and near["audit"]["vertices"] == full["audit"]["vertices"] > 0
    far = read_package(root, activation="EMSR300", allowed=["EMSR300"], table_reader=reader,
                       window=cems.tile_window([grid64(x0=600000.0)]))
    assert far["polygons"] == [] and far["domains"] == []
    assert far["audit"]["outside_window"] == len(full["polygons"]) + len(full["domains"])
    assert far["sources"] == full["sources"]                              # tables are kept whatever the window


def test_a_windowed_parse_serves_only_its_tiles(tmp_path):
    folder = tmp_path / "EMSR300"
    folder.mkdir()
    assert not cems._reusable(folder, ["a"])
    cems.write_json(folder / "parsed.json", {"complete": True, "packages": []})            # an older run: no window
    assert cems._reusable(folder, ["a", "b"])
    cems.write_json(folder / "parsed.state.json", {"complete": True, "window": {"tiles": ["a"]}})
    assert cems._reusable(folder, ["a"]) and not cems._reusable(folder, ["a", "b"])
    cems.write_json(folder / "parsed.state.json", {"complete": False, "window": None})
    assert not cems._reusable(folder, ["a"])


def test_compact_json_is_strict_even_with_nan(tmp_path):
    from obsflood.io import write_json
    path = write_json(tmp_path / "a.json", {"x": [1.5, float("nan")], "y": "é"}, compact=True)
    assert path.read_text(encoding="utf-8") == '{"x":[1.5,null],"y":"é"}\n'
    assert write_json(tmp_path / "b.json", {"x": [1, 2]}, compact=True).read_text() == '{"x":[1,2]}\n'


def test_package_groups_skip_bundles_and_keep_candidates():
    links = ["https://h/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip", "https://h/EMSR300_AOI01_DEL_PRODUCT_r2_VECTORS.zip",
             "https://h/EMSR300_AOI01_DEL_PRODUCT_r3_VECTORS.zip", "https://h/EMSR300_AOI01_DEL_PRODUCT_r4_VECTORS.zip",
             "https://h/EMSR300_AOI01_GRA_PRODUCT_r1_VECTORS.zip", "https://h/EMSR300_AOI02_BLP_v1.zip",
             "https://h/EMSR300_products.zip"]
    groups, left, skipped = cems.package_groups(links, 10)
    assert skipped == 1 and left == [] and not any("products" in u for g in groups for u in g)
    assert groups[0] == ["https://h/EMSR300_AOI01_DEL_PRODUCT_r4_VECTORS.zip",              # best first, at most 3
                         "https://h/EMSR300_AOI01_DEL_PRODUCT_r3_VECTORS.zip",
                         "https://h/EMSR300_AOI01_DEL_PRODUCT_r2_VECTORS.zip"]
    assert groups[1] == ["https://h/EMSR300_AOI02_BLP_v1.zip"]
    assert [g[0] for g in groups] == choose(links, 10)[0][:2]                       # the same first choice
    only, _, skipped = cems.package_groups(["https://h/EMSR300_products.zip"], 10)    # a bundle alone is used
    assert only == [["https://h/EMSR300_products.zip"]] and skipped == 0


def test_an_aoi_falls_back_to_its_next_package(tmp_path):
    gate = CodeGate(["EMSR300"], [])
    good = "https://h/EMSR300_AOI01_DEL_PRODUCT_r1_VECTORS.zip"
    bad = "https://h/EMSR300_AOI01_DEL_PRODUCT_r2_VECTORS.zip"
    busy = "https://h/EMSR300_AOI02_DEL_PRODUCT_r2_VECTORS.zip"
    links = (good, bad, busy, busy.replace("r2", "r1"))
    record = {"count": 1, "results": [{"activationCode": "EMSR300", "products": [{"link": u} for u in links]}]}
    calls = []

    def opener(url, *, code, timeout, max_bytes=None):
        calls.append(url)
        if "dashboard-api" in url:
            return Response(url, 200, {}, json.dumps(record).encode())
        if url == bad:
            return Response(url, 200, {"Content-Type": "application/zip"}, b"<html>not here</html>")
        if url == busy:
            raise HttpError(503, url)
        return Response(url, 200, {}, b"PK\x03\x04zip")
    client = CemsClient(tmp_path, gate, cems_settings({"labels": {"cems": {"retries": 0}}}), opener=opener,
                        sleep=lambda s: None)
    archives, status = cems.fetch_packages(client, "EMSR300", cems_settings({}))
    assert [a.name.split("_VECTORS")[0] for a in archives] == ["EMSR300_AOI01_DEL_PRODUCT_r1"]
    assert status["fallbacks"] == [f"{cems.file_name(bad)} -> {cems.file_name(good)}"]
    assert len(status["failed"]) == 1 and "503" in status["failed"][0]               # a server error is not replaced
    assert not any(c.endswith("AOI02_DEL_PRODUCT_r1_VECTORS.zip") for c in calls)


def test_refusals_count_deny_list_codes(tmp_path):
    grid = grid64()
    root = _package(tmp_path / "src", grid)
    gate = CodeGate(["EMSR300"], ["EMSR858"])

    def make(name: str, extra: dict) -> Path:
        path = tmp_path / "EMSR300" / "packages" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as z:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    z.write(file, file.relative_to(root).as_posix())
            for member, text in extra.items():
                z.writestr(member, text)
        return path
    archives = [make("EMSR300_a.zip", {"notes.txt": "related to EMSR412"}),
                make("EMSR300_b.zip", {"EMSR412_list.txt": "and emsr0858"}),          # a member name, then content
                make("EMSR300_c.zip", {})]
    client = CemsClient(tmp_path, gate, cems_settings({}), opener=never, sleep=never)
    parsed = cems.parse_activation(client, "EMSR300", cems_settings({}), offline=True,
                                   table_reader=cems.shapefile_reader("builtin"),
                                   fetched=(archives, {"record": "offline", "failed": []}))
    assert parsed["refused_counts"] == {"packages": 2, "deny_list": 1} and len(parsed["packages"]) == 1
    assert parsed["refused"][1].startswith("EMSR300_b.zip: names 2 other activation code(s), 1 on the deny-list")
    assert json.loads((tmp_path / "EMSR300" / "parsed.state.json").read_text())["refused_counts"]["packages"] == 2


def test_polygon_pixels_match_one_burn_per_polygon():
    """Regression (speed): rasterise_products burnt every flood polygon over the full grid; _polygon_pixels takes the
    pixels of all polygons from a few rasterize calls and must give exactly what one burn per polygon gives,
    with overlaps of two (attributed to both) and of three or more (exact fallback), and a self-overlapping
    multipart geometry."""
    from obsflood.labels.cems import _burn, _polygon_pixels
    grid = grid64()
    a, _, c, _, e, f = grid.transform[:6]

    def box(r0, c0, r1, c1):
        x0, x1 = c + a * c0, c + a * c1
        y0, y1 = f + e * r0, f + e * r1
        return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
    rng = np.random.default_rng(4)
    singles = [box(r, q, r + int(rng.integers(2, 9)), q + int(rng.integers(2, 9)))
               for r, q in zip(rng.integers(0, 56, 40), rng.integers(0, 56, 40))]
    two = [box(0, 0, 10, 10), box(5, 5, 15, 15), box(30, 30, 33, 33)]                # overlaps of two at most
    self_overlap = {"type": "MultiPolygon", "coordinates": [box(40, 40, 50, 50)["coordinates"],
                                                            box(45, 45, 55, 55)["coordinates"]]}
    for geometries in (singles, two, two + [self_overlap], [box(0, 0, 8, 8)] * 3, [box(2, 2, 4, 4)], []):
        got = _polygon_pixels(geometries, grid)
        want = [np.flatnonzero(_burn([g], grid)) for g in geometries]
        assert len(got) == len(want)
        for x, y in zip(got, want):
            np.testing.assert_array_equal(x, y)
