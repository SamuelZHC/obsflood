"""configs/exposure.yaml and ExposureRules: the registered facts, the per-dataset decisions, the GEOID-X split record
(verified, never printed) and the sealed code sets handed to the readers."""
from __future__ import annotations

import json
import logging

import pytest
import yaml

import corpus_fakes as fakes
from obsflood.config import ConfigError, LocalPaths, load_config
from obsflood.corpus.exposure import ExposureRules, geoidx_split_path, load_geoidx_test, load_rules, normalise_code


def _local(tmp_path, **extra) -> LocalPaths:
    return LocalPaths(source=tmp_path / "lp.yaml", raw={}, weights={}, corpus_root=tmp_path / "corpus",
                      runs_root=tmp_path / "runs", cache_root=tmp_path / "cache", extra=extra)


def _rules(tmp_path, **kwargs) -> ExposureRules:
    path = fakes.write_geoidx_split(tmp_path / "records" / "geoidx_split.json", **kwargs)
    return ExposureRules.load("configs/exposure.yaml", _local(tmp_path, geoidx_split=str(path)), geoid_main=True)


def row(dataset, **values):
    base = {"dataset": dataset, "part": "", "official_split": "", "emsr": "", "event_id": f"{dataset}:x"}
    base.update(values)
    return base


def test_registered_facts_and_decisions(tmp_path):
    rules = _rules(tmp_path)
    cases = [
        (row("kurosiwo", official_split="test", event_id="kurosiwo:205"), "sealed"),
        (row("kurosiwo", official_split="TEST ", event_id="kurosiwo:999"), "sealed"),
        (row("kurosiwo", official_split="", event_id="kurosiwo:1111013"), "sealed"),       # TEST event, split lost
        (row("kurosiwo", official_split="validation", event_id="kurosiwo:279"), "read"),
        (row("kurosiwo", official_split="train", event_id="kurosiwo:273"), "read"),
        (row("impactmesh", emsr="EMSR277", part="test"), "sealed"),                         # name-only code
        (row("impactmesh", emsr="EMSR0858"), "sealed"),
        (row("impactmesh", emsr="EMSR118"), "open"),                                        # identity-gated
        (row("impactmesh", emsr="EMSR857"), "open"),
        (row("impactmesh", emsr="EMSR500", part="test", official_split="holdout"), "read"),
        (row("geoid", part="heldout", emsr="EMSR858"), "sealed"),
        (row("geoid", part="heldout", emsr="EMSR865"), "read"),
        (row("geoid", part="heldout", emsr="EMSR999"), "sealed"),                           # fail closed
        (row("geoid", part="main", emsr="EMSR162"), "read"),
        (row("geoid", part="main", emsr="EMSR901"), "sealed"),                              # GEOID-X test part
        (row("geoid", part="main", emsr="EMSR205"), "sealed"),                              # Kuro TEST code
        (row("geoid", part="main", emsr="EMSR950"), "open"),
        (row("c2sms"), "read"),
        (row("sen1floods11", official_split="bolivia"), "comparability"),
        (row("sen1floods11", official_split="test"), "comparability"),
        (row("sen1floods11", official_split="valid"), "read"),
        (row("gf_floodnet"), "xsensor"),
    ]
    for r, expected in cases:
        assert rules.of(r) == expected, r
    assert rules.links == [("kurosiwo:273", "kurosiwo:277"), ("kurosiwo:562", "kurosiwo:567")]
    assert rules.decide(row("c2sms")) == ("read", "c2sms:default")
    assert rules.name_only("impactmesh", "EMSR561") and not rules.name_only("impactmesh", "EMSR118")
    assert not rules.name_only("geoid", "EMSR561")
    assert rules.catalogue_date("EMSR277") == "2018-03-27" and rules.catalogue_date("kurosiwo:1111012") == "2022-03-06"
    assert rules.catalogue_date("EMSR999") == ""
    with pytest.raises(ConfigError):
        rules.of(row("t2"))


def test_sealed_codes_for_the_readers(tmp_path):
    rules = _rules(tmp_path)
    sealed = rules.sealed_codes
    assert set(sealed.geoid_main_test) == set(fakes.GEOIDX_TEST)
    assert set(sealed.geoid_reserved) == {"EMSR858", "EMSR861", "EMSR864", "EMSR866", "EMSR868", "EMSR870"}
    assert {"EMSR205", "EMSR277", "EMSR858"} <= set(sealed.impactmesh_name_only)
    assert set(sealed.kuro_test_codes) == {"EMSR205", "EMSR277", "EMSR321", "EMSR411", "EMSR445", "EMSR561", "EMSR562"}
    assert sealed.name_only_dates["EMSR562"] == "2022-01-29"
    try:
        from obsflood.corpus.readers.base import SealedCodes
    except ImportError:
        pass
    else:
        assert isinstance(sealed, SealedCodes)
    # never printed: neither the rules' repr nor their summary names a GEOID-X test code
    text = repr(rules) + json.dumps(rules.summary())
    assert not any(code in text for code in fakes.GEOIDX_TEST)
    with pytest.raises(KeyError):
        rules.set_members("geoidx_test")


def test_geoidx_split_record_is_verified_and_never_named(tmp_path):
    path = tmp_path / "records" / "geoidx_split.json"
    record = yaml.safe_load(open("configs/exposure.yaml", encoding="utf-8"))
    fakes.write_geoidx_split(path, tamper=True)
    with pytest.raises(ConfigError) as info:
        load_geoidx_test(path, record)
    assert "altered" in str(info.value) and not any(c in str(info.value) for c in fakes.GEOIDX_TEST)
    fakes.write_geoidx_split(path, dev=fakes.GEOIDX_DEV[:-1] + ["EMSR901"])
    with pytest.raises(ConfigError) as info:
        load_geoidx_test(path, record)
    assert "share" in str(info.value) and "EMSR901" not in str(info.value)
    fakes.write_geoidx_split(path, dev=fakes.GEOIDX_DEV[:-1] + ["EMSR999"])
    with pytest.raises(ConfigError):                                   # dev part differs from geoid_main_dev
        load_geoidx_test(path, record)
    with pytest.raises(ConfigError):
        load_geoidx_test(tmp_path / "missing.json", record)
    fakes.write_geoidx_split(path)
    assert load_geoidx_test(path, record) == frozenset(fakes.GEOIDX_TEST)
    # only the local paths key names a record (no default location); without it the part comes from the freeze,
    # and a corpus without a freeze cannot decide the GEOID main tree
    other = fakes.write_geoidx_split(tmp_path / "elsewhere.json", test=["EMSR903"])
    assert geoidx_split_path(record, _local(tmp_path, geoidx_split=str(other))) == other
    assert geoidx_split_path(record, _local(tmp_path)) is None and geoidx_split_path(record, None) is None
    for local in (_local(tmp_path), None):
        with pytest.raises(ConfigError, match="no freeze") as info:
            ExposureRules.load("configs/exposure.yaml", local, geoid_main=True)
        assert "TRACE" not in str(info.value) and "corpus.geoid_main: false" in str(info.value)
    # a GEOID main-tree row cannot be decided without the record
    rules = ExposureRules.load("configs/exposure.yaml", None, geoid_main=False)
    assert rules.of(row("geoid", part="heldout", emsr="EMSR857")) == "read"
    assert rules.of(row("geoid", part="main", emsr="EMSR162")) == "read"
    with pytest.raises(ConfigError):
        rules.of(row("geoid", part="main", emsr="EMSR950"))
    # the study config switch
    cfg = load_config("configs/data.yaml", ["corpus.geoid_main=false"])
    assert not load_rules(cfg, None).geoidx_loaded


def test_record_cross_checks(tmp_path):
    record = yaml.safe_load(open("configs/exposure.yaml", encoding="utf-8"))
    ExposureRules(record, path="x")                                    # the repository record is consistent

    def broken(mutate) -> None:
        data = yaml.safe_load(open("configs/exposure.yaml", encoding="utf-8"))
        mutate(data)
        with pytest.raises(ConfigError):
            ExposureRules(data, path="x")

    broken(lambda d: d["sets"]["kuro_test_events"].remove("kurosiwo:561"))
    broken(lambda d: d["sets"]["impactmesh_name_only_codes"].remove("EMSR858"))
    broken(lambda d: d["sets"]["impactmesh_identity_gated_codes"].append("EMSR12345"))
    broken(lambda d: d["sets"].__setitem__("geoid_reserved", d["sets"]["geoid_reserved"] + ["EMSR857"]))
    broken(lambda d: d["datasets"]["c2sms"].__setitem__("default", "maybe"))
    broken(lambda d: d["datasets"]["geoid"]["rules"].append({"when": {"emsr_in": "nowhere"}, "exposure": "read"}))
    broken(lambda d: d["datasets"]["geoid"]["rules"].append({"when": {"colour": ["red"]}, "exposure": "read"}))
    broken(lambda d: d["sets"].__setitem__("geoidx_test", ["EMSR1"]))
    broken(lambda d: d["links"].append({"events": ["kurosiwo:1", "kurosiwo:1"]}))
    broken(lambda d: d.__setitem__("schema", "other"))
    broken(lambda d: d["datasets"].__setitem__("unknown", {"default": "read"}))


def test_normalise_code():
    assert normalise_code("EMSR0151") == "EMSR151" and normalise_code(" EMSR7 ") == "EMSR7"
    assert normalise_code("emsr7") == "" and normalise_code("") == "" and normalise_code(None) == ""


def test_loading_logs_counts_only(tmp_path, monkeypatch):
    """Ingest logs the rules' summary: the GEOID-X test codes never reach the console."""
    from obsflood.corpus.ingest import run_ingest
    ctx = fakes.make_world(tmp_path, monkeypatch)
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Keep()
    logging.getLogger("obsflood").addHandler(handler)
    try:
        run_ingest(ctx)
    finally:
        logging.getLogger("obsflood").removeHandler(handler)
    text = "\n".join(records)
    assert "geoidx_test" in text and not any(code in text for code in fakes.GEOIDX_TEST)
