"""Exposure rules (configs/exposure.yaml): which labels were read before, which stay sealed, which events depend.

Every manifest row gets one exposure state (schema.EXPOSURE) from its dataset's rules: the first rule whose conditions
all hold decides, else the dataset default. corpus/split.py turns the states into roles per dependency cluster. The
record also yields the sealed code sets the readers need (readers.base.SealedCodes): the ImpactMesh name-only codes,
the GEOID reserved codes and the GEOID-X test part.

The GEOID-X test part (the sealed test activations of the GEOID main tree; never listed in the record) comes from one
function, geoidx_test(), used by ingest, split, build, the GEOID fetch and the GEOID reader alike:
1. an explicitly configured split record (paths.obsflood.geoidx_split, normally unset): its split_sha256 is verified;
2. else the freeze in use (corpus.freeze_id, else frozen/CURRENT): the codes are derived from its manifest and its
   exposure record (derive_geoidx_test: the GEOID main-tree rows that are sealed only by the GEOID-X rule) and checked
   by re-deciding every frozen GEOID row with them; any difference fails closed. A GEOID activation the freeze does not
   hold has an unknown membership: the rules refuse to decide it (ConfigError) instead of calling it open;
3. else (a new corpus) a ConfigError: the record is needed, or corpus.geoid_main: false leaves the main tree out.
ObsFlood reads nothing from the older TRACE-Flood checkout. The GEOID-X test codes are never logged and never put in
an error message (summaries give counts; the manifest's emsr column names each row's own code like for every other
row).
"""
from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import ConfigError, LocalPaths, get, load_yaml, resolve
from ..io import dumps, read_json, sha256_bytes, sha256_file
from ..schema import DATASETS, EXPOSURE

SCHEMA = "obsflood.exposure"
DEFAULT_PATH = "configs/exposure.yaml"
CODE = re.compile(r"^EMSR0*(\d+)$")
LIST_CONDITIONS = ("official_split", "part")              # the row value is one of a list (case-insensitive)
SET_CONDITIONS = {"emsr_in": "emsr", "event_in": "event_id"}   # the row value is a member of a named set
DYNAMIC_SETS = ("geoidx_test",)                           # sets that come from outside the record
HELDOUT_PARTS = ("heldout",)


def normalise_code(value: Any) -> str:
    """'EMSR0151' -> 'EMSR151'; '' for anything that is not one EMSR code."""
    match = CODE.match(str(value or "").strip())
    return f"EMSR{int(match.group(1))}" if match else ""


def canonical_hash(value: Any) -> str:
    """sha256 of the sorted-key JSON text (the TRACE-Flood canonical_hash of split records)."""
    return sha256_bytes(dumps(value, indent=None, sort_keys=True).encode("utf-8"))


def is_heldout_part(part: str) -> bool:
    return str(part or "").strip().lower() in HELDOUT_PARTS


# ------------------------------------------------------------------ the readers' sealed code sets
@dataclass
class _SealedCodes:
    """Fallback with the fields of readers.base.SealedCodes (used only when that module is not importable)."""
    kuro_test_split: str = "test"
    kuro_test_codes: set = field(default_factory=set)
    impactmesh_name_only: set = field(default_factory=set)
    geoid_reserved: set = field(default_factory=set)
    geoid_main_test: set = field(default_factory=set, repr=False)
    name_only_dates: dict = field(default_factory=dict)


def make_sealed_codes(**fields):
    """A readers.base.SealedCodes (or the field-compatible fallback when the readers package is absent)."""
    try:
        from .readers.base import SealedCodes
    except ImportError:
        SealedCodes = _SealedCodes  # noqa: N806 - same fields
    try:
        return SealedCodes(**fields)
    except TypeError as exc:
        raise ConfigError(f"readers.base.SealedCodes does not take the fields {sorted(fields)} ({exc})") from exc


# ------------------------------------------------------------------ the GEOID-X test part
@dataclass(frozen=True)
class GeoidxTest:
    """The GEOID-X test part: its codes (never printed), where they came from ('split record' and its path, or
    'freeze' and its id) and, when derived from a freeze, the GEOID activations the freeze holds (`known`): only their
    membership is decided. `known` is None for a split record (every activation decided)."""
    codes: frozenset = field(repr=False)
    source: str
    origin: str
    known: frozenset | None = field(default=None, repr=False)

    def knows(self, code: Any) -> bool:
        """Whether this part decides the membership of activation `code`."""
        return self.known is None or normalise_code(code) in self.known

    def describe(self) -> str:
        """Counts only (safe to log)."""
        return f"the {self.source} {self.origin} ({len(self.codes)} activations sealed)"


_DERIVED: dict[tuple, GeoidxTest] = {}                  # freeze directory and file digests -> derived part
_SAID: set[tuple] = set()                               # parts whose origin was logged in this process


def _say(part: GeoidxTest) -> None:
    key = (part.source, part.origin, len(part.codes))
    if key not in _SAID:                                 # once per process, however many readers ask
        _SAID.add(key)
        from ..console import get_logger
        get_logger("corpus").info(f"geoid: GEOID-X test part from {part.describe()}")


def geoidx_split_path(record: Mapping, local: LocalPaths | None) -> Path | None:
    """paths.obsflood.<geoidx_split.local_paths_key> (normally unset), or None. There is no default location: without
    it the GEOID-X test part comes from the freeze (geoidx_test)."""
    spec = record.get("geoidx_split") or {}
    key = str(spec.get("local_paths_key", "geoidx_split"))
    extra = getattr(local, "extra", None) or {}
    return resolve(extra[key]) if extra.get(key) else None


def load_geoidx_test(path: str | Path, record: Mapping) -> frozenset[str]:
    """The GEOID-X test codes of an intact split record. Errors give counts only, never codes."""
    path = Path(path)
    spec = record.get("geoidx_split") or {}
    if not path.is_file():
        raise ConfigError(f"{path}: the GEOID-X split record named by paths.obsflood.geoidx_split is missing; correct "
                          "the path, or remove the key to derive the GEOID-X test part from the freeze")
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: the GEOID-X split record cannot be read ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the GEOID-X split record is not a JSON object")
    schema = spec.get("schema")
    if schema and data.get("schema") not in (None, schema):
        raise ConfigError(f"{path}: schema {data.get('schema')!r}, expected {schema!r}")
    if "split_sha256" in data:
        rest = {k: v for k, v in data.items() if k != "split_sha256"}
        if canonical_hash(rest) != data["split_sha256"]:
            raise ConfigError(f"{path}: the GEOID-X split record was altered after it was written (split_sha256)")
    key = str(spec.get("key", "test"))
    values = data.get(key)
    if not isinstance(values, list) or not values:
        raise ConfigError(f"{path}: key {key!r} must be a nonempty list of EMSR codes")
    codes = {normalise_code(v) for v in values}
    bad = sum(1 for v in values if not normalise_code(v) or str(v).strip() != normalise_code(v))
    if bad or len(codes) != len(values):
        raise ConfigError(f"{path}: {bad} malformed and {len(values) - len(codes)} duplicate entries in {key!r}")
    dev = data.get("dev")
    if isinstance(dev, list):
        dev_codes = {normalise_code(v) for v in dev}
        if dev_codes & codes:
            raise ConfigError(f"{path}: the dev and {key} parts share {len(dev_codes & codes)} code(s)")
        listed = {normalise_code(v) for v in (record.get("sets") or {}).get("geoid_main_dev") or []}
        if listed and dev_codes != listed:
            raise ConfigError(f"{path}: its dev part ({len(dev_codes)} codes) differs from exposure.yaml "
                              f"sets.geoid_main_dev ({len(listed)} codes)")
    return frozenset(codes)


def derive_geoidx_test(rows: Sequence[Mapping], record: Mapping, *, origin: str = "",
                       path: str | Path | None = None) -> GeoidxTest:
    """The GEOID-X test part a frozen manifest was decided with, from its rows and its exposure record.

    Every GEOID row is decided with an empty GEOID-X part; a row whose frozen exposure then differs must be a main-tree
    row with a code whose frozen state is the one a GEOID-X rule assigns: its code belongs to the part. Rows decided
    by an earlier rule (reserved, Kuro TEST, held-out, development) never reach the GEOID-X rule and add nothing. The
    candidate set is then checked by re-deciding every GEOID row with it: each must equal its frozen exposure. Any
    unexplained row, any difference, or no GEOID-X row at all is a ConfigError (counts only). `known` holds the GEOID
    activations of the rows: the membership of any other activation stays unknown."""
    where = f"freeze {origin}" if origin else "the frozen manifest"
    blank = ExposureRules(record, path=path, geoidx_test=frozenset())
    targets = blank.geoidx_exposures()
    geoid = [r for r in rows if str(r.get("dataset", "")) == "geoid"]
    main = sum(1 for r in geoid if blank.needs_geoidx(r))
    codes: set[str] = set()
    unexplained = 0
    for row in geoid:
        if blank.of(row) == row.get("exposure"):
            continue
        code = normalise_code(row.get("emsr"))
        if code and blank.needs_geoidx(row) and row.get("exposure") in targets:
            codes.add(code)
        else:
            unexplained += 1
    if unexplained:
        raise ConfigError(f"{where}: {unexplained} of its {len(geoid)} GEOID rows differ from its exposure record for "
                          "a reason other than the GEOID-X test part: the part cannot be derived (fail closed); "
                          "configure the split record (paths.obsflood.geoidx_split)")
    if not codes:
        raise ConfigError(f"{where}: none of its {main} GEOID main-tree rows is sealed by the GEOID-X rule of its "
                          "exposure record, so the GEOID-X test part cannot be derived from it; configure the split "
                          "record (paths.obsflood.geoidx_split), or set corpus.geoid_main: false")
    check = ExposureRules(record, path=path, geoidx_test=frozenset(codes))
    differ = sum(1 for row in geoid if check.of(row) != row.get("exposure"))
    if differ:
        raise ConfigError(f"{where}: re-deciding its {len(geoid)} GEOID rows with the {len(codes)} derived GEOID-X "
                          f"test activation(s) changes {differ} row(s): the derivation is ambiguous (fail closed); "
                          "configure the split record (paths.obsflood.geoidx_split)")
    known = frozenset(c for c in (normalise_code(r.get("emsr")) for r in geoid) if c)
    return GeoidxTest(frozenset(codes), "freeze", origin, known)


def _freeze_part(freeze) -> GeoidxTest:
    """The derived part of a loaded freeze (cached per freeze directory and file digests)."""
    key = (str(Path(freeze.directory).resolve()), tuple(sorted((freeze.record.get("files") or {}).items())))
    if key not in _DERIVED:
        exposure = Path(freeze.directory) / "exposure.yaml"
        _DERIVED[key] = derive_geoidx_test(freeze.manifest, load_yaml(exposure), origin=freeze.freeze_id,
                                           path=exposure)
    return _DERIVED[key]


def _active_part(local: LocalPaths | None, cfg: Mapping | None) -> GeoidxTest | None:
    """The derived part of the freeze in use (corpus.freeze_id, else frozen/CURRENT under corpus_root); None when the
    corpus has no freeze. A freeze that fails its verification is a ConfigError."""
    from ..freeze import FreezeError, current_id, frozen_root, load_freeze
    root = getattr(local, "corpus_root", None)
    if root is None:
        return None
    fid = get(cfg or {}, "corpus.freeze_id") or current_id(root)
    if not fid:
        return None
    try:
        files = read_json(frozen_root(root) / str(fid) / "freeze.json").get("files") or {}
        key = (str((frozen_root(root) / str(fid)).resolve()), tuple(sorted(files.items())))
    except (OSError, ValueError, AttributeError):
        key = None
    if key in _DERIVED:
        return _DERIVED[key]
    try:
        freeze = load_freeze(root, str(fid))
    except FreezeError as exc:
        raise ConfigError(f"the GEOID-X test part cannot be derived from the freeze: {exc}") from exc
    return _freeze_part(freeze)


def geoidx_test(local: LocalPaths | None, cfg: Mapping | None = None, *, record: Mapping | None = None,
                freeze=None) -> GeoidxTest:
    """The GEOID-X test part (module docstring): the split record of paths.obsflood.geoidx_split when configured
    (split_sha256 verified), else derived from `freeze` or the freeze in use, else a ConfigError. `record` is the
    exposure record whose geoidx_split block applies (default: corpus.exposure of `cfg`). Logs its origin once,
    counts only."""
    if record is None:
        record = load_yaml(resolve(get(cfg or {}, "corpus.exposure", DEFAULT_PATH)))
    path = geoidx_split_path(record, local)
    if path is not None:
        part = GeoidxTest(load_geoidx_test(path, record), "split record", str(path))
    else:
        part = _freeze_part(freeze) if freeze is not None else _active_part(local, cfg)
        if part is None:
            where = Path(getattr(local, "corpus_root", None) or "<corpus_root>") / "frozen"
            raise ConfigError("the GEOID-X test part (the sealed test activations of the GEOID main tree) is unknown: "
                              f"no freeze under {where} to derive it from and no split record configured "
                              "(paths.obsflood.geoidx_split). A new corpus needs that record; or set "
                              "corpus.geoid_main: false to leave the GEOID main tree out")
    _say(part)
    return part


# ------------------------------------------------------------------ rules
@dataclass(frozen=True)
class Rule:
    when: tuple                      # ((condition, value), ...); value: tuple of strings or a set name
    exposure: str
    label: str                       # '<dataset>:<index>' (tables count rows per rule)
    source: str = ""


class ExposureRules:
    """The parsed, cross-checked exposure record. `of(row)` decides a row's exposure state. The GEOID-X test part is
    `geoidx` (a GeoidxTest: codes and the activations it decides) or the bare codes `geoidx_test`; None: not loaded."""

    def __init__(self, record: Mapping, *, path: str | Path | None = None, geoidx_test: frozenset | None = None,
                 sha256: str = "", geoidx: GeoidxTest | None = None):
        self.record = dict(record)
        self.path = Path(path) if path else None
        self.sha256 = sha256 or sha256_bytes(json.dumps(self.record, sort_keys=True, default=str).encode("utf-8"))
        self._geoidx = geoidx
        self._geoidx_test = frozenset(geoidx.codes) if geoidx is not None else geoidx_test
        if self.record.get("schema") != SCHEMA:
            raise ConfigError(f"{self.path}: schema {self.record.get('schema')!r}, expected {SCHEMA!r}")
        self._sets = self._parse_sets(self.record.get("sets") or {})
        self._catalogue = self._parse_catalogue(self.record.get("kuro_catalogue") or {})
        self._rules = self._parse_rules(self.record.get("datasets") or {})
        self._links = self._parse_links(self.record.get("links") or [])
        self._cross_check()

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str | Path | None = None, local: LocalPaths | None = None, *, geoid_main: bool = True,
             cfg: Mapping | None = None, freeze=None) -> "ExposureRules":
        """Read the record; with `geoid_main` the GEOID-X test part is required (geoidx_test: the configured split
        record, else `freeze` or the freeze in use; ConfigError when neither exists)."""
        path = resolve(path or DEFAULT_PATH)
        record = load_yaml(path)
        geoidx = geoidx_test(local, cfg, record=record, freeze=freeze) if geoid_main else None
        return cls(record, path=path, geoidx=geoidx, sha256=sha256_file(path))

    def _parse_sets(self, raw: Mapping) -> dict[str, frozenset]:
        sets = {}
        for name, values in raw.items():
            if name in DYNAMIC_SETS:
                raise ConfigError(f"{self.path}: set {name!r} is read from its record and may not be listed")
            if not isinstance(values, list):
                raise ConfigError(f"{self.path}: sets.{name} must be a list")
            sets[str(name)] = frozenset(str(v).strip() for v in values)
        return sets

    def _parse_catalogue(self, raw: Mapping) -> dict[str, dict]:
        out = {}
        for actid, values in raw.items():
            if not isinstance(values, (list, tuple)) or len(values) != 3:
                raise ConfigError(f"{self.path}: kuro_catalogue.{actid} must be [region, ref_date, official_role]")
            region, when, role = values
            when = when.isoformat() if isinstance(when, datetime.date) else str(when or "")
            if when:
                try:
                    datetime.date.fromisoformat(when)
                except ValueError as exc:
                    raise ConfigError(f"{self.path}: kuro_catalogue.{actid}: date {when!r} is not ISO") from exc
            try:
                key = str(int(actid))
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{self.path}: kuro_catalogue key {actid!r} is not an activation number") from exc
            out[key] = {"region": str(region), "ref_date": when, "role": str(role or "").lower()}
        return out

    def _parse_rules(self, raw: Mapping) -> dict[str, tuple[str, list[Rule]]]:
        rules = {}
        for dataset, spec in raw.items():
            if dataset not in DATASETS:
                raise ConfigError(f"{self.path}: datasets.{dataset}: unknown dataset (known: {DATASETS})")
            spec = spec or {}
            default = spec.get("default")
            if default not in EXPOSURE:
                raise ConfigError(f"{self.path}: datasets.{dataset}.default {default!r} is not one of {EXPOSURE}")
            parsed = []
            for i, rule in enumerate(spec.get("rules") or []):
                when = rule.get("when") or {}
                if not when:
                    raise ConfigError(f"{self.path}: datasets.{dataset}.rules[{i}] has no conditions")
                if rule.get("exposure") not in EXPOSURE:
                    raise ConfigError(f"{self.path}: datasets.{dataset}.rules[{i}].exposure {rule.get('exposure')!r} "
                                      f"is not one of {EXPOSURE}")
                conditions = []
                for key, value in when.items():
                    if key in LIST_CONDITIONS:
                        values = value if isinstance(value, list) else [value]
                        conditions.append((key, tuple(str(v).strip().lower() for v in values)))
                    elif key in SET_CONDITIONS:
                        if value not in self._sets and value not in DYNAMIC_SETS:
                            raise ConfigError(f"{self.path}: datasets.{dataset}.rules[{i}]: unknown set {value!r}")
                        conditions.append((key, str(value)))
                    else:
                        raise ConfigError(f"{self.path}: datasets.{dataset}.rules[{i}]: unknown condition {key!r} "
                                          f"(known: {LIST_CONDITIONS + tuple(SET_CONDITIONS)})")
                parsed.append(Rule(tuple(conditions), rule["exposure"], f"{dataset}:{i}", str(rule.get("source", ""))))
            rules[dataset] = (default, parsed)
        return rules

    def _parse_links(self, raw: list) -> list[tuple[str, str]]:
        links = []
        for i, item in enumerate(raw):
            events = (item or {}).get("events") if isinstance(item, Mapping) else item
            if not isinstance(events, (list, tuple)) or len(events) != 2 or events[0] == events[1] \
                    or not all(":" in str(e) for e in events):
                raise ConfigError(f"{self.path}: links[{i}] must name two different event ids '<dataset>:<event>'")
            a, b = sorted(str(e).strip() for e in events)
            links.append((a, b))
        return sorted(set(links))

    def _cross_check(self) -> None:
        """The listed sets must agree with the Kuro catalogue and with each other (counts only in messages)."""
        sets = self._sets
        for name, values in sets.items():
            if name.endswith("_codes") or name.startswith("geoid_"):
                bad = [v for v in values if normalise_code(v) != v]
                if bad:
                    raise ConfigError(f"{self.path}: sets.{name}: {len(bad)} entries are not EMSR<n> codes")
        if not self._catalogue:
            return
        test = {a for a, info in self._catalogue.items() if info["role"] == "test"}
        expect = {
            "kuro_test_events": {f"kurosiwo:{a}" for a in test},
            "kuro_test_codes": {f"EMSR{a}" for a in test if int(a) < 1_000_000},
            "impactmesh_name_only_codes": {f"EMSR{a}" for a in test} | set(sets.get("geoid_reserved", ())),
            "impactmesh_identity_gated_codes": ({f"EMSR{a}" for a in self._catalogue}
                                                | set(sets.get("geoid_heldout_read", ()))
                                                | set(sets.get("geoid_reserved", ()))),
        }
        for name, wanted in expect.items():
            if name in sets and set(sets[name]) != wanted:
                raise ConfigError(f"{self.path}: sets.{name} ({len(sets[name])} entries) disagrees with the Kuro "
                                  f"catalogue and the GEOID sets ({len(wanted)} expected, "
                                  f"{len(set(sets[name]) ^ wanted)} differ)")
        overlap = set(sets.get("geoid_reserved", ())) & set(sets.get("geoid_heldout_read", ()))
        if overlap:
            raise ConfigError(f"{self.path}: {len(overlap)} code(s) are both reserved and read")
        if self._geoidx_test is not None:
            clash = self._geoidx_test & (set(sets.get("geoid_heldout_read", ())) | set(sets.get("geoid_main_dev", ())))
            if clash:
                raise ConfigError(f"the GEOID-X test part shares {len(clash)} code(s) with a read GEOID set")

    # ---------------------------------------------------------------- decisions
    def _members(self, name: str) -> frozenset:
        if name == "geoidx_test":
            if self._geoidx_test is None:
                raise ConfigError("a GEOID main-tree row needs the GEOID-X test part, which was not loaded "
                                  "(corpus.geoid_main is false or no local paths were given)")
            return self._geoidx_test
        return self._sets[name]

    def _check_known(self, code: str) -> None:
        """A GEOID-X part derived from a freeze decides only the activations that freeze holds (fail closed)."""
        if self._geoidx is not None and not self._geoidx.knows(code):
            raise ConfigError(f"a GEOID activation that {self._geoidx.source} {self._geoidx.origin} does not hold "
                              "reached the GEOID-X rule: whether it belongs to the sealed GEOID-X test part is unknown "
                              "(a freeze decides only its own activations); configure the split record "
                              "(paths.obsflood.geoidx_split) to decide it")

    def _holds(self, key: str, value, row: Mapping) -> bool:
        if key in LIST_CONDITIONS:
            return str(row.get(key, "") or "").strip().lower() in value
        column = SET_CONDITIONS[key]
        cell = str(row.get(column, "") or "").strip()
        if column == "emsr":
            cell = normalise_code(cell)
            if not cell:
                return False
        if value == "geoidx_test":
            self._check_known(cell)
        return cell in self._members(value)

    def decide(self, row: Mapping) -> tuple[str, str]:
        """(exposure, the deciding rule label or '<dataset>:default')."""
        dataset = str(row.get("dataset", ""))
        if dataset not in self._rules:
            raise ConfigError(f"{self.path}: no exposure rules for dataset {dataset!r}")
        default, rules = self._rules[dataset]
        for rule in rules:
            if all(self._holds(key, value, row) for key, value in rule.when):
                return rule.exposure, rule.label
        return default, f"{dataset}:default"

    def of(self, row: Mapping) -> str:
        return self.decide(row)[0]

    def needs_geoidx(self, row: Mapping) -> bool:
        """Whether deciding this row may consult the GEOID-X test part (a GEOID main-tree row)."""
        return str(row.get("dataset", "")) == "geoid" and not is_heldout_part(str(row.get("part", "")))

    @property
    def geoidx_loaded(self) -> bool:
        return self._geoidx_test is not None

    @property
    def geoidx(self) -> GeoidxTest | None:
        """The GEOID-X test part with its origin (None when given as bare codes or not loaded)."""
        return self._geoidx

    def geoidx_exposures(self) -> set[str]:
        """The exposure states assigned by rules that consult the GEOID-X test part."""
        return {rule.exposure for _, rules in self._rules.values() for rule in rules
                if ("emsr_in", "geoidx_test") in rule.when}

    @property
    def links(self) -> list[tuple[str, str]]:
        return list(self._links)

    @property
    def datasets(self) -> list[str]:
        return sorted(self._rules)

    def set_members(self, name: str) -> frozenset:
        """A named set of the record (never the GEOID-X test part)."""
        if name in DYNAMIC_SETS:
            raise KeyError(f"set {name!r} is not exposed")
        return self._sets.get(name, frozenset())

    @property
    def sealed_codes(self):
        """readers.base.SealedCodes for the readers (GEOID-X test part empty when not loaded). The name-only dates
        are the Kuro catalogue reference dates of the Kuro TEST codes."""
        kuro_codes = set(self._sets.get("kuro_test_codes", ()))
        dates = {code: self.catalogue_date(code) for code in sorted(kuro_codes) if self.catalogue_date(code)}
        return make_sealed_codes(kuro_test_split="test", kuro_test_codes=kuro_codes,
                                 impactmesh_name_only=set(self._sets.get("impactmesh_name_only_codes", ())),
                                 geoid_reserved=set(self._sets.get("geoid_reserved", ())),
                                 geoid_main_test=set(self._geoidx_test or ()), name_only_dates=dates)

    def name_only(self, dataset: str, emsr: str) -> bool:
        """True for ImpactMesh tiles whose metadata comes from the patch name only (no tar member is opened)."""
        return dataset == "impactmesh" and normalise_code(emsr) in self._sets.get("impactmesh_name_only_codes", ())

    def catalogue_date(self, key: str) -> str:
        """The Kuro Siwo catalogue reference date of 'EMSR<actid>', 'kurosiwo:<actid>' or '<actid>' ('' if none)."""
        text = str(key or "").strip()
        if text.startswith("kurosiwo:"):
            text = text.split(":", 1)[1]
        code = normalise_code(text)
        actid = code[4:] if code else text
        return self._catalogue.get(actid.lstrip("0") or actid, {}).get("ref_date", "")

    def summary(self) -> dict:
        """Counts only (safe to log)."""
        return {"datasets": len(self._rules), "rules": sum(len(r) for _, r in self._rules.values()),
                "sets": {k: len(v) for k, v in sorted(self._sets.items())}, "links": len(self._links),
                "geoidx_test": len(self._geoidx_test) if self._geoidx_test is not None else "not loaded",
                **({"geoidx_from": f"{self._geoidx.source} {self._geoidx.origin}"} if self._geoidx else {}),
                "sha256": self.sha256[:12]}

    def __repr__(self) -> str:
        return f"ExposureRules({self.path}, {self.summary()})"


def load_rules(cfg: Mapping, local: LocalPaths | None, *, geoid_main: bool | None = None,
               path: str | Path | None = None) -> ExposureRules:
    """The study's exposure rules (corpus.exposure); GEOID main tree per corpus.geoid_main unless given (its GEOID-X
    test part from geoidx_test: the configured split record, else the freeze in use)."""
    if geoid_main is None:
        geoid_main = bool(get(cfg, "corpus.geoid_main", True))
    return ExposureRules.load(path or get(cfg, "corpus.exposure", DEFAULT_PATH), local, geoid_main=geoid_main,
                              cfg=cfg)
