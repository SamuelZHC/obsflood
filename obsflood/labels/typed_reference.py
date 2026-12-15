"""Conservative typed CEMS hydrography semantics, separate from native targets.

A geographic Island polygon is not a reference-water claim. Only explicit,
qualified structured feature types may supply one; place names never do. An
unknown type removes neither a protected guard nor uncertainty about water.
This module performs no IO on dataset labels and never rebuilds store layers.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Mapping

POLICY_METADATA = {'schema': 'obsflood.cems_hydro_types.v1'}
RASTER_METADATA = {'schema': 'obsflood.cems_typed_raster.v1'}
TYPE_FIELDS = ('obj_type', 'obj_typ', 'subtype')
PLACEHOLDERS = frozenset(('', 'none', 'null', 'nan', 'nat', 'n/a', 'unknown',
                          'not applicable', 'not_applicable', 'n.a.', 'na', '-'))
# Explicit types reproduced from guarded official CEMS geometry. This is a
# deliberately finite policy, never a guess that every hydrography feature is water.
TYPE_RULES = {
    'BA030': {'label': 'Island', 'decision': 'deny', 'aliases': ['island']},
    'BA040': {'label': 'Open Water', 'decision': 'allow', 'aliases': ['open water', 'openwater']},
    'BH080': {'label': 'Lake', 'decision': 'allow', 'aliases': ['lake']},
    'BH090': {'label': 'Land Subject to Inundation', 'decision': 'deny', 'aliases': ['land subject to inundation']},
    'BH130': {'label': 'Reservoir', 'decision': 'allow', 'aliases': ['reservoir']},
    'BH140': {'label': 'River', 'decision': 'allow', 'aliases': ['river']},
}


def _text(value) -> str:
    return unicodedata.normalize('NFKC', str(value)).strip() if value is not None else ''


def _name(value: str) -> str:
    # Formatting normalization, not substring/similarity matching.
    return re.sub(r'[\s_-]+', ' ', _text(value).casefold()).strip()


def _one(value) -> dict:
    raw = _text(value)
    if raw.casefold() in PLACEHOLDERS:
        return {'raw': raw, 'status': 'missing', 'type_code': None, 'reason': 'placeholder'}
    match = re.fullmatch(r'([A-Za-z]{2}\d{3})(?:\s*[-:_]\s*|\s+)?(.*)', raw)
    if match:
        code, label = match.group(1).upper(), match.group(2).strip()
        if code not in TYPE_RULES:
            return {'raw': raw, 'status': 'unknown', 'type_code': code, 'reason': 'unqualified_code'}
        rule = TYPE_RULES[code]
        if label and _name(label) not in {_name(a) for a in rule['aliases']}:
            return {'raw': raw, 'status': 'unknown', 'type_code': code, 'reason': 'code_label_conflict_or_unknown_alias'}
        return {'raw': raw, 'status': 'recognized', 'type_code': code, 'reason': 'qualified_structured_code'}
    matches = [code for code, rule in TYPE_RULES.items() if _name(raw) in {_name(a) for a in rule['aliases']}]
    if len(matches) == 1:
        return {'raw': raw, 'status': 'recognized', 'type_code': matches[0], 'reason': 'qualified_exact_type_alias'}
    return {'raw': raw, 'status': 'unknown', 'type_code': None, 'reason': 'unqualified_type_value'}


def hydro_decision(fields: Mapping | None) -> dict:
    """Return allow/deny/unknown from structured fields, preserving all evidence.

    Every non-placeholder structured field must identify the same qualified type.
    Conflicts or unknown additional values fail closed. In particular, `name`,
    `notation`, and observed-event subtype text never rescue a missing hydro type.
    """
    evidence = []
    for key, value in (fields or {}).items():
        if str(key).strip().casefold() in TYPE_FIELDS:
            evidence.append({'field': str(key), **_one(value)})
    evidence.sort(key=lambda r: (r['field'].casefold(), r['field'], r['raw']))
    active = [r for r in evidence if r['status'] != 'missing']
    codes = {r['type_code'] for r in active if r['status'] == 'recognized'}
    if not active:
        decision, reason, code = 'unknown', 'missing_structured_hydro_type', None
    elif any(r['status'] != 'recognized' for r in active):
        decision, reason, code = 'unknown', 'unqualified_or_conflicting_structured_type', None
    elif len(codes) != 1:
        decision, reason, code = 'unknown', 'conflicting_structured_type_fields', None
    else:
        code = next(iter(codes)); decision = TYPE_RULES[code]['decision']
        reason = 'qualified_reference_water_type' if decision == 'allow' else 'qualified_nonwater_geographic_type'
    return {'decision': decision, 'reason': reason, 'type_code': code,
            'type_label': TYPE_RULES[code]['label'] if code else None, 'evidence': evidence}


def policy_contract() -> dict:
    """Full content-addressed semantic rules, including explicit uncertainty."""
    value = {'schema': POLICY_METADATA['schema'], 'structured_fields': list(TYPE_FIELDS),
             'rules': {code: {**rule, 'aliases': list(rule['aliases'])} for code, rule in TYPE_RULES.items()},
             'normalization': 'NFKC/case/whitespace/hyphen formatting only; exact aliases, no place names/substrings',
             'conflicts': 'all non-placeholder structured values must agree on the same qualified type',
             'deny': 'withdraw reference-water claim; do not create dry labels or AOI support',
             'unknown': 'outside/unknown unless another allowed reference-water geometry or retained event geometry covers it',
             'native_labels': 'unchanged; reference hydrography is not verified instantaneous water'}
    content = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    return {**value, 'policy_sha256': hashlib.sha256(content).hexdigest()}


def reference_identity() -> dict:
    """Semantics and implementation identity required in each derived cache."""
    return {'raster_schema': RASTER_METADATA['schema'], 'hydro_policy': policy_contract(),
            'classifier_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'rasterizer_source_sha256': hashlib.sha256(Path(__file__).with_name('cems.py').read_bytes()).hexdigest()}


def identity_matches(meta: Mapping | None) -> bool:
    return isinstance(meta, Mapping) and meta.get('reference_identity') == reference_identity()


class ReferenceVersionError(ValueError):
    """A stored reference cannot be used under the current typed protocol."""


def require_reference_identity(meta: Mapping | None, *, layer: str = "reference") -> None:
    if not identity_matches(meta):
        raise ReferenceVersionError(
            f"{layer}: missing or incompatible typed-reference identity. Preserve this artifact; "
            "reproduce legacy references with their archived source, or independently build typed references "
            "in a new run/cache namespace. Do not update old hashes or rebuild sealed references automatically.")


def read_reference(store, tile: str, layer: str, keys=None, *, purpose=None):
    """Guarded metadata first; incompatible arrays are never consumed as typed."""
    if layer not in ("cems", "cems_eo", "cemsref"):
        raise ValueError("typed reference reader only supports CEMS reference layers")
    kwargs = {"purpose": purpose} if purpose is not None else {}
    metadata = store.read(tile, layer, keys=[], **kwargs)
    require_reference_identity(metadata.get("meta"), layer=layer)
    if keys == []:
        return metadata
    payload = store.read(tile, layer, keys, **kwargs)
    # Recheck the array-bearing payload: a replacement between reads must not
    # smuggle an incompatible cache past the metadata-only admission check.
    require_reference_identity(payload.get("meta"), layer=layer)
    return payload
