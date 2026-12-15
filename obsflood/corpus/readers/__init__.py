"""Dataset readers: one class per raw archive (discover metadata rows, load native inputs, decode labels behind the
label guard), registered in READERS."""
from __future__ import annotations

from typing import Mapping

from .base import NativeInputs, NativeLabels, Reader, SealedCodes, parse_note, row_grid
from .c2sms import C2SMSReader
from .geoid import GeoidReader
from .gf_floodnet import GFFloodNetReader
from .impactmesh import ImpactMeshReader
from .kurosiwo import KuroSiwoReader
from .sen1floods11 import Sen1Floods11Reader

READERS: dict[str, type[Reader]] = {
    "kurosiwo": KuroSiwoReader,
    "impactmesh": ImpactMeshReader,
    "geoid": GeoidReader,
    "c2sms": C2SMSReader,
    "sen1floods11": Sen1Floods11Reader,
    "gf_floodnet": GFFloodNetReader,
}


def make_reader(dataset: str, local, cfg: Mapping | None = None, sealed: SealedCodes | None = None) -> Reader:
    """The reader of one dataset (schema.DATASETS names)."""
    if dataset not in READERS:
        raise ValueError(f"no reader for dataset {dataset!r} (known: {sorted(READERS)})")
    return READERS[dataset](local, cfg, sealed)


__all__ = ["READERS", "make_reader", "Reader", "SealedCodes", "NativeInputs", "NativeLabels", "parse_note",
           "row_grid", "KuroSiwoReader", "ImpactMeshReader", "GeoidReader", "C2SMSReader", "Sen1Floods11Reader",
           "GFFloodNetReader"]
