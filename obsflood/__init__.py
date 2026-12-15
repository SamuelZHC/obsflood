"""ObsFlood: area intervals for Sentinel-1 flood and burned-area reference maps.

The public command is ``obsflood paper``; ``obsflood prepare`` handles data
preparation. Statistical stages remain in ``r12`` to preserve recorded artifact
identities. Shared chip building, training and scoring live in ``chips``,
``learn`` and ``core``; ``measure`` retains confirmation access protection.
See docs/METHODS.md for the target, estimator definitions and module map.
"""
from .native import preload_cxx_runtime as _preload_cxx_runtime

_preload_cxx_runtime()           # before any extension module loads a C++ runtime (obsflood/native.py)

__version__ = "0.1.0"
