"""Native libraries: the C++ runtime is loaded from the environment first, and a library that cannot load stops a
command instead of being recorded once per unit.

Why the preload: conda packages such as PROJ (pyproj, and through it the CRS checks of every reader) are built
against the environment's libstdc++, which can be newer than the system's. pip wheels (pyarrow, which tacoreader
imports; opencv; ...) do not look in the environment and pull in the system libstdc++.so.6. The dynamic loader keeps
the first libstdc++.so.6 a process loads, so after such a wheel the conda library fails with "version `CXXABI_1.3.15'
not found", depending only on which import came first. Loading the environment's runtime before anything else (when
it is at least as new as the system's) makes every later library use it; a newer libstdc++ serves libraries built
against an older one. The package does this on import (obsflood/__init__.py), so the CLI, its worker processes and
the tests all get it; OBSFLOOD_PRELOAD_CXX=0 turns it off.

Why the fail-fast: a per-unit handler that records an ImportError (or an OSError of the dynamic loader) and moves
on would record the same failure for every unit of a stage and leave a manifest or a layer set silently incomplete.
raise_if_environment() turns such an error into EnvironmentFailure, which the per-unit handlers let through.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path
from typing import Any

RUNTIME = "libstdc++.so.6"
SYSTEM_DIRS = ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64",
               "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib", "/lib")
_SYMBOL = re.compile(rb"(GLIBCXX|CXXABI)_(\d+)\.(\d+)(?:\.(\d+))?")
_OFF = {"0", "off", "false", "no"}
LOADER_FAILURES = ("cannot open shared object file", "undefined symbol", "version `", "wrong ELF class",
                   "DLL load failed", "image not found")
STATE: dict[str, Any] = {"status": "not attempted", "path": None}


class EnvironmentFailure(RuntimeError):
    """A library of the Python environment cannot be loaded: every unit would fail the same way."""


# ------------------------------------------------------------------ the C++ runtime
def runtime_level(path: str | Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(highest GLIBCXX version, highest CXXABI version) a libstdc++ file defines, e.g. ((3, 4, 32), (1, 3, 15))."""
    best: dict[bytes, tuple[int, ...]] = {b"GLIBCXX": (), b"CXXABI": ()}
    for match in _SYMBOL.finditer(Path(path).read_bytes()):
        version = tuple(int(g) for g in match.groups()[1:] if g is not None)
        if version > best[match.group(1)]:
            best[match.group(1)] = version
    return best[b"GLIBCXX"], best[b"CXXABI"]


def environment_runtime() -> Path | None:
    """The libstdc++ of the running Python's environment (conda: <prefix>/lib), None without one."""
    for prefix in dict.fromkeys((sys.prefix, sys.base_prefix)):
        path = Path(prefix) / "lib" / RUNTIME
        if path.is_file():
            return path
    return None


def system_runtime() -> Path | None:
    """The libstdc++ the dynamic loader would find in the system directories."""
    for folder in SYSTEM_DIRS:
        path = Path(folder) / RUNTIME
        if path.is_file():
            return path
    return None


def loaded_runtime() -> str | None:
    """Path of the libstdc++ already mapped into this process (None: not loaded yet, or not Linux)."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            for line in maps:
                if "libstdc++.so" in line:
                    return line.split(None, 5)[-1].strip()
    except OSError:
        return None
    return None


def _preload() -> dict[str, Any]:
    if not sys.platform.startswith("linux"):
        return {"status": "not needed (not Linux)", "path": None}
    if os.environ.get("OBSFLOOD_PRELOAD_CXX", "1").strip().lower() in _OFF:
        return {"status": "disabled (OBSFLOOD_PRELOAD_CXX=0)", "path": None}
    env = environment_runtime()
    if env is None:
        return {"status": "no environment runtime (system libstdc++ in use)", "path": None}
    loaded = loaded_runtime()
    if loaded:
        same = os.path.realpath(loaded) == os.path.realpath(env)
        # loading a second libstdc++ file next to the first would put two runtimes in one process: never
        return {"status": "environment runtime already loaded" if same else
                "another runtime was loaded before obsflood (import obsflood first)", "path": loaded}
    try:
        system = system_runtime()
        if system is not None and os.path.realpath(system) != os.path.realpath(env):
            if runtime_level(system) > runtime_level(env):
                return {"status": "system runtime is newer; not preloaded", "path": str(system)}
        ctypes.CDLL(str(env), mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        return {"status": f"preload failed ({exc})", "path": str(env)}
    return {"status": "preloaded from the environment", "path": str(env)}


def preload_cxx_runtime() -> dict[str, Any]:
    """Load the environment's libstdc++ before any extension module does (once per process; never raises)."""
    if STATE["status"] == "not attempted":
        try:
            STATE.update(_preload())
        except Exception as exc:  # noqa: BLE001 - importing obsflood must never fail here
            STATE.update(status=f"preload skipped ({type(exc).__name__}: {exc})", path=None)
    return dict(STATE)


# ------------------------------------------------------------------ environment failures
def is_environment_error(error: BaseException | None) -> bool:
    """An ImportError, or an OSError of the dynamic loader, in the error or its explicit causes."""
    depth = 0
    while error is not None and depth < 6:
        if isinstance(error, EnvironmentFailure):
            return True
        if isinstance(error, ImportError):
            return True
        if isinstance(error, OSError) and any(text in str(error) for text in LOADER_FAILURES):
            return True
        error, depth = error.__cause__, depth + 1
    return False


def is_environment_text(text: str) -> bool:
    """is_environment_error() of an error recorded as '<Type>: message' (worker outcomes, error files)."""
    text = str(text or "")
    head = text.split(":", 1)[0].strip().rsplit(".", 1)[-1]
    if head in ("ImportError", "ModuleNotFoundError", "EnvironmentFailure"):
        return True
    return head == "OSError" and any(part in text for part in LOADER_FAILURES)


def environment_failure(error: BaseException, where: str = "") -> EnvironmentFailure:
    """EnvironmentFailure naming what failed, why the command stops and how to check the environment."""
    if isinstance(error, EnvironmentFailure):
        return error
    return failure_from_text(f"{type(error).__name__}: {error}", where)


def failure_from_text(text: str, where: str = "") -> EnvironmentFailure:
    """environment_failure() of an error recorded as text (e.g. by a worker process)."""
    hint = "check the environment with 'python -m obsflood prepare paths' (native library check)"
    if "CXXABI" in text or "GLIBCXX" in text:
        hint = ("a C++ runtime mismatch: the environment's libstdc++ must be loaded first. obsflood preloads it on "
                f"import (status: {STATE['status']}); if this persists, run with "
                "LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6 and " + hint)
    place = f"{where}: " if where else ""
    return EnvironmentFailure(f"{place}{text[:600]} -- a library of the Python environment cannot be loaded, so every "
                              f"unit would fail the same way; the command stops instead of skipping them. {hint}")


def raise_if_environment(error: BaseException, where: str = "") -> None:
    """Raise EnvironmentFailure (from `error`) when `error` is an environment failure; otherwise return."""
    if isinstance(error, EnvironmentFailure):
        raise error
    if is_environment_error(error):
        raise environment_failure(error, where) from error


def check_imports(modules: tuple[str, ...] = ("pyarrow", "tacoreader", "cv2", "torch", "rasterio", "pyproj"),
                  timeout: float = 120.0) -> dict[str, Any]:
    """Import `modules` in this order in a fresh interpreter after obsflood (wheels first, conda libraries last: the
    order that fails when the C++ runtime is not preloaded) and parse one CRS. {'ok', 'detail'}."""
    import subprocess
    code = ("import importlib, obsflood\n"
            f"for name in {list(modules)!r}:\n"
            "    try:\n        importlib.import_module(name)\n"
            "    except ModuleNotFoundError:\n        pass\n"
            "from pyproj import CRS\nCRS.from_epsg(32633)\nprint('ok')\n")
    root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH", "")) if p))
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout,
                              env=env, cwd=root)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    if done.returncode == 0 and done.stdout.strip().endswith("ok"):
        return {"ok": True, "detail": "pyarrow, tacoreader, cv2, torch, then rasterio and pyproj import together"}
    lines = [line for line in (done.stderr or done.stdout).strip().splitlines() if line.strip()]
    return {"ok": False, "detail": lines[-1][:600] if lines else f"exit code {done.returncode}"}
