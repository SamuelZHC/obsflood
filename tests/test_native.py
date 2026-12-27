"""Native libraries: the environment's C++ runtime is preloaded when it is the newer one, a library that cannot load
stops a command instead of being recorded once per unit, and repeated console lines are counted, not repeated."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

import corpus_fakes as fakes
from obsflood import native
from obsflood.corpus import ingest as ingest_mod
from obsflood.corpus.ingest import run_ingest
from obsflood.inputs.batch import FetchGroup, Outcome, run_groups
from obsflood.native import EnvironmentFailure

CXX = ("ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version `CXXABI_1.3.15' not found (required by "
       "/env/lib/python3.11/site-packages/pyproj/../../../libproj.so.25)")


def _runtime(path: Path, glibcxx: int, cxxabi: int) -> Path:
    body = b"\x00".join([b"GLIBCXX_3.4", *(f"GLIBCXX_3.4.{i}".encode() for i in range(1, glibcxx + 1)),
                         b"CXXABI_1.3", *(f"CXXABI_1.3.{i}".encode() for i in range(1, cxxabi + 1)),
                         b"GLIBCXX_DEBUG_MESSAGE_LENGTH"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF" + body)
    return path


def _preload(monkeypatch, tmp_path, *, env=(33, 16), system=(30, 13), loaded=None):
    calls = []
    env_path = _runtime(tmp_path / "env" / "lib" / native.RUNTIME, *env) if env else None
    sys_path = _runtime(tmp_path / "sys" / native.RUNTIME, *system) if system else None
    monkeypatch.setattr(native, "environment_runtime", lambda: env_path)
    monkeypatch.setattr(native, "system_runtime", lambda: sys_path)
    monkeypatch.setattr(native, "loaded_runtime", lambda: loaded)
    monkeypatch.setattr(native.ctypes, "CDLL", lambda path, mode=0: calls.append((path, mode)))
    monkeypatch.setattr(native.sys, "platform", "linux")
    monkeypatch.delenv("OBSFLOOD_PRELOAD_CXX", raising=False)
    return native._preload(), calls, env_path


def test_runtime_level_reads_the_highest_versions(tmp_path):
    path = _runtime(tmp_path / native.RUNTIME, 30, 13)
    assert native.runtime_level(path) == ((3, 4, 30), (1, 3, 13))


def test_the_environment_runtime_is_preloaded_when_it_is_newer(tmp_path, monkeypatch):
    """Regression: a pip wheel (pyarrow through tacoreader) loaded the system libstdc++ first and every Kuro Siwo row
    then failed in pyproj with "version `CXXABI_1.3.15' not found"; the environment's runtime now loads first."""
    state, calls, env_path = _preload(monkeypatch, tmp_path)
    assert state["status"] == "preloaded from the environment" and calls == [(str(env_path), native.ctypes.RTLD_GLOBAL)]


def test_no_preload_when_the_system_is_newer_already_loaded_or_disabled(tmp_path, monkeypatch):
    state, calls, _ = _preload(monkeypatch, tmp_path / "a", env=(28, 12), system=(30, 13))
    assert state["status"].startswith("system runtime is newer") and calls == []
    state, calls, _ = _preload(monkeypatch, tmp_path / "b", loaded="/lib/x86_64-linux-gnu/libstdc++.so.6")
    assert "loaded before obsflood" in state["status"] and calls == []      # never a second runtime in a process
    state, calls, _ = _preload(monkeypatch, tmp_path / "c", env=None)
    assert state["status"].startswith("no environment runtime") and calls == []
    monkeypatch.setenv("OBSFLOOD_PRELOAD_CXX", "0")
    assert native._preload()["status"].startswith("disabled")


def test_environment_errors_are_told_from_unit_errors():
    assert native.is_environment_error(ImportError("no module named zarr"))
    assert native.is_environment_error(OSError("libgdal.so.35: cannot open shared object file: No such file"))
    wrapped = ValueError("CRS")
    wrapped.__cause__ = ImportError("libproj")
    assert native.is_environment_error(wrapped)
    assert not native.is_environment_error(OSError("synthetic read failure"))
    assert not native.is_environment_error(ValueError("bad tile"))
    assert native.is_environment_text(CXX) and native.is_environment_text("ModuleNotFoundError: No module named 'x'")
    assert native.is_environment_text("OSError: libx.so: undefined symbol: foo")
    assert not native.is_environment_text("OSError: HTTP 503") and not native.is_environment_text("RuntimeError: x")


def test_raise_if_environment_names_the_cause_and_the_remedy():
    with pytest.raises(EnvironmentFailure, match="LD_PRELOAD") as caught:
        try:
            raise ImportError(CXX.split(": ", 1)[1])
        except ImportError as error:
            native.raise_if_environment(error, "kurosiwo row 3")
    assert isinstance(caught.value.__cause__, ImportError) and "kurosiwo row 3" in str(caught.value)
    native.raise_if_environment(ValueError("one bad unit"), "x")              # an ordinary failure passes
    failure = EnvironmentFailure("already")
    with pytest.raises(EnvironmentFailure) as again:
        native.raise_if_environment(failure)
    assert again.value is failure and again.value.__cause__ is None


def test_ingest_stops_when_a_library_cannot_load(tmp_path, monkeypatch):
    """Regression: the Kuro Siwo reader recorded the same ImportError for each of its rows ('skipped row 3033: ...')
    and went on; the reader now raises, ingest stops and no manifest is merged."""
    from obsflood.corpus.readers.base import Reader
    ctx = fakes.make_world(tmp_path, monkeypatch)
    classes = ingest_mod.reader_classes()

    class Broken(classes["kurosiwo"]):
        log = logging.getLogger("obsflood.test.broken")

        def discover(self):
            for i, row in enumerate(self.rows):
                try:
                    raise ImportError(CXX.split(": ", 1)[1])
                except Exception as error:  # noqa: BLE001 - the readers' per-unit handler
                    Reader.record_error(self, f"row {i}", error)
                    continue
                yield dict(row)

    classes["kurosiwo"] = Broken
    monkeypatch.setattr(ingest_mod, "reader_classes", lambda: dict(classes))
    with pytest.raises(EnvironmentFailure, match="CXXABI_1.3.15"):
        run_ingest(ctx)
    assert not (tmp_path / "corpus" / "manifest" / "manifest.csv").exists()


def test_the_fetch_runner_stops_on_a_library_that_cannot_load(tmp_path):
    seen = []

    def process(group, emit, stop):
        if group is not groups[0] and stop.wait(5.0):     # a real fetch takes seconds per tile
            return
        for tile in group.tiles:
            if stop.is_set():
                return
            seen.append(tile)
            emit(Outcome(tile, group.group_id, "error", "read", f"{CXX} reading {tile}"))

    groups = [FetchGroup(f"kurosiwo_{i}__b0_0__x", f"kurosiwo:{i}", (0, 0), [f"kurosiwo/k{i}{j}" for j in range(3)])
              for i in range(8)]
    roles = {t: "T1" for g in groups for t in g.tiles}
    with pytest.raises(EnvironmentFailure) as caught:
        run_groups("inputs_test", "test", groups, process, workers=1, cache_root=tmp_path / "cache",
                   corpus_root=tmp_path / "corpus", roles=roles)
    assert len(seen) == 3                                                    # the first group only
    assert "kurosiwo/k" not in str(caught.value) and "ImportError" in str(caught.value)   # sealed: type only


def test_repeated_console_lines_are_counted(tmp_path, monkeypatch, capsys):
    from obsflood import console
    logger = logging.getLogger("obsflood")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setitem(console._CONFIGURED, "done", False)
    monkeypatch.setitem(console._CONFIGURED, "file", None)
    monkeypatch.setitem(console._CONFIGURED, "console", None)
    console.setup(tmp_path / "main.log")
    log = console.get_logger("corpus.readers.kurosiwo")
    try:
        with console.stage("ingest kurosiwo", log):
            for i in range(12):
                log.warning(f"kurosiwo: skipped row {3030 + i}: OSError: synthetic")
            log.info("rows 1 and 2 of a table")
            log.info("rows 3 and 4 of a table")                               # INFO lines are never collapsed
    finally:
        console.remove_log_file(console._CONFIGURED["file"])
    out = capsys.readouterr().out
    assert out.count("skipped row") == 5 + 1                                  # five shown + the summary example
    assert "more lines like the one above follow" in out
    assert "7 more WARNING line(s) like: kurosiwo: skipped row 3030" in out
    assert "rows 3 and 4" in out
    assert (tmp_path / "main.log").read_text(encoding="utf-8").count("skipped row") == 12   # files keep every line


def test_the_cli_exits_with_code_3_on_an_environment_failure(monkeypatch):
    from obsflood import cli, runtime

    def broken(args):
        raise native.environment_failure(ImportError("libgdal.so.35: cannot open shared object file"), "paths")

    monkeypatch.setattr(runtime, "run_paths", broken)
    assert cli.main(["prepare", "paths"]) == 3


def test_check_imports_runs_in_a_fresh_interpreter():
    pytest.importorskip("pyproj")
    result = native.check_imports(("json",))
    assert result["ok"], result
    assert native.check_imports(("json", "obsflood_no_such_module_x"))["ok"]       # a missing module is skipped


def test_quiet_workers_show_warnings_only(monkeypatch):
    from obsflood import console
    logger = logging.getLogger("obsflood")
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setenv("OBSFLOOD_PROGRESS", "auto")
    console.quiet_worker()
    import os
    assert logger.getEffectiveLevel() == logging.WARNING and os.environ["OBSFLOOD_PROGRESS"] == "off"


def test_workers_do_not_repeat_what_the_main_process_printed(tmp_path, monkeypatch, capsys):
    """Regression: with 8 build workers every reader setup line ('split record verified', 'indexing DEM.tar',
    'loading the tortilla table') appeared 8 times; workers now show WARNING and above only, minus the warnings the
    main process printed while preparing them."""
    from obsflood import console
    logger = logging.getLogger("obsflood")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setitem(console._CONFIGURED, "done", False)
    monkeypatch.setitem(console._CONFIGURED, "file", None)
    monkeypatch.setitem(console._CONFIGURED, "console", None)
    console.setup()
    log = console.get_logger("corpus.readers.impactmesh")
    with console.collect_warnings() as said:
        log.warning("impactmesh split lists differ from the reference copies")
        log.info("impactmesh: indexing DEM.tar")
    assert said == ["impactmesh split lists differ from the reference copies"]
    capsys.readouterr()
    console.quiet_worker(said)                                    # what a worker process does first
    log.info("kurosiwo: loading the tortilla table")
    log.warning("impactmesh split lists differ from the reference copies")
    log.warning("impactmesh/x: an unreadable member")
    out = capsys.readouterr().out
    assert "tortilla" not in out and "split lists differ" not in out and "an unreadable member" in out
