"""The stage engine of a pilot round: a registry of stages, their identity, reuse, skip and error handling, and the
runner (stages in dependency order, resume, time budget, --only).

A round declares its stages once and calls the engine with its run context (core.run.Run):

    ENGINE = Engine(round=9, order=("env", "d1", "q1", "report"), stages={"env": stage_env, "d1": prepare, "q1": q1},
                    needs={"q1": ("d1",), "d1": ("env",)}, soft={}, volatile=("env", "d1"), revision={"q1": 2},
                    sections={"env": ("learn",), "q1": ("r9.q1", "evidence")}, checks={"q1": "Q1"},
                    sets=("q1",), bring={"q1": ("d1",)})
    result = ENGINE.run_stage(r, "q1")                      # one stage, its dependencies first
    results = ENGINE.run(r, only=None, force=(), budget_hours=0.0, report=write_report)

Every stage is a function (run, out_dir) -> dict with a `verdict` (or `status`) and a `why`; the engine writes it to
<run>/pilot/<stage>/result.json and marks the folder DONE when the stage finished (neither skipped nor an error).

    needs     stages that must have finished: an unfinished one is run first; when it does not finish, the stage is
              skipped with the reason
    soft      stages run first and part of the identity, but not required
    volatile  stages run on every invocation (idempotent data preparation); their `stamp` (a digest of what they
              found) is part of the identity of the stages that read them
    revision  bumped when a stage's computation changes: its finished results (and those after it) are redone
    sections  the configuration a stage reads: only these dotted keys enter its identity, so changing one check's
              settings reruns that check (and what depends on it), not the others
    checks    stage -> the name of its check in the report
    sets      stages whose identity includes the complete chip sets (a rebuilt or new set reruns them)
    before    stage -> a function (run) called before the identity is taken (e.g. build the synthetic world)
    identity  a function (run, stage) -> JSON-able dict added to the identity (files outside the run, the day, ...)
    bring     stage -> stages that run with it when --only names it (a check brings its data stage)

A finished stage is reused while its identity (the sections, profile and mode, the fingerprints and stamps of the
stages it depends on, the chip sets, its revision, the round's own additions) is unchanged. A stage that raises
MissingInput is reported as skipped with what to do; DataProblem and any other exception become an error (the
traceback goes to the log) and never stop the round. Within one invocation every stage runs at most once (the
results are kept in run.extra[memo]).
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..config import get
from ..console import get_logger
from ..io import is_done, read_json, touch_done, write_json
from .run import DataProblem, MissingInput, Run

Stage = Callable[[Any, Path], dict]


def ok_result(res: Mapping | None) -> bool:
    """True for the result of a stage that finished (any verdict or status but skipped, error, not_run)."""
    if not res:
        return False
    state = str(res.get("verdict") or res.get("status") or "")
    return state not in ("skipped", "error", "not_run", "")


def stage_state(r: Run, name: str) -> dict | None:
    """The stored result of a finished stage, or None."""
    d = r.stage_dir(name)
    return read_json(d / "result.json") if is_done(d) and (d / "result.json").is_file() else None


@dataclass
class Engine:
    round: int | str
    order: Sequence[str]
    stages: Mapping[str, Stage]
    needs: Mapping[str, Sequence[str]] = field(default_factory=dict)
    soft: Mapping[str, Sequence[str]] = field(default_factory=dict)
    volatile: Sequence[str] = ()
    revision: Mapping[str, int] = field(default_factory=dict)
    sections: Mapping[str, Sequence[str]] = field(default_factory=dict)
    checks: Mapping[str, str] = field(default_factory=dict)
    sets: Sequence[str] = ()
    before: Mapping[str, Callable[[Any], None]] = field(default_factory=dict)
    identity: Callable[[Any, str], Mapping] | None = None
    bring: Mapping[str, Sequence[str]] = field(default_factory=dict)
    memo: str = ""
    log_name: str = ""

    def __post_init__(self) -> None:
        self.memo = self.memo or f"r{self.round}_ran"
        self.log_name = self.log_name or f"r{self.round}"
        names = set(self.stages)
        unknown = sorted(names - set(self.order))
        if unknown:
            raise ValueError(f"round {self.round}: stages {unknown} are missing from the order {list(self.order)}")
        for table, what in ((self.needs, "needs"), (self.soft, "soft")):
            for stage, deps in table.items():
                bad = sorted(set(deps) - names)
                if stage in names and bad:
                    raise ValueError(f"round {self.round}: {what} of {stage} names unknown stages {bad}")

    @property
    def log(self):
        return get_logger(self.log_name)

    def _deps(self, name: str) -> tuple[str, ...]:
        return tuple(self.needs.get(name, ())) + tuple(self.soft.get(name, ()))

    # -------------------------------------------------------------- one stage
    def stage_state(self, r: Run, name: str) -> dict | None:
        return stage_state(r, name)

    ok_result = staticmethod(ok_result)

    def stage_fingerprint(self, r: Run, name: str) -> str:
        from ..learn.train import fingerprint
        deps = {}
        for d in self._deps(name):
            st = stage_state(r, d) or {}
            deps[d] = [st.get("fingerprint", ""), st.get("stamp", "")]
        sets: Mapping = {}
        if name in self.sets:
            from ..chips.build import chip_set_states
            sets = chip_set_states(r)
        identity = {"round": self.round, "stage": name, "cfg": {k: get(r.cfg, k) for k in self.sections.get(name, ())},
                    "profile": r.profile, "synthetic": r.synthetic, "deps": deps, "sets": sets,
                    "revision": self.revision.get(name, 1),
                    "extra": dict(self.identity(r, name) or {}) if self.identity else {}}
        return fingerprint(identity)

    def run_stage(self, r: Run, name: str, *, force: bool = False) -> dict:
        """Run one stage (or return its finished result when nothing it depends on changed). Errors become
        {'status': 'error'} and never stop the round; missing inputs become {'status': 'skipped'} with what to do."""
        if name not in self.stages:
            raise ValueError(f"unknown stage {name!r} (known {list(self.stages)})")
        ran: dict = r.extra.setdefault(self.memo, {})
        if name in ran and not force:
            return ran[name]
        out = r.stage_dir(name)
        for need in self.needs.get(name, ()):
            if not ok_result(ran.get(need) or self.run_stage(r, need)):
                why = (ran.get(need) or {}).get("why", "")
                res = {"status": "skipped", "why": f"needs stage {need}, which did not finish: {why}"[:900]}
                ran[name] = res
                return res
        for soft in self.soft.get(name, ()):
            if soft not in ran:
                self.run_stage(r, soft)
        if name in self.before:
            self.before[name](r)                      # before the identity: it may include what this builds
        fp = self.stage_fingerprint(r, name)
        if not force and name not in self.volatile:
            done = stage_state(r, name)
            if done is not None and done.get("fingerprint") == fp:
                ran[name] = done
                return done
            if done is not None:
                self.log.info(f"{name}: configuration, data or an upstream result changed; running it again")
        out.mkdir(parents=True, exist_ok=True)
        (out / "DONE").unlink(missing_ok=True)        # an interrupted rerun must not leave the old result marked done
        start = time.time()
        try:
            res = self.stages[name](r, out)
        except MissingInput as exc:
            res = {"status": "skipped", "why": str(exc)}
        except DataProblem as exc:
            res = {"status": "error", "why": f"data problem: {exc}"[:900]}
        except Exception as exc:  # noqa: BLE001 - one stage failing never stops the round
            self.log.error("".join(traceback.format_exception(exc))[-3000:])
            res = {"status": "error", "why": f"{type(exc).__name__}: {exc}"[:600]}
        res = dict(res)
        res.update({"stage": name, "check": self.checks.get(name, ""), "fingerprint": fp,
                    "minutes": round((time.time() - start) / 60, 2)})
        write_json(out / "result.json", res)
        if ok_result(res):
            touch_done(out, {"stage": name})
        ran[name] = res
        return res

    # -------------------------------------------------------------- the runner
    def plan(self, only: Sequence[str] | None = None) -> list[str]:
        """The stages to run, in order; --only names stages and brings what `bring` lists for them."""
        stages = [s for s in self.order if s in self.stages]
        if only:
            bad = sorted(set(only) - set(stages))
            if bad:
                raise ValueError(f"{self.log_name} --only: unknown stages {bad} (known {stages})")
            want = set(only)
            for s in only:
                want |= set(self.bring.get(s, ()))
            stages = [s for s in stages if s in want]
        return stages

    def describe(self, r: Run, stages: Iterable[str]) -> str:
        lines = [f"round-{self.round} pilot plan ({r.profile}{', synthetic' if r.synthetic else ''}) -> {r.out}",
                 f"  chips root {r.chips_root}; device {r.device}"]
        for s in stages:
            state = stage_state(r, s)
            needs = ",".join(tuple(self.needs.get(s, ())) + tuple(f"({x})" for x in self.soft.get(s, ()))) or "-"
            lines.append(f"  {s:<6} needs {needs:<12} "
                         f"{'done: ' + str(state.get('verdict') or state.get('status')) if state else 'to run'}")
        return "\n".join(lines)

    def finished(self, r: Run) -> dict:
        """{stage: stored result} of every finished stage of the run."""
        out = {}
        for s in self.order:
            if s in self.stages:
                done = stage_state(r, s)
                if done is not None:
                    out[s] = done
        return out

    def meta(self, r: Run) -> dict:
        return {"round": self.round, "profile": r.profile, "synthetic": r.synthetic, "run": r.name,
                "config_digest": r.digest, "runs_root": str(r.runs_root)}

    def run(self, r: Run, *, only: Sequence[str] | None = None, force: Sequence[str] = (), budget_hours: float = 0.0,
            dry_run: bool = False, report: Callable[[Any, dict], Any] | None = None) -> Any:
        """Run the planned stages in order: `force` names stages to recompute ('all': every one); once
        `budget_hours` (> 0) are used up the remaining stages are reported as not_run. Returns {stage: result} of
        the stages run now and of the finished ones not run now, or what `report(run, results)` returns;
        {'dry_run': True, 'stages': [...]} with dry_run (the plan is logged, nothing runs)."""
        stages = self.plan(only)
        self.log.info(self.describe(r, stages))
        if dry_run:
            return {"dry_run": True, "stages": stages}
        start = time.time()
        results: dict[str, dict] = {}
        r.extra[self.memo] = {}
        forced = set(force)
        for s in stages:
            if budget_hours and (time.time() - start) / 3600.0 >= budget_hours:
                results[s] = {"status": "not_run", "why": f"time budget of {budget_hours} h used up"}
                self.log.warning(f"{self.log_name}: {s} not run (budget)")
                continue
            self.log.info(f"{self.log_name}: stage {s}")
            res = results[s] = self.run_stage(r, s, force=s in forced or "all" in forced)
            self.log.info(f"{self.log_name}: {s} -> {res.get('verdict') or res.get('status')}: "
                          f"{str(res.get('why', ''))[:400]}")
        for s, done in self.finished(r).items():
            results.setdefault(s, done)
        return report(r, results) if report is not None else results
