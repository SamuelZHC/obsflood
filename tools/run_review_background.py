#!/usr/bin/env python3
"""Run only small CPU tests and stored-table checks, at idle priority.

This utility cannot launch training or development-array audits. Every output
is placed in a new directory outside the recorded runs. It stops its own process
group if memory or disk headroom falls below the configured limits.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "test_public_cli.py", "test_paper_record.py", "test_paper_audit.py",
    "test_public_export.py", "test_core.py", "test_inputs_cli.py",
    "test_corpus_guards.py", "test_r14_preflight.py", "test_r14_design.py",
    "test_r15_stages.py",
)


def write_status(out, record):
    temp = out / "status.tmp"
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    temp.replace(out / "status.json")


def available_memory_gb():
    values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(values["MemAvailable"].split()[0]) / 1024**2


def resource_problem(out, minimum_memory):
    if available_memory_gb() < minimum_memory:
        return "available RAM below configured minimum"
    if shutil.disk_usage(out).free < 2 * 1024**3:
        return "less than 2 GiB disk headroom"
    return None


def stop_own_child(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def worker(args):
    out, runs = Path(args.out).resolve(), Path(args.runs_root).resolve()
    state = json.loads((out / "status.json").read_text())
    state.update(status="running", pid=os.getpid(), steps=[])
    def interrupted(signum, frame):
        raise KeyboardInterrupt("background review was stopped")
    signal.signal(signal.SIGTERM, interrupted)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg",
               PYTHONDONTWRITEBYTECODE="1", OBSFLOOD_PROGRESS="off",
               MPLCONFIGDIR=str(out / "matplotlib"), XDG_CACHE_HOME=str(out / "cache"))
    (out / "tmp").mkdir()
    env["TMPDIR"] = str(out / "tmp")
    os.nice(19)
    allowed = os.sched_getaffinity(0)
    # Use one allowed CPU for this process and all its children.
    os.sched_setaffinity(0, {max(allowed)})
    state["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    state["gpu_enabled"] = False
    state["priority"] = "nice 19; idle I/O"
    ionice = shutil.which("ionice")
    if not ionice:
        raise RuntimeError("ionice is required for controlled background review")
    subprocess.run([ionice, "-c", "3", "-p", str(os.getpid())], check=True)
    commands = []
    if not args.skip_tests:
        commands.append(("unit-checks", [sys.executable, "-m", "pytest", "-q", "--maxfail=1",
                         "--basetemp", str(out / "pytest_tmp"), "-o", "cache_dir=" + str(out / "pytest_cache"),
                         *["tests/" + p for p in TESTS],
                         "-k", "not stage and not world and not run"]))
    commands += [
        ("stored-audit", [sys.executable, "-m", "obsflood", "paper", "audit",
                          "--runs-root", str(runs), "--out", str(out / "stored_audit")]),
        ("record-export", [sys.executable, "-m", "obsflood", "paper", "record",
                           "--runs-root", str(runs), "--outdir", str(out / "record")]),
        ("record-verify", [sys.executable, "-m", "obsflood", "paper", "record",
                           "--verify", str(out / "record")]),
    ]
    write_status(out, state)
    for name, command in commands:
        problem = resource_problem(out, args.min_memory_gb)
        if problem:
            state.update(status="stopped", reason=problem)
            write_status(out, state)
            return 2
        step = dict(name=name, command=command, status="running")
        state["steps"].append(step)
        write_status(out, state)
        started = time.monotonic()
        child = None
        try:
            with (out / (name + ".log")).open("x") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True)
                while child.poll() is None:
                    time.sleep(1)
                    problem = resource_problem(out, args.min_memory_gb)
                    if time.monotonic() - started > args.timeout:
                        problem = "step timeout"
                    if problem:
                        stop_own_child(child)
                        step.update(status="stopped", reason=problem)
                        state.update(status="stopped", reason=problem)
                        write_status(out, state)
                        return 2
                step.update(status="passed" if child.returncode == 0 else "failed",
                            returncode=child.returncode,
                            seconds=round(time.monotonic() - started, 2))
                if child.returncode:
                    state.update(status="failed", reason=name)
                    write_status(out, state)
                    return child.returncode
        except BaseException:
            if child:
                stop_own_child(child)
            raise
        write_status(out, state)
    state.update(status="passed", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_status(out, state)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="new output directory outside recorded runs")
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    p.add_argument("--status", type=Path, metavar="DIRECTORY", help="show an existing review status")
    p.add_argument("--skip-tests", action="store_true", help="only audit/export/verify stored records")
    p.add_argument("--min-memory-gb", type=float, default=4.0)
    p.add_argument("--timeout", type=int, default=300, help="maximum seconds per step")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.status:
        print((args.status / "status.json").read_text())
        return 0
    if args.out is None:
        p.error("--out is required when starting a review")
    if args.min_memory_gb < 4 or not 1 <= args.timeout <= 1800:
        p.error("require at least 4 GiB free RAM and timeout in [1, 1800]")
    if not hasattr(os, "sched_setaffinity") or not Path("/proc/meminfo").exists():
        p.error("this controlled background runner requires Linux")
    out, runs = args.out.resolve(), args.runs_root.resolve()
    if out.is_relative_to(runs) or runs.is_relative_to(out):
        p.error("output must be separate from recorded runs")
    if args.worker:
        try:
            return worker(args)
        except BaseException as error:
            state = json.loads((out / "status.json").read_text())
            state.update(status="failed", reason=f"{type(error).__name__}: {error}")
            write_status(out, state)
            return 1
    if not runs.is_dir():
        p.error("recorded runs root does not exist")
    if out.exists():
        p.error("output directory already exists; choose a new one")
    out.mkdir(parents=True)
    problem = resource_problem(out, args.min_memory_gb)
    if problem:
        write_status(out, {"status": "stopped", "reason": problem})
        print(problem, file=sys.stderr)
        return 2
    write_status(out, {"status": "queued", "steps": [], "gpu_enabled": False,
                       "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--out", str(out),
               "--runs-root", str(runs), "--min-memory-gb", str(args.min_memory_gb),
               "--timeout", str(args.timeout)]
    if args.skip_tests:
        command.append("--skip-tests")
    with (out / "worker.log").open("x") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
    (out / "worker.pid").write_text(str(child.pid) + "\n")
    print(json.dumps({"pid": child.pid, "output": str(out), "status": "queued"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
