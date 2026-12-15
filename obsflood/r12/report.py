"""The round-12 report: the verdict table, the decision by section 5 of the contract, the numbers and figures."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..console import get_logger, log_table
from ..io import atomic_write_text, now_iso, read_csv, write_json
from .core import R12, passed
from .record import display_method

log = get_logger("r12")


def check_rows(results: Mapping[str, Mapping]) -> list[dict]:
    rows = []
    for stage, res in results.items():
        checks = res.get("checks") or {}
        if checks:
            for name, c in checks.items():
                rows.append({"check": name, "stage": stage, "verdict": c.get("verdict", ""), "why": str(c.get("why", ""))})
        else:
            rows.append({"check": str(res.get("check") or "-"), "stage": stage, "verdict": str(res.get("verdict") or res.get("status") or ""),
                         "why": str(res.get("why", ""))})
    return rows


def _word(results: Mapping[str, Mapping], stage: str, check: str | None = None) -> str:
    res = results.get(stage) or {}
    if check and (res.get("checks") or {}).get(check):
        res = res["checks"][check]
    return str(res.get("verdict") or res.get("status") or "not run").removeprefix("indicative_")


def decision(r: R12, results: Mapping[str, Mapping]) -> str:
    """The decision of section 7 of the contract, in words."""
    b1, b2 = _word(results, "conformal", "B1"), _word(results, "conformal", "B2")
    m = {k: _word(results, "intervals", k) for k in ("M1", "M2", "M3", "M4")}
    m6 = _word(results, "budget", "M6")
    selected = str((results.get("intervals") or {}).get("selected") or "none")
    if b1 == "fail":
        text = "the study drops the area intervals (B1 fail: a pixel-level interval is already calibrated)"
    elif b2 == "fail" and m["M1"] != "pass":
        text = "no event-level interval is valid (B2 and M1 fail): the study keeps the measurements only"
    elif m["M1"] == "pass" and m["M2"] == "pass" and m["M3"] == "pass":
        text = (f"the study is written as a method: the adaptive event-level interval (M1, M2, M3 pass; selected: "
                f"{selected}; stability over seeds M4 {m['M4']})")
    elif m["M1"] == "pass":
        text = (f"the study is written as an assessment with the two-sided event-level interval as the remedy (M1 pass; "
                f"M2 {m['M2']}, M3 {m['M3']}; selected: {selected}; M4 {m['M4']})")
    elif m["M1"] == "fail":
        text = (f"the two-sided interval does not improve on the symmetric one as required (M1 fail): the study keeps "
                f"the symmetric event-level interval of round 11 (B2 {b2})")
    else:
        text = f"undecided (B1 {b1}, B2 {b2}, M1 {m['M1']}, M2 {m['M2']}, M3 {m['M3']}, M4 {m['M4']})"
    text += f"; the error budget explains the width: M6 {m6}"
    text += ("; selection used development events. The stored confirmation, when present, is reported separately "
             "under C1–C3; subsequent analyses do not create another confirmation")
    if r.indicative:
        text = ("Indicative run (quick profile or synthetic world): the verdicts check the machinery and decide "
                "nothing. Read as: " + text)
    return text[0].upper() + text[1:] + "."


def stale(r: R12, results: Mapping[str, Mapping]) -> list[str]:
    """Finished stages whose stored result no longer matches what they depend on (the configuration, an upstream
    result or a chip set changed since they ran, for example after `--only` reran a stage before them)."""
    from .stages import ENGINE
    out = []
    for stage, res in results.items():
        if stage in ENGINE.volatile or not ENGINE.ok_result(res) or "fingerprint" not in res:
            continue
        if res["fingerprint"] != ENGINE.stage_fingerprint(r, stage):
            out.append(stage)
    return out


def write(r: R12, results: Mapping[str, Mapping]) -> dict:
    from .stages import ENGINE
    old = stale(r, results)
    if old:
        log.warning(f"report: stale results (run them again; they are marked and left out of the decision): {old}")
        results = {k: ({**v, "verdict": "stale", "status": "stale",
                        "why": "stale: an input of this stage changed after it ran; run it again. Was: "
                               + str(v.get("why", ""))[:300],
                        "checks": {name: {**c, "verdict": "stale"} for name, c in (v.get("checks") or {}).items()}}
                       if k in old else v) for k, v in results.items()}
    rows = check_rows(results)
    text = [f"# Paper experiment report ({r.name})", "",
            f"Written {now_iso()}; profile {r.profile}{', synthetic world' if r.synthetic else ''}; "
            f"config digest {r.digest[:12]}.", "", "## Decision", "", decision(r, results), "",
            "## Checks", "", "| Check | Stage | Verdict | Reason |", "|---|---|---|---|"]
    for x in rows:
        text.append(f"| {x['check']} | {x['stage']} | {x['verdict']} | {x['why'].replace('|', '/')[:600]} |")
    confirmation = []
    source = r.stage_dir("confirm") / "summary.csv"
    if source.is_file():
        confirmation = [{**x, "method_label": display_method(x.get("check", ""), x.get("method", ""))}
                        for x in read_csv(source)]
        text += ["", "## Stored confirmation", "",
                 "Historical method keys remain unchanged in the source CSV and JSON.", "",
                 "| Hazard | Check | Method | n | Mean | Stored width |", "|---|---|---|---|---|---|"]
        for x in confirmation:
            cells = [x.get(k, "") for k in ("hazard", "check", "method_label", "n", "mean", "median width")]
            text.append("| " + " | ".join(str(v).replace("|", "/") for v in cells) + " |")
        text += ["", "Stored width is full relative width for C1, relative half-width for C2, and extent ratio for C3. "
                 "The design-based Wald row uses the difference estimator and shares draws with the calibrated "
                 "difference interval; Wilson uses independent draws under the same design."]
    text += ["", "## Figures", ""]
    for stage in ENGINE.order:
        d = r.stage_dir(stage)
        figs = sorted(p for p in d.glob("*.png")) if d.is_dir() else []
        if figs:
            text += [f"### {stage}", ""] + [f"![{p.stem}]({stage}/{p.name})" for p in figs] + [""]
    atomic_write_text(r.out / "report.md", "\n".join(text) + "\n")
    write_json(r.out / "report.json", {"meta": ENGINE.meta(r), "decision": decision(r, results), "checks": rows,
                                       "confirmation": confirmation, "stages": {k: v for k, v in results.items()}})
    log_table(f"round 12 ({r.name}): verdicts", [{k: (v[:110] if k == "why" else v) for k, v in x.items()} for x in rows],
              max_width=110)
    log.info(f"report: {r.out / 'report.md'}")
    return dict(results)
