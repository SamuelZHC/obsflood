"""Locate input directories in the manuscript attachment and public data release."""
from pathlib import Path


def _directory(root, name, dated_name):
    """Avoid silently combining inputs from two extractions in the same folder."""
    root = Path(root)
    short, dated = root / name, root / dated_name
    if short.is_dir():
        if dated.is_dir():
            raise ValueError(
                f"Found both {name} and {dated_name} in {root}. Extract each archive separately."
            )
        return short
    if dated.is_dir():
        return dated
    raise FileNotFoundError(f"Expected {name} or {dated_name} under {root}")


def stored_audit(root):
    return _directory(root, "submission_evidence", "submission_evidence_20261215") / "stored_audit"


def archived_results(root):
    return _directory(root, "planning", "planning_20261227") / "results"
