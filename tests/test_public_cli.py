"""Public parser and stored-record dispatch; no models, arrays or training are run."""
from __future__ import annotations

import pytest

from obsflood.cli import build_parser, main


def test_paper_and_historical_alias_share_the_parser():
    parser = build_parser()
    for spelling in ("paper", "r12"):
        args = parser.parse_args(["--set", "r12.seed=7", spelling, "run", "--dry-run", "--set", "r12.bootstrap=9"])
        assert args.r12_command == "run" and args.dry_run
        assert args.overrides == ["r12.seed=7", "r12.bootstrap=9"]
        assert args.func.__name__ == "_run"


def test_public_prepare_group_keeps_data_preparation_commands():
    parser = build_parser()
    root = next(a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict))
    assert set(root.choices) == {"paper", "r12", "prepare"}
    prepare = next(a for a in root.choices["prepare"]._actions if isinstance(getattr(a, "choices", None), dict))
    assert set(prepare.choices) == {"paths", "corpus", "inputs", "chips", "qa", "synth"}
    assert parser.parse_args(["prepare", "paths"]).func
    with pytest.raises(SystemExit):
        parser.parse_args(["models"])


def test_record_requires_explicit_export_or_verify_and_defaults_to_small_files():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["paper", "record"])
    args = parser.parse_args(["paper", "record", "--verify", "saved"])
    assert args.lightweight and not args.hash_pipeline
    assert args.func.__name__ == "_record"
    with pytest.raises(SystemExit):
        parser.parse_args(["paper", "record", "--verify", "saved", "--outdir", "new"])


def test_record_dispatch_does_not_construct_a_run_or_touch_a_log(tmp_path, monkeypatch):
    from obsflood.r12 import record
    observed = []
    monkeypatch.setattr(record, "main", lambda args: observed.append(args.verify) or 0)
    log = tmp_path / "must-not-exist.log"
    assert main(["paper", "record", "--verify", "existing", "--log-file", str(log)]) == 0
    assert observed == ["existing"] and not log.exists()


def test_lightweight_record_error_is_a_nonzero_exit(monkeypatch, capsys):
    from obsflood.r12 import record

    def refuse(args):
        raise record.RecordError("stored rows have changed")

    monkeypatch.setattr(record, "main", refuse)
    assert main(["paper", "record", "--verify", "existing"]) == 1
    assert "stored rows have changed" in capsys.readouterr().err
