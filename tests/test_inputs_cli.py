"""The 'prepare inputs' command: parser, layer parsing, status, and fetch through the CLI with a fake network."""
from __future__ import annotations

import pytest

from inputs_fixtures import FakeSearch, SceneFactory, archive_scene, make_corpus, tile_grid, utc
from obsflood.cli import build_parser, main
from obsflood.config import ConfigError
from obsflood.inputs import s1rtc
from obsflood.inputs.cli import parse_layers
from obsflood.inputs.sign import Signer
from obsflood.store import TileStore


def test_parser_and_layers():
    parser = build_parser()
    args = parser.parse_args(["prepare", "inputs", "fetch", "--scope", "dev", "--layers", "terrain,s1", "--workers", "3",
                              "--force", "--datasets", "kurosiwo,geoid", "impactmesh"])
    assert args.action == "fetch" and args.scope == "dev" and args.workers == 3 and args.force
    assert parse_layers("terrain,s1", False) == ["s1", "terrain"]
    assert parse_layers(None, False) == ["s1", "terrain"] and parse_layers(None, True) == ["s1", "terrain", "s2"]
    with pytest.raises(ConfigError):
        parse_layers("s1,dem", False)
    with pytest.raises(SystemExit):
        parser.parse_args(["prepare", "inputs", "fetch", "--scope", "everything"])
    assert main(["prepare", "inputs"]) == 2


def _ctx(tmp_path):
    factory = SceneFactory(tmp_path / "scenes")
    features, _ = archive_scene(factory, post=utc(2021, 5, 1), n_archive=6, n_other=2)
    tiles = {"impactmesh/a": {"grid": tile_grid(), "event": "impactmesh:EMSR1"},
             "impactmesh/b": {"grid": tile_grid(x0=500320.0), "event": "impactmesh:EMSR1", "pilot": False}}
    return make_corpus(tmp_path, tiles), features


def test_status_and_fetch_through_the_cli(tmp_path, monkeypatch):
    ctx, features = _ctx(tmp_path)
    local = ["--local-paths", ctx.local_path, "--set", "inputs.s1.stats_frames=4", "--set",
             "inputs.s1.archive_frames=2", "--set", "inputs.fetch.workers=1"]
    assert main(["prepare", "inputs", "status", "--scope", "pilot"] + local) == 0
    assert main(["prepare", "inputs", "fetch", "--layers", "bogus"] + local) == 2
    search = FakeSearch(features)

    def fake_network(cfg, cache_root, refresh=False):
        assert str(cache_root) == str(ctx.local.cache_root)
        return s1rtc.Network(search=search, signer=Signer(fetch=lambda u: {"token": "t"}, use_library=False),
                             sleep=lambda s: None)

    monkeypatch.setattr(s1rtc, "default_network", fake_network)
    assert main(["prepare", "inputs", "fetch", "--scope", "pilot", "--layers", "s1"] + local) == 0
    store = TileStore(ctx.corpus_root)
    assert store.has("impactmesh/a", "unified") and not store.has("impactmesh/b", "unified")   # not in the pilot
    assert store.read("impactmesh/a", "unified")["archive"].shape[0] == 2
    assert main(["prepare", "inputs", "status", "--scope", "dev"] + local) == 0
    assert main(["prepare", "inputs", "fetch", "--scope", "pilot", "--layers", "s1", "--workers", "0"] + local) == 2
    assert search.bodies and (ctx.corpus_root / "build" / "inputs_s1_summary.json").is_file()
    # --tiles-from keeps the scope's tiles it names (an unknown id is ignored, nothing outside the scope is added)
    listed = tmp_path / "tiles.txt"
    listed.write_text("# fresh tiles\nimpactmesh/a\nnot/a-tile\n", encoding="utf-8")
    assert main(["prepare", "inputs", "fetch", "--scope", "dev", "--layers", "s1", "--tiles-from", str(listed)] + local) == 0
    assert not store.has("impactmesh/b", "unified")
    listed.write_text("impactmesh/b\n", encoding="utf-8")
    assert main(["prepare", "inputs", "fetch", "--scope", "dev", "--layers", "s1", "--tiles-from", str(listed)] + local) == 0
    assert store.has("impactmesh/b", "unified")
    listed.write_text("# nothing\n", encoding="utf-8")
    assert main(["prepare", "inputs", "fetch", "--scope", "dev", "--layers", "s1", "--tiles-from", str(listed)] + local) == 2
