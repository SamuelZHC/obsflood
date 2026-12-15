"""GEOID main-tree fetch: shard selection, safe extraction, held-out and label-layer guards, SHA checks, resume,
the freeze-derived allow list (counts only) and byte ranges over a local HTTP server."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import shutil
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import corpus_fakes as fakes
from obsflood.corpus import geoid_fetch as gf
from obsflood.corpus.ingest import run_ingest
from obsflood.corpus.split import run_freeze, run_split


def _member(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 1700000000
    tar.addfile(info, io.BytesIO(data))


def make_shards(root: Path, plan: dict | None = None) -> dict:
    """Main-tree shards with allowed, other, held-out and escaping members, a shard without allowed members and a
    held-out tree shard (port of the TRACE-Flood fixture)."""
    plan = plan or {
        "geoid-flood/train/s1grd-0000.tar": ["EMSR900", "EMSR902", "EMSR858"],
        "geoid-flood/train/s1grd-0001.tar": ["EMSR999"],
        "geoid-flood/val/validity-0000.tar": ["EMSR901", "EMSR902"],
        "geoid-flood/train/label-0000.tar": ["EMSR900", "EMSR901", "EMSR902", "EMSR865"],
    }
    entries = []
    for path, codes in plan.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        layer = path.split("/")[-1].split("-")[0]
        names = []
        with tarfile.open(target, "w") as tar:
            for code in codes:
                name = f"geoid-flood/{path.split('/')[1]}/{code}-1/{layer}/{code}-1-0_{layer}.tif"
                _member(tar, name, f"{name} bytes".encode())
                names.append(name)
            if path.endswith("s1grd-0000.tar"):
                _member(tar, "../escape_EMSR900.tif", b"x")
                names.append("../escape_EMSR900.tif")
        entries.append({"path": path, "size": target.stat().st_size,
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "members": names})
    entries.append({"path": "geoid-flood-heldout/test/s1grd-0000.tar", "size": 10, "sha256": "0" * 64,
                    "members": ["geoid-flood-heldout/EMSR900-1/s1grd/x.tif"]})
    index = {"shards": entries}
    (root / "shard_index.json").write_text(json.dumps(index), encoding="utf-8")
    return index


def test_fetch_codes_offline(tmp_path):
    shards = tmp_path / "shards"
    make_shards(shards)
    dest = tmp_path / "dest"
    listed = gf.fetch_codes({900, 901, 865}, dest, shard_dir=shards, list_only=True)
    assert listed["shards"] == 3 and listed["listed"] and not (dest / "geoid-flood").exists()
    done = gf.fetch_codes({900, 901, 865}, dest, shard_dir=shards)
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert files == [".obsflood_geoid_source.json", ".obsflood_geoid_sources.jsonl", ".obsflood_geoid_state.json", "SHA256SUMS.obsflood",
                     "geoid-flood/train/EMSR900-1/label/EMSR900-1-0_label.tif",
                     "geoid-flood/train/EMSR900-1/s1grd/EMSR900-1-0_s1grd.tif",
                     "geoid-flood/train/EMSR901-1/label/EMSR901-1-0_label.tif",
                     "geoid-flood/val/EMSR901-1/validity/EMSR901-1-0_validity.tif"]
    assert not (tmp_path / "escape_EMSR900.tif").exists()
    assert done["files"] == 4 and done["kept"] == 4 and done["expected"] == 5        # the escaping member is listed
    for line in (dest / "SHA256SUMS.obsflood").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ")
        assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == digest
    again = gf.fetch_codes({900, 901, 865}, dest, shard_dir=shards)
    assert again["kept"] == 0 and again["done"] == 3                                 # resumed: nothing to do
    provenance = [json.loads(line) for line in (dest / gf.SOURCE_MANIFEST_FILE).read_text().splitlines()]
    assert provenance[-1]["requested_revision"] == "main" and provenance[-1]["resolved_commit"] is None
    assert provenance[-1]["revision_status"] == "offline_unverified"
    assert provenance[-1]["historical_files_revision"] == "not_reconstructed"
    more = gf.fetch_codes({900, 901, 902}, dest, shard_dir=shards, layers=["s1grd"])  # a new code: shard redone
    assert more["kept"] == 2 and (dest / "geoid-flood/train/EMSR902-1/s1grd").is_dir()
    with pytest.raises(gf.Refused):
        gf.fetch_codes({857, 858}, dest, shard_dir=shards)                           # held-out only
    with pytest.raises(gf.Refused):
        gf.fetch_codes({900}, dest, shard_dir=shards, layers=["nope"])
    with pytest.raises(FileNotFoundError):
        gf.fetch_codes({777}, tmp_path / "d2", shard_dir=shards)                     # no shard matches
    assert gf.tree_root(tmp_path / "x" / "geoid-flood") == (tmp_path / "x", tmp_path / "x" / "geoid-flood")
    assert gf.tree_root(tmp_path / "x") == (tmp_path / "x", tmp_path / "x" / "geoid-flood")


def test_extract_never_writes_an_unrequested_label_layer(tmp_path):
    shard = tmp_path / "s1grd-0000.tar"
    with tarfile.open(shard, "w") as tar:
        for name in ("geoid-flood/train/EMSR900-1/s1grd/EMSR900-1-0_s1grd.tif",
                     "geoid-flood/train/EMSR900-1/label/EMSR900-1-0_label.tif",
                     "geoid-flood/train/EMSR900-1/floodmask/EMSR900-1-0_floodmask.tif"):
            _member(tar, name, name.encode())
    root, manifest = tmp_path / "out" / "geoid-flood", tmp_path / "out" / "SHA256SUMS.obsflood"
    root.mkdir(parents=True)
    assert gf.extract(shard, root, {900}, manifest, ["s1grd", "validity"])[:2] == (1, 2)
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*.tif")) == [
        "train/EMSR900-1/s1grd/EMSR900-1-0_s1grd.tif"]
    assert gf.extract(shard, root, {900}, manifest, ["s1grd", "label"])[:2] == (2, 1)
    assert not (root / "train" / "EMSR900-1" / "floodmask").exists()
    assert gf.safe_parts("/abs/x") is None and gf.safe_parts("a/../b") is None and gf.safe_parts("c:/x") is None
    assert gf.safe_parts("./geoid-flood/train/a.tif") == ["train", "a.tif"]
    assert gf.classify("geoid-flood-heldout/test/s1grd-0000.tar")[0] == "geoid-flood-heldout"


def test_corrupt_shard_is_refused(tmp_path):
    shards = tmp_path / "shards"
    index = make_shards(shards)
    index["shards"][0]["sha256"] = "1" * 64
    (shards / "shard_index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(gf.Refused, match="SHA-256 mismatch"):
        gf.fetch_codes({900}, tmp_path / "dest", shard_dir=shards, layers=["s1grd"], workers=1)
    assert not list((tmp_path / "dest" / "geoid-flood").rglob("*.tif"))
    assert (shards / "geoid-flood/train/s1grd-0000.tar").is_file()                  # offline shards are kept


def _frozen(tmp_path, monkeypatch):
    ctx = fakes.make_world(tmp_path, monkeypatch)
    run_ingest(ctx)
    run_split(ctx)
    run_freeze(ctx)
    return ctx


def test_allow_list_comes_from_the_freeze(tmp_path, monkeypatch):
    ctx = _frozen(tmp_path, monkeypatch)
    freeze = ctx.freeze
    allow, report = gf.allowed_codes(freeze, "dev")
    # DEV main-tree activations: 162, 235, 319, 900; EMSR901 (GEOID-X test part) is T1 -> refused, counted
    assert allow == {162, 235, 319, 900}
    assert report["refused (a tile not DEV)"] == 1 and report["held-out dropped"] == 0
    pilot_allow, _ = gf.allowed_codes(freeze, "pilot")
    assert pilot_allow < allow and 900 not in pilot_allow                            # EMSR900: labels not on disk
    with pytest.raises(gf.Refused):
        gf.allowed_codes(freeze, "dev", sealed_test=["EMSR162"])
    with pytest.raises(Exception):
        gf.allowed_codes(freeze, "all")
    # end to end through the command function, offline, with every message captured
    shards = tmp_path / "shards"
    make_shards(shards, {"geoid-flood/train/s1grd-0000.tar": ["EMSR162", "EMSR901", "EMSR858"],
                         "geoid-flood/train/label-0000.tar": ["EMSR162", "EMSR901", "EMSR235"]})
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Keep()
    logging.getLogger("obsflood").addHandler(handler)
    try:
        code = gf.run_fetch_geoid(ctx, "dev", shard_dir=shards)
    finally:
        logging.getLogger("obsflood").removeHandler(handler)
    assert code == 0
    tree = tmp_path / "raw" / "geoid-x" / "geoid-flood"
    files = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*.tif"))
    assert files == ["train/EMSR162-1/label/EMSR162-1-0_label.tif", "train/EMSR162-1/s1grd/EMSR162-1-0_s1grd.tif",
                     "train/EMSR235-1/label/EMSR235-1-0_label.tif"]
    assert (tree.parent / "SHA256SUMS.obsflood").is_file()
    assert not any("EMSR901" in m or "EMSR858" in m for m in records)              # refused codes never named


class _RangeHandler(BaseHTTPRequestHandler):
    """Serves <root>/<path> at /datasets/links-ads/geoid-flood/resolve/main/<path>, honouring one byte range."""
    root: Path = Path(".")
    prefix = "/datasets/links-ads/geoid-flood/resolve/main/"

    def do_GET(self):  # noqa: N802 - http.server API
        path = self.root / self.path[len(self.prefix):] if self.path.startswith(self.prefix) else None
        if path is None or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        ask = self.headers.get("Range")
        if ask:
            start, end = (int(v) for v in ask.split("=")[1].split("-"))
            end = min(end, len(data) - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            data = data[start:end + 1]
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("method", ["curl", "urllib"])
def test_byte_ranges_over_local_http(tmp_path, monkeypatch, method):
    if method == "curl" and shutil.which("curl") is None:
        pytest.skip("curl is not installed")
    shards = tmp_path / "shards"
    index = make_shards(shards)
    with gzip.open(shards / "shard_index.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(index, stream)
    handler = type("Handler", (_RangeHandler,), {"root": shards})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_address[1]}")
    try:
        dest = tmp_path / "dest"
        out = gf.fetch_codes({900, 901}, dest, layers=["s1grd", "validity"], connections=3, workers=2,
                             downloader=method)
    finally:
        server.shutdown()
    tree = dest / "geoid-flood"
    files = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file())
    assert files == ["train/EMSR900-1/s1grd/EMSR900-1-0_s1grd.tif", "val/EMSR901-1/validity/EMSR901-1-0_validity.tif"]
    assert (tree / files[0]).read_bytes() == b"geoid-flood/train/EMSR900-1/s1grd/EMSR900-1-0_s1grd.tif bytes"
    assert not (dest / ".staging").exists() and out["kept"] == 2


def test_confirmation_set_fetches_only_activations_of_tiles_without_native(tmp_path, monkeypatch):
    import numpy as np
    from obsflood.config import ConfigError
    from obsflood.measure import scope as measure_scope
    from obsflood.store import TileStore
    ctx = _frozen(tmp_path, monkeypatch)
    rows = [r for r in ctx.freeze.manifest if r["dataset"] == "geoid"]
    tile_162 = next(r["tile_id"] for r in rows if r["emsr"] == "EMSR162")
    tile_235 = next(r["tile_id"] for r in rows if r["emsr"] == "EMSR235")
    monkeypatch.setattr(measure_scope, "confirmation_tiles", lambda ctx, unit=None: [tile_162, tile_235])
    TileStore(ctx.corpus_root).write(tile_235, "native", {"x": np.zeros((2, 2), np.float32)})  # already built
    assert gf.missing_confirmation_codes(ctx) == (1, {162})
    shards = tmp_path / "shards"
    make_shards(shards, {"geoid-flood/train/s1grd-0000.tar": ["EMSR162", "EMSR235"],
                         "geoid-flood/train/label-0000.tar": ["EMSR162", "EMSR235"]})
    assert gf.run_fetch_geoid(ctx, "dev", shard_dir=shards, confirmation_set=True) == 0
    tree = tmp_path / "raw" / "geoid-x" / "geoid-flood"
    files = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*.tif"))
    assert files == ["train/EMSR162-1/label/EMSR162-1-0_label.tif", "train/EMSR162-1/s1grd/EMSR162-1-0_s1grd.tif"]
    with pytest.raises(ConfigError):
        gf.run_fetch_geoid(ctx, "pilot", shard_dir=shards, confirmation_set=True)
    TileStore(ctx.corpus_root).write(tile_162, "native", {"x": np.zeros((2, 2), np.float32)})
    assert gf.run_fetch_geoid(ctx, "dev", shard_dir=shards, confirmation_set=True) == 0   # nothing left to fetch


def test_revision_is_shared_by_urls_hub_index_and_hub_shards(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    requested = "a" * 40
    calls = []

    def hub(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        local = tmp_path / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith(".gz"):
            with gzip.open(local, "wt") as stream:
                json.dump({"shards": []}, stream)
        else:
            local.write_bytes(b"mock shard")
        return str(local)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=hub))
    loader = gf.Downloader(tmp_path / "stage", method="hf", revision=requested)
    assert f"/resolve/{requested}/" in loader.url_of("shard_index.json.gz")
    assert loader.shard_index() == []
    loader.fetch_shard("test.tar", 0)
    assert [call[2]["revision"] for call in calls] == [requested, requested]
    assert all(call[2]["repo_type"] == "dataset" for call in calls)
    branch = gf.Downloader(tmp_path / "branch", method="urllib", revision="refs/pr/12")
    assert "/resolve/refs%2Fpr%2F12/" in branch.url_of("tree/a b.tar")
    assert branch.url_of("tree/a b.tar").endswith("tree/a%20b.tar")
    assert gf.revision_record(requested, offline=False)["revision_status"] == "requested_commit"
    assert gf.revision_record("main", offline=False)["revision_status"] == "unresolved"


def test_new_revision_refuses_existing_data_before_any_fetch(tmp_path, monkeypatch):
    dest = tmp_path / "existing"
    old = dest / "geoid-flood" / "already_used.tif"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"historical data must remain unchanged")

    def no_fetch(self):
        raise AssertionError("revision mismatch must be refused before fetching the index")

    monkeypatch.setattr(gf.Downloader, "shard_index", no_fetch)
    with pytest.raises(gf.Refused, match="new destination"):
        gf.fetch_codes({900}, dest, revision="a" * 40, workers=1)
    assert old.read_bytes() == b"historical data must remain unchanged"
    assert not (dest / gf.SOURCE_BINDING_FILE).exists()


def test_revision_bound_destination_resumes_and_refuses_a_different_request(tmp_path, monkeypatch):
    shards = tmp_path / "shards"
    make_shards(shards)
    dest = tmp_path / "dest"
    revision = "b" * 40
    first = gf.fetch_codes({900}, dest, shard_dir=shards, layers=["s1grd"], revision=revision, workers=1)
    assert first["kept"] == 1
    again = gf.fetch_codes({900}, dest, shard_dir=shards, layers=["s1grd"], revision=revision, workers=1)
    assert again["done"] == 1 and again["kept"] == 0
    state = json.loads((dest / gf.STATE_FILE).read_text())
    assert all(key.startswith("revision:") for key in state)
    binding = json.loads((dest / gf.SOURCE_BINDING_FILE).read_text())
    assert binding["requested_revision"] == revision and binding["resolved_commit"] is None

    def no_fetch(self):
        raise AssertionError("different source request must be refused before fetching")

    monkeypatch.setattr(gf.Downloader, "shard_index", no_fetch)
    with pytest.raises(gf.Refused, match="another source/revision"):
        gf.fetch_codes({900}, dest, shard_dir=shards, revision="c" * 40, workers=1, force=True)
    with pytest.raises(gf.Refused, match="another source/revision"):
        gf.fetch_codes({900}, dest, shard_dir=shards, workers=1)


def test_default_main_warns_and_records_unresolved_request_with_mocked_download(tmp_path, monkeypatch, caplog):
    shards = tmp_path / "shards"
    index = make_shards(shards)["shards"]
    monkeypatch.setattr(gf.Downloader, "shard_index", lambda self: index)

    def local_copy(self, path, size):
        target = self.staging / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shards / path, target)
        return target, None

    monkeypatch.setattr(gf.Downloader, "fetch_shard", local_copy)
    caplog.set_level(logging.WARNING, logger="obsflood")
    dest = tmp_path / "dest"
    gf.fetch_codes({900}, dest, layers=["s1grd"], workers=1, connections=1, downloader="urllib")
    manifest = json.loads((dest / gf.SOURCE_MANIFEST_FILE).read_text().splitlines()[-1])
    assert manifest["requested_revision"] == "main"
    assert manifest["revision_status"] == "unresolved" and manifest["resolved_commit"] is None
    assert manifest["extracted_shards"][0]["requested_revision"] == "main"
    assert "unresolved" in caplog.text and "historical files" in caplog.text


def test_public_parser_accepts_revision_and_rejects_empty_revision(tmp_path):
    from obsflood.cli import build_parser
    parser = build_parser()
    args = parser.parse_args(["prepare", "corpus", "fetch-geoid", "--revision", "a" * 40])
    assert args.revision == "a" * 40
    assert parser.parse_args(["prepare", "corpus", "fetch-geoid"]).revision is None
    with pytest.raises(gf.ConfigError, match="revision"):
        gf.Downloader(tmp_path / "stage", method="urllib", revision="")
