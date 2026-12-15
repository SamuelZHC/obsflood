"""GEOID-Flood main-tree download for the frozen corpus ('corpus fetch-geoid'); a library port of TRACE-Flood's
scripts/geoidx_fetch.py (shard index, shard selection, byte-range download with resume, SHA-256 check, safe
extraction of allow-listed members, sha256sum manifest).

What may be downloaded is decided from the freeze only: the GEOID main-tree activations whose tiles are all role DEV
(EXCLUDED tiles aside) within the scope (pilot: activations with a pilot tile; dev: every DEV activation). Activations
with any other role are refused and only counted, never named. The nine GEOID-Flood held-out activations are never
written, and an allow list that meets the GEOID-X test part is refused before anything is fetched. A label-layer
member (label, floodmask, permwater) is written only when that layer was requested, whatever shard holds it.

Files land in the main tree as the readers expect it: <raw_root('geoid_main')>/<split>/EMSR<n>-<aoi>/<layer>/...
(when that root is itself named 'geoid-flood'; else under <root>/geoid-flood/). Re-running resumes: finished shards
are recorded with the codes they were extracted for in <dest>/.obsflood_geoid_state.json and partial byte ranges stay
in <dest>/.staging. Verify afterwards with: sha256sum -c --quiet SHA256SUMS.obsflood (in <dest>).

An optional revision is used for both the remote index and shards. The default main is a floating reference;
the source manifest records it as unresolved. A full commit hash is recorded as a requested commit, not as an
independently resolved upstream version. New destinations get a source-request binding, and request records are
appended to .obsflood_geoid_sources.jsonl. Historical unversioned files are never relabelled as pinned; a different
revision requires a new destination. Non-main revisions also have separate partial-download and resume keys.

fetch_codes is also the byte download of the sealed stage's 'seal fetch-t1-labels' (label layer of the predicted
GEOID main-tree T1 activations, after the T1 predictions are frozen, into paths.obsflood.geoid_labels_root); its
on_shard callback receives each extracted shard's path, SHA-256 and counts (never codes) for the access log.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Mapping, Sequence

from ..config import ConfigError
from ..console import banner, get_logger, human_bytes, log_table, progress, stage
from .exposure import is_heldout_part, normalise_code

log = get_logger("corpus.geoid_fetch")
REPO = "links-ads/geoid-flood"
TREE = "geoid-flood"
LAYERS = ("s1grd", "s1rtc", "s2l2a", "dem", "label", "cloudmask", "floodmask", "permwater", "validity")
LABEL_LAYERS = ("label", "floodmask", "permwater")       # label-derived layers
SPLITS = ("train", "val", "test")
DEFAULT_LAYERS = ("s1grd", "validity", "label")
EMSR = re.compile(r"EMSR(\d{3,4})")
HELDOUT = {857, 858, 861, 864, 865, 866, 868, 870, 871}  # the GEOID-Flood held-out activations: never written
PART = re.compile(r"\.n\d\dr\d\d(\.t)?$")
STATUS = re.compile(r"^HTTP/\S+\s+(\d{3})", re.M)
CRANGE = re.compile(r"^content-range:\s*bytes\s+(\d+)-", re.M | re.I)
STATE_FILE = ".obsflood_geoid_state.json"
MANIFEST_FILE = "SHA256SUMS.obsflood"
SOURCE_MANIFEST_FILE = ".obsflood_geoid_sources.jsonl"
SOURCE_BINDING_FILE = ".obsflood_geoid_source.json"


def requested_revision(revision: str | None) -> str:
    """Keep the historical main default; a requested ref is not an inferred dataset version."""
    value = "main" if revision is None else str(revision)
    if not value or value != value.strip() or any(ord(c) < 32 for c in value):
        raise ConfigError("revision must be a non-empty commit hash, tag or branch without control characters")
    return value


def revision_record(revision: str, *, offline: bool) -> dict:
    """Provenance of this request only, never a retroactive claim about files already on disk."""
    commit = bool(re.fullmatch(r"[0-9a-fA-F]{40}", revision))
    return {"repository": REPO, "requested_revision": revision,
            "revision_status": "offline_unverified" if offline else "requested_commit" if commit else "unresolved",
            "resolved_commit": None, "source": "offline_shards" if offline else "huggingface",
            "applies_to": "this_request_only", "historical_files_revision": "not_reconstructed"}


def destination_source(dest: Path, provenance: dict, *, index_sha256: str | None = None, write: bool = False) -> None:
    """Refuse version mixing before shard downloads; never assign a new version to legacy files."""
    path = dest / SOURCE_BINDING_FILE
    old = None
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Refused("invalid destination source record; inspect it or use a new destination") from exc
        if not isinstance(old, dict) or any(old.get(k) != provenance[k] for k in ("repository", "requested_revision", "source")):
            raise Refused("destination belongs to another source/revision request; use a new destination or inspect it manually")
        if (provenance["requested_revision"] != "main" and index_sha256 is not None
                and old.get("index_canonical_sha256") != index_sha256):
            raise Refused("shard index changed under this revision request; use a new destination or inspect it manually")
    else:
        tree = dest / TREE
        populated = ((tree.is_dir() and any(tree.iterdir())) or (dest / STATE_FILE).exists()
                     or (dest / MANIFEST_FILE).exists())
        if populated:
            if provenance["requested_revision"] != "main":
                raise Refused("existing files have no verified revision binding; use a new destination for --revision "
                              "or inspect the historical files manually")
            return  # keep the historical main resume, explicitly unversioned
        if write:
            with path.open("x", encoding="utf-8") as stream:
                json.dump({**provenance, "binding": "new_destination_request",
                           "index_canonical_sha256": index_sha256}, stream, indent=2, sort_keys=True)
                stream.write("\n")


class Refused(Exception):
    """An input or a download that is refused (exit 2)."""


class NoRanges(Exception):
    """The server answered a byte-range request with the whole file."""


# ------------------------------------------------------------------ shards and members
def classify(path: str) -> tuple[str | None, str | None, str | None]:
    """(tree, split, layer) of a shard path; the held-out tree is checked first so it never matches the main tree."""
    tree = ("geoid-flood-heldout" if "geoid-flood-heldout" in path else
            "geoid-flood" if "geoid-flood" in path else None)
    tokens = re.split(r"[/._-]+", path)
    split = next((t for t in tokens if t in SPLITS), None)
    layer = next((t for t in tokens if t in LAYERS), None)
    return tree, split, layer


def member_codes(member) -> set[int]:
    return {int(c) for c in EMSR.findall(member if isinstance(member, str) else json.dumps(member))}


def safe_parts(name: str) -> list[str] | None:
    """The path parts of a tar member below the tree folder; None for an absolute, parent-relative or odd name."""
    if name.startswith("./"):
        name = name[2:]
    p = PurePosixPath(name)
    if (not name or p.is_absolute() or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        return None
    parts = list(p.parts)
    return parts[1:] if parts[0] == TREE else parts


def select_shards(index: Sequence[Mapping], allow: set[int], layers: Iterable[str], splits: Iterable[str], *,
                  all_shards: bool = False) -> tuple[list[dict], dict]:
    """Main-tree shards of the requested splits and layers holding at least one allowed member (unknown member lists
    are kept). Returns (shards, info with group sizes, skipped counts and the expected member count or None)."""
    layers, splits = set(layers), set(splits)
    shards, groups = [], {}
    skipped = skipped_bytes = 0
    expected: int | None = 0
    for shard in index:
        tree, split, layer = classify(str(shard.get("path", "")))
        if not (tree == TREE and split in splits and layer in layers):
            continue
        members = shard.get("members")
        mine = (sum(1 for m in members if not (isinstance(m, str) and m.endswith("/")) and member_codes(m) & allow)
                if isinstance(members, list) else None)
        if mine == 0 and not all_shards:
            skipped += 1
            skipped_bytes += int(shard.get("size", 0) or 0)
            continue
        expected = None if mine is None or expected is None else expected + mine
        shards.append(dict(shard))
        group = groups.setdefault(f"{tree}/{split}/{layer}", [0, 0])
        group[0] += 1
        group[1] += int(shard.get("size", 0) or 0)
    return shards, {"groups": groups, "skipped": skipped, "skipped_bytes": skipped_bytes, "expected": expected}


def extract(tar_path: Path, root: Path, allow: set[int], manifest_path: Path,
            layers: Iterable[str]) -> tuple[int, int, set[int]]:
    """Regular members of allowed activations -> root (each through a .part file and a rename); their sha256 is
    appended to the manifest. A label-layer member is written only when its layer was requested.
    Returns (kept, skipped, codes written)."""
    layers = set(layers)
    kept = skipped = 0
    codes: set[int] = set()
    with tarfile.open(tar_path) as tar, open(manifest_path, "a", encoding="utf-8", newline="\n") as manifest:
        for member in tar:
            parts = safe_parts(member.name) if member.isfile() else None
            code = EMSR.search(member.name)
            labelled = [t for t in re.split(r"[/._-]+", member.name) if t in LABEL_LAYERS and t not in layers]
            if not parts or code is None or int(code.group(1)) not in allow or labelled:
                skipped += 1
                continue
            out = root.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            digest = hashlib.sha256()
            with tar.extractfile(member) as src, open(tmp, "wb") as dst:
                for chunk in iter(lambda: src.read(1 << 22), b""):
                    digest.update(chunk)
                    dst.write(chunk)
            tmp.replace(out)
            manifest.write(f"{digest.hexdigest()}  {TREE}/{'/'.join(parts)}\n")
            kept += 1
            codes.add(int(code.group(1)))
    return kept, skipped, codes


def sha256_file(path: Path, block: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------ download
class Downloader:
    """Shard downloads: curl byte ranges over several connections (resumable), one curl connection when the server
    ignores ranges, urllib when curl is missing, huggingface_hub on request, or an offline shard folder."""

    def __init__(self, staging: Path, *, method: str = "curl", connections: int = 8, stall_seconds: int = 60,
                 shard_dir: Path | None = None, endpoint: str | None = None, retries: int = 30,
                 revision: str | None = None):
        if method not in ("curl", "urllib", "hf"):
            raise ConfigError(f"unknown downloader {method!r} (curl, urllib, hf)")
        if method == "curl" and shutil.which("curl") is None and shard_dir is None:
            log.warning("curl is not installed; downloading over one urllib connection per shard")
            method = "urllib"
        self.staging = Path(staging)
        self.method = method
        self.connections = max(1, min(int(connections), 99))
        self.stall_seconds = int(stall_seconds)
        self.shard_dir = Path(shard_dir) if shard_dir else None
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT", "https://huggingface.co")).rstrip("/")
        self.retries = int(retries)
        self.revision = requested_revision(revision)
        self.stop = threading.Event()

    def url_of(self, path: str) -> str:
        return (f"{self.endpoint}/datasets/{REPO}/resolve/{urllib.parse.quote(self.revision, safe='')}/"
                f"{urllib.parse.quote(path, safe='/')}")

    def _run(self, cmd: list[str]) -> tuple[int, str, str]:
        """Run a command to completion, or terminate it once stop is set."""
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        while proc.poll() is None:
            if self.stop.wait(1):
                proc.terminate()
                break
        out, err = proc.communicate()
        return proc.returncode, out or "", err or ""

    def fetch_whole(self, url: str, out: Path) -> Path:
        """url -> out over one connection, from scratch, with exponential backoff."""
        out.parent.mkdir(parents=True, exist_ok=True)
        last = ""
        for attempt in range(1, 6):
            if self.stop.is_set():
                raise RuntimeError("stopped")
            if out.exists():
                out.unlink()
            if self.method == "urllib":
                try:
                    tmp = out.with_name(out.name + ".dl")
                    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as dst:
                        shutil.copyfileobj(response, dst, 1 << 22)
                    tmp.replace(out)
                    return out
                except OSError as exc:
                    last = f"{type(exc).__name__}: {exc}"
            else:
                rc, _, err = self._run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "10", "--connect-timeout",
                                        "30", "-o", str(out), url])
                if rc == 0:
                    return out
                last = err.strip()[:200]
            log.warning(f"{url}: attempt {attempt} failed ({last}); retrying")
            self.stop.wait(min(120, 5 * 2 ** attempt))
        raise RuntimeError(f"{url}: download failed ({last})")

    @staticmethod
    def _last_response(header: Path) -> tuple[str | None, int | None]:
        try:
            text = header.read_text(encoding="latin-1")
        except OSError:
            return None, None
        heads = [m.start() for m in STATUS.finditer(text)]
        if not heads:
            return None, None
        block = text[heads[-1]:]
        crange = CRANGE.search(block)
        return STATUS.match(block).group(1), (int(crange.group(1)) if crange else None)

    def fetch_range(self, url: str, start: int, end: int, part: Path, label: str) -> None:
        """Bytes start..end of url into part; keeps what each attempt received and asks for the rest."""
        want = end - start + 1
        tmp, header = part.with_name(part.name + ".t"), part.with_name(part.name + ".h")
        for attempt in range(1, self.retries + 1):
            have = part.stat().st_size if part.is_file() else 0
            if have > want:
                part.unlink()
                have = 0
            if have == want:
                return
            if self.stop.is_set():
                raise RuntimeError("stopped")
            for f in (tmp, header):
                if f.exists():
                    f.unlink()
            rc, _, err = self._run(["curl", "-sSL", "--fail", "--connect-timeout", "30", "--speed-limit", "20000",
                                    "--speed-time", str(self.stall_seconds), "--max-filesize",
                                    str(max(want - have, 1 << 20)), "-r", f"{start + have}-{end}", "-D", str(header),
                                    "-o", str(tmp), url])
            status, first = self._last_response(header)
            got = tmp.stat().st_size if tmp.is_file() else 0
            if status == "200":
                for f in (tmp, header):
                    if f.exists():
                        f.unlink()
                raise NoRanges(label)
            if status == "206" and first == start + have and 0 < got <= want - have:
                with open(part, "ab") as dst, open(tmp, "rb") as src:
                    shutil.copyfileobj(src, dst, 1 << 22)
            else:
                got = 0
            for f in (tmp, header):
                if f.exists():
                    f.unlink()
            if rc != 0 and attempt >= 3 and not self.stop.is_set():
                log.warning(f"retrying {label} (attempt {attempt}): {err.strip()[:160] or 'HTTP ' + str(status)}")
            if got == 0:
                self.stop.wait(min(60, 5 * attempt))
        raise RuntimeError(f"{label}: bytes {start}-{end} still incomplete after {self.retries} attempts")

    def fetch_shard(self, path: str, size: int) -> tuple[Path, str | None]:
        """A shard -> (local file, sha256 when computed while joining the ranges)."""
        if self.shard_dir is not None:
            return self.shard_dir / path, None
        if self.method == "hf":
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=self.staging,
                                       revision=self.revision)), None
        out = Path(self.staging, *path.split("/"))
        out.parent.mkdir(parents=True, exist_ok=True)
        if size <= 0 or self.method == "urllib":
            return self.fetch_whole(self.url_of(path), out), None
        if out.is_file() and out.stat().st_size == size:
            return out, None
        n = self.connections
        for old in out.parent.glob(out.name + ".n*"):
            if not old.name.startswith(f"{out.name}.n{n:02d}r"):
                old.unlink()
        step = -(-size // n)
        spans = [(a, min(size, a + step) - 1) for a in range(0, size, step)]
        parts = [out.with_name(f"{out.name}.n{n:02d}r{i:02d}") for i in range(len(spans))]
        url = self.url_of(path)
        try:
            with ThreadPoolExecutor(max_workers=len(spans)) as pool:
                futures = [pool.submit(self.fetch_range, url, a, b, p, f"{path} [{i + 1}/{len(spans)}]")
                           for i, ((a, b), p) in enumerate(zip(spans, parts))]
                for future in futures:
                    future.result()
        except NoRanges:
            for p in parts:
                if p.exists():
                    p.unlink()
            log.info(f"{path}: the server ignores byte ranges; one connection for this shard")
            return self.fetch_whole(url, out), None
        except BaseException:
            self.stop.set()
            raise
        digest = hashlib.sha256()
        joined = out.with_name(out.name + ".cat")
        with open(joined, "wb") as dst:
            for p in parts:
                with open(p, "rb") as src:
                    for chunk in iter(lambda: src.read(1 << 22), b""):
                        digest.update(chunk)
                        dst.write(chunk)
        joined.replace(out)
        for p in parts:
            p.unlink()
        return out, digest.hexdigest()

    def shard_index(self) -> list[dict]:
        if self.shard_dir is not None:
            index = self.shard_dir / "shard_index.json"
            if not index.is_file():
                raise FileNotFoundError(f"{index}: the offline shard index is missing")
            return json.loads(index.read_text(encoding="utf-8"))["shards"]
        self.staging.mkdir(parents=True, exist_ok=True)
        local = self.staging / "shard_index.json.gz"
        if local.exists():
            local.unlink()
        if self.method == "hf":
            from huggingface_hub import hf_hub_download
            local = Path(hf_hub_download(REPO, "shard_index.json.gz", repo_type="dataset", local_dir=self.staging,
                                         revision=self.revision))
        else:
            self.fetch_whole(self.url_of("shard_index.json.gz"), local)
        with gzip.open(local, "rt", encoding="utf-8") as stream:
            return json.load(stream)["shards"]


def staged_bytes(staging: Path) -> int:
    total = 0
    for dirpath, _, files in os.walk(staging):
        for name in files:
            if PART.search(name):
                try:
                    total += os.path.getsize(os.path.join(dirpath, name))
                except OSError:
                    pass
    return total


# ------------------------------------------------------------------ what may be fetched
def allowed_codes(freeze, scope: str, sealed_test: Iterable[str] = (), reserved: Iterable[str] = (),
                  kept_tiles: Iterable[str] = ()) -> tuple[set[int], dict]:
    """Codes (as ints) of GEOID main-tree activations whose tiles are all DEV (EXCLUDED aside) in the scope; counts
    of refused activations only. Held-out codes are dropped; a GEOID-X test code is refused outright; codes of the
    active round-3 reserve (obsflood/reserve.py) are dropped and counted, and so are activations whose DEV tiles all
    lie in its buffer (kept_tiles: Freeze.reserved)."""
    if scope not in ("pilot", "dev"):
        raise ConfigError(f"unknown scope {scope!r} (pilot, dev)")
    roles, pilot = freeze.roles, freeze.pilot
    by_code: dict[str, set[str]] = {}
    dev_tiles: dict[str, set[str]] = {}
    in_scope: set[str] = set()
    for row in freeze.manifest:
        if row["dataset"] != "geoid" or is_heldout_part(row["part"]):
            continue
        code = normalise_code(row["emsr"]) or normalise_code(str(row["event_id"]).split(":", 1)[-1])
        if not code:
            continue
        by_code.setdefault(code, set()).add(roles.get(row["tile_id"], "missing"))
        if roles.get(row["tile_id"]) == "DEV":
            dev_tiles.setdefault(code, set()).add(row["tile_id"])
        if scope == "dev" or row["tile_id"] in pilot:
            in_scope.add(code)
    allowed = {c for c in in_scope if "DEV" in by_code[c] and by_code[c] <= {"DEV", "EXCLUDED"}}
    heldout = {c for c in allowed if int(c[4:]) in HELDOUT}
    allowed -= heldout
    clash = allowed & {normalise_code(c) for c in sealed_test}
    if clash:
        raise Refused(f"{len(clash)} GEOID-X test activation(s) hold only DEV tiles in the freeze; refusing to fetch "
                      "(check the exposure record)")
    kept_back = allowed & {normalise_code(c) for c in reserved}
    allowed -= kept_back
    kept = set(kept_tiles)
    buffered = {c for c in allowed if kept and dev_tiles.get(c) and dev_tiles[c] <= kept}
    allowed -= buffered
    report = {"scope": scope, "activations in scope": len(in_scope), "allowed": len(allowed),
              "refused (a tile not DEV)": len(in_scope - allowed - heldout - kept_back - buffered),
              "held-out dropped": len(heldout), "round-3 reserve kept back": len(kept_back),
              "round-3 buffer kept back": len(buffered)}
    return {int(c[4:]) for c in allowed}, report


def tree_root(raw_root: Path) -> tuple[Path, Path]:
    """(dest, tree): the main tree is <dest>/geoid-flood; a raw root already named 'geoid-flood' is the tree."""
    raw_root = Path(raw_root)
    if raw_root.name == TREE:
        return raw_root.parent, raw_root
    return raw_root, raw_root / TREE


def _load_state(path: Path) -> dict[str, list[int]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): [int(c) for c in v] for k, v in data.items()} if isinstance(data, dict) else {}


def _write_state(path: Path, state: Mapping[str, Iterable[int]]) -> None:
    from ..io import atomic_write_text
    atomic_write_text(path, json.dumps({k: sorted(set(v)) for k, v in sorted(state.items())}, indent=1) + "\n")


def fetch_codes(allow: set[int], dest: Path, *, layers: Sequence[str] = DEFAULT_LAYERS,
                splits: Sequence[str] = SPLITS, workers: int = 4, connections: int = 8, list_only: bool = False,
                shard_dir: Path | None = None, downloader: str = "curl", all_shards: bool = False,
                force: bool = False, on_shard: Callable[[dict], None] | None = None,
                revision: str | None = None) -> dict:
    """Download and extract the shards holding `allow` (ints) into <dest>/geoid-flood. Returns a summary (with
    'shard_files': path, sha256, files kept per shard extracted in this run); `on_shard` gets each such record as it
    is extracted. Raises Refused / FileNotFoundError / RuntimeError on refusal, missing inputs or failed downloads."""
    for layer in layers:
        if layer not in LAYERS:
            raise Refused(f"unknown layer {layer!r}; choose from {LAYERS}")
    for split in splits:
        if split not in SPLITS:
            raise Refused(f"unknown split {split!r}; choose from {SPLITS}")
    allow = set(allow) - HELDOUT
    if not allow:
        raise Refused("no activation may be fetched")
    revision = requested_revision(revision)
    provenance = revision_record(revision, offline=shard_dir is not None)
    if provenance["revision_status"] != "requested_commit":
        log.warning(f"GEOID requested revision {revision!r} is unresolved as a remote commit "
                    f"({provenance['source']}); existing historical files are not thereby version-pinned")
    dest = Path(dest)
    if not list_only:
        destination_source(dest, provenance)
    dest.mkdir(parents=True, exist_ok=True)
    # A different requested version must not reuse main's partial bytes or finished-shard markers.
    revision_key = hashlib.sha256(revision.encode()).hexdigest()[:16]
    staging = dest / (".staging" if revision == "main" else f".staging-revision-{revision_key}")
    loader = Downloader(staging, method=downloader, connections=connections, shard_dir=shard_dir, revision=revision)
    index = loader.shard_index()
    index_sha256 = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    if not list_only:
        destination_source(dest, provenance, index_sha256=index_sha256, write=True)
    shards, info = select_shards(index, allow, layers, splits, all_shards=all_shards)
    total = sum(int(s.get("size", 0) or 0) for s in shards)
    log_table("shards to fetch", [{"group": k, "shards": n, "size": human_bytes(b)}
                                  for k, (n, b) in sorted(info["groups"].items())], logger=log)
    log.info(f"{len(allow)} activation(s), {len(shards)} shard(s), {human_bytes(total)} "
             f"({info['skipped']} shard(s), {human_bytes(info['skipped_bytes'])} without allowed members skipped); "
             f"free space {human_bytes(shutil.disk_usage(dest).free)}; the index lists "
             f"{info['expected'] if info['expected'] is not None else 'an unknown number of'} allowed files")
    summary = {"shards": len(shards), "bytes": total, "expected": info["expected"], "kept": 0, "skipped": 0,
               "done": 0, "listed": list_only, "shard_files": [], "source": provenance}
    if not shards:
        shutil.rmtree(staging, ignore_errors=True)
        raise FileNotFoundError("no shard holds an allowed activation; first index paths: "
                                + ", ".join(str(s.get("path")) for s in index[:5]))
    if list_only:
        shutil.rmtree(staging, ignore_errors=True)
        return summary
    root = dest / TREE
    root.mkdir(parents=True, exist_ok=True)
    state_path, manifest_path = dest / STATE_FILE, dest / MANIFEST_FILE
    state = {} if force else _load_state(state_path)

    def state_key(shard: Mapping) -> str:
        path = str(shard["path"])
        return path if revision == "main" else f"revision:{revision_key}:{path}"

    def wanted(shard: Mapping) -> set[int]:
        members = shard.get("members")
        return (set().union(*(member_codes(m) for m in members)) & allow) if isinstance(members, list) else set(allow)

    def finished(shard: Mapping) -> bool:
        key = state_key(shard)
        return key in state and wanted(shard) <= set(state[key])

    todo = [s for s in shards if not finished(s)]
    summary["done"] = len(shards) - len(todo)
    if summary["done"]:
        log.info(f"{summary['done']} shard(s) already extracted for these activations (resume)")
    bar = progress(total=len(todo), desc="geoid shards", unit="shard")
    started, base = time.monotonic(), staged_bytes(staging)
    progress_bytes = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            queue = iter(todo)
            running = {}
            for shard in queue:
                running[pool.submit(loader.fetch_shard, shard["path"], int(shard.get("size", 0) or 0))] = shard
                if len(running) >= max(1, int(workers)):
                    break
            last_note = 0.0
            while running:
                finished_now, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                if time.monotonic() - last_note > 5:
                    now = progress_bytes + staged_bytes(staging) - base
                    rate = now / max(1.0, time.monotonic() - started)
                    bar.set_postfix(got=human_bytes(now), rate=f"{human_bytes(rate)}/s", refresh=True)
                    last_note = time.monotonic()
                for future in finished_now:
                    shard = running.pop(future)
                    tar_path, digest = future.result()
                    actual = digest or sha256_file(tar_path)
                    if shard.get("sha256") and actual != shard["sha256"]:
                        if shard_dir is None:
                            tar_path.unlink()
                        raise Refused(f"{shard['path']}: SHA-256 mismatch (shard deleted); rerun to fetch it again")
                    kept, skipped, codes = extract(tar_path, root, allow, manifest_path, layers)
                    if shard_dir is None and tar_path.exists():
                        tar_path.unlink()
                    key = state_key(shard)
                    state[key] = sorted(set(state.get(key, [])) | codes | wanted(shard))
                    _write_state(state_path, state)
                    summary["kept"] += kept
                    summary["skipped"] += skipped
                    record = {"path": str(shard["path"]), "sha256": actual, "kept": kept, "activations": len(codes),
                              "requested_revision": revision}
                    summary["shard_files"].append(record)
                    if on_shard is not None:
                        on_shard(dict(record))
                    progress_bytes += int(shard.get("size", 0) or 0)
                    bar.update(1)
                    nxt = next(queue, None)
                    if nxt is not None:
                        running[pool.submit(loader.fetch_shard, nxt["path"], int(nxt.get("size", 0) or 0))] = nxt
        shutil.rmtree(staging, ignore_errors=True)
    except BaseException:
        loader.stop.set()
        raise
    finally:
        bar.close()
    files = 0
    if manifest_path.is_file():
        last = {}
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            digest, _, rel = line.partition("  ")
            last[rel] = digest
        from ..io import atomic_write_text
        atomic_write_text(manifest_path, "".join(f"{d}  {r}\n" for r, d in sorted(last.items())))
        files = len(last)
    summary["files"] = files
    # An append-only request manifest is separate from the historical sha256sum and state formats.
    # Resumed shards are counted, not relabelled as having a newly established upstream version.
    source_record = {**provenance, "completed_at_unix": time.time(), "completed": True,
                     "index_canonical_sha256": index_sha256,
                     "reused_shards": summary["done"],
                     "legacy_main_resume_unverified": summary["done"] if revision == "main" else 0,
                     "extracted_shards": summary["shard_files"]}
    with (dest / SOURCE_MANIFEST_FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(source_record, sort_keys=True) + "\n")
    return summary


def missing_confirmation_codes(ctx) -> tuple[int, set[int]]:
    """(tiles, codes as ints): the GEOID confirmation tiles of measure.seal (its configured unit) without a native
    layer, and their activations. Label-free (store.has only); the ids are never printed."""
    from ..measure.scope import confirmation_tiles
    from ..store import TileStore
    store = TileStore(ctx.corpus_root)
    rows = ctx.freeze.manifest_by_id
    tiles, codes = 0, set()
    for tile in confirmation_tiles(ctx):
        row = rows.get(tile)
        if row is None or row["dataset"] != "geoid" or store.has(tile, "native"):
            continue
        tiles += 1
        code = normalise_code(row["emsr"]) or normalise_code(str(row["event_id"]).split(":", 1)[-1])
        if code:
            codes.add(int(code[4:]))
    return tiles, codes


def run_fetch_geoid(ctx, scope: str = "pilot", *, layers: Sequence[str] = DEFAULT_LAYERS,
                    splits: Sequence[str] = SPLITS, workers: int = 4, connections: int = 8, list_only: bool = False,
                    shard_dir: str | Path | None = None, downloader: str = "curl", all_shards: bool = False,
                    force: bool = False, confirmation_set: bool = False, revision: str | None = None) -> int:
    """'corpus fetch-geoid': the frozen DEV activations of the GEOID main tree. Exit 0 done, 2 refused or failed,
    3 missing input or no shard matched. confirmation_set (scope dev): only the allowed activations holding a GEOID
    confirmation tile (measure.seal) without a native layer (missing_confirmation_codes; counts only)."""
    from .exposure import ExposureRules
    if confirmation_set and scope != "dev":
        raise ConfigError("--confirmation-set needs --scope dev (the confirmation tiles are DEV tiles outside the "
                          "pilot)")
    freeze = ctx.freeze
    raw = ctx.local.raw_root("geoid_main")
    dest, root = tree_root(raw)
    banner("corpus fetch-geoid: GEOID-Flood main-tree shards of frozen DEV activations", {
        "freeze": freeze.freeze_id, "scope": scope, "layers": ", ".join(layers), "splits": ", ".join(splits),
        "tree": root, "manifest": dest / MANIFEST_FILE, "source": shard_dir or f"huggingface.co/datasets/{REPO}",
        "list only": list_only}, log)
    try:
        with stage("allowed activations", log) as note:
            rules = ExposureRules.load(freeze.directory / "exposure.yaml", ctx.local, geoid_main=True,
                                       cfg=ctx.cfg, freeze=freeze)
            from ..reserve import load_reserve
            reserve = load_reserve(ctx.corpus_root)
            allow, report = allowed_codes(freeze, scope, rules.sealed_codes.geoid_main_test,
                                          reserve.codes if reserve.active else (),
                                          getattr(freeze, "reserved", ()) if reserve.active else ())
            log_table("activations (counts only)", [report], logger=log)
            if confirmation_set:
                tiles, codes = missing_confirmation_codes(ctx)
                before = len(allow)
                outside = len(codes - allow)
                allow &= codes
                log.info(f"--confirmation-set: {tiles} GEOID confirmation tile(s) without a native layer in "
                         f"{len(codes)} activation(s); {len(allow)} of the {before} allowed kept"
                         + (f", {outside} not allowed (left as they are)" if outside else "") + " (ids not shown)")
            note["summary"] = f"{len(allow)} allowed"
        if not allow and confirmation_set:
            log.info("--confirmation-set: no allowed activation holds a confirmation tile without a native layer; "
                     "nothing to fetch")
            return 0
        if not allow:
            log.error("no GEOID main-tree activation of the scope holds only DEV tiles; nothing to fetch")
            return 3
        with stage("fetch", log) as note:
            summary = fetch_codes(allow, dest, layers=layers, splits=splits, workers=workers, connections=connections,
                                  list_only=list_only, shard_dir=Path(shard_dir) if shard_dir else None,
                                  downloader=downloader, all_shards=all_shards, force=force, revision=revision)
            note["summary"] = (f"{summary['kept']} files written, {summary['shards']} shard(s)"
                               if not list_only else "listed only")
    except Refused as exc:
        log.error(f"REFUSED: {exc}")
        return 2
    except FileNotFoundError as exc:
        log.error(f"MISSING: {exc}")
        return 3
    except (RuntimeError, OSError, tarfile.TarError) as exc:
        log.error(f"FAILED: {type(exc).__name__}: {exc}; rerun to resume")
        return 2
    if not list_only:
        check = "" if summary["expected"] is None else (
            "; matches the index" if summary["files"] >= summary["expected"] else
            f"; WARNING: the index lists {summary['expected']}")
        log.info(f"done: {summary['files']} file(s) in {dest / MANIFEST_FILE}{check} "
                 f"(verify: cd {dest} && sha256sum -c --quiet {MANIFEST_FILE})")
        log.info("next: python -m obsflood prepare corpus build (local images are matched at build time)")
    return 0
