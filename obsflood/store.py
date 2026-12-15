"""The tile store: one folder per tile under corpus_root/tiles/<dataset>/<key>/, one .npz per layer.

Layers (arrays on the tile's canonical grid, H x W; meta is a JSON dict saved inside the file):
  native     post f16 (2,H,W) dB [VV,VH]; pre f16 (P,2,H,W) dB; valid u8 (H,W); meta: native_grid, grid, dates, files,
             sar_units (a SAR not in dB, e.g. GF-FloodNet DN, is stored as warped values), valid_channels
  labels     label u8 (H,W) in schema codes (D/O/N/W/U); optional label_alt u8 (C2S-MS S2-side labels);
             meta: asserts, label_source. Written and read only through the LabelGuard (see guard below)
  unified    post f16 (2,H,W) dB; post_valid u8; pre f16 (2,H,W) dB (latest archive frame); archive u8 (K,2,h,w)
             quantised dB (ARCHIVE_DB_RANGE, 255 = nodata); archive_days i16 (K) days before post; stats f16 (5,2,h,w)
             [mean, std, q10, q50, q90] dB; stats_depth u8 (h,w); (h,w) is the archive grid (meta archive_res_m,
             default 20 m: h = ceil(H/2)); meta: passes, orbit, pass direction, dates, post_match, resolutions,
             settings_fp and settings (inputs.s1 digest; another digest makes the layer stale)
  placebo    the unified archive fields (archive, archive_days, stats, stats_depth) from another relative orbit; meta:
             selection {salt, tiles, scope}, settings_fp, placebo_coverage, placebo_valid_fraction
  terrain    dem f32 (H,W) absolute m (GLO-30, EGM2008; the batch keys dem = minus the tile median and dem_abs);
             slope f16 deg; relief f16 m; hand f16 m; geom u8 (layover 1 | shadow 2; the batch key geom); meta
  landcover  worldcover u8 (H,W) ESA classes (0 = nodata) on the tile grid (derived cover; the input group
             'landcover', data/inputs.py); meta
  optical    s2 f16 (B,H,W) reflectance; s2_valid u8; meta: bands, dates
  derived    dprime f16 (2,H,W) [VV,VH]; obs u8 (schema.OBS_*); cover u8 (schema.COVER_*); refwater u8 (0/1, 255);
             meta: thresholds and the d' policy, inputs (fingerprints of unified/terrain/landcover and the parameter
             digest; another record makes labels derive redo the tile), inputs_built
  cems       cems u8 (H,W): 0 outside every product AOI, 1 observed flood, 2 reference/normal water, 3 AOI non-flood;
             meta: products, sensors, dates, delta days to the post SAR
A tile's grid (geo.Grid) is meta['grid'] of its native layer; every other layer repeats it and is checked against it.

The measurement seal (obsflood/measure/seal.py): the new events' labels and CEMS reference layers are never read,
decoded or written before the one registered read. Every read and write of the 'labels', 'cems', 'cems_eo' and
'cemsref' layers of a protected tile is refused unless a MeasurementSession (the one registered read) covers it;
covered accesses are appended to access/label_reads.jsonl. Protected, at all times and with or without a scope
record: the computed confirmation candidates (protected_candidates: the event- and cluster-rule confirmation sets of
measure.seal, from the frozen split and manifest only, label-free), the tiles of the scope record
<corpus_root>/access/measurement_seal.json and the tiles its exclusion rule left out (measure seal scope
--drop-without-inputs; measure_left_out). A session covers the record's tiles only: every other protected tile is
refused always. A store with a LabelGuard asks the guard; a store without one reads the corpus's scope record itself
(reloaded whenever the file changes) and the candidates of the corpus's current frozen manifest (a malformed record,
or a protected set that cannot be computed, raise: fail closed). Every other layer stays unguarded.
"""
from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .geo import Grid
from .io import load_npz, save_npz
from .schema import dataset_of

LAYERS = ("native", "labels", "unified", "placebo", "terrain", "landcover", "optical", "derived", "cems",
          "evidence", "arq", "bgq", "cems_eo", "observe", "cemsref")
# observe: the mainline observability layer (obsflood/measure/observe.py, label-free); cemsref: the candidate CEMS
# reference maps of the pilot tiles (obsflood/measure/references.py)
# Layers read on every training step are stored uncompressed (float SAR barely compresses and zlib decoding would
# limit GPU throughput); small categorical layers are compressed. derived and evidence are compressed too: the
# mainline builds them for every confirmation tile (stage fresh), mostly categorical or empty planes (no S2), about
# half and a tenth of their uncompressed size. Reading does not depend on it (np.load reads both), so layers written
# before stay valid.
COMPRESSED = ("labels", "landcover", "cems", "cems_eo", "observe", "cemsref", "derived", "evidence")
ARCHIVE_DB_RANGE = (-30.0, 5.0)        # uint8 codes 0..254 span this dB range linearly; 255 = nodata
MEASURE_LAYERS = ("labels", "cems", "cems_eo", "cemsref")   # layers the measurement seal keeps unread
MEASURE_SEAL_FILE = "measurement_seal.json"                 # <corpus_root>/access/<this>: the seal's scope record
MEASURE_REFUSAL = ("a tile of the measurement seal: its labels and CEMS reference layers stay unread until the "
                   "registered read (obsflood.r12.confirm)")
MEASURE_PROTECTED_REFUSAL = ("a confirmation tile of the measurement seal (a computed candidate, or one its exclusion "
                             "rule left out of the scope record): its labels and CEMS reference layers are never "
                             "read or decoded outside the registered read, which covers the record's tiles only")


SEAL_ROLE = "SEAL"            # the reporting role of a measurement-seal tile (frozen role DEV): counted, never named


def measure_sealed_tiles(corpus_root: str | Path | None, ctx: Any = None) -> frozenset:
    """The tiles of the measurement seal for reporting: those of its scope record (<corpus_root>/access/
    measurement_seal.json, corpus_root default ctx.corpus_root; a malformed record raises, fail closed) with the
    tiles its exclusion rule left out (measure_left_out; ctx's freeze, else the corpus's own) and, with
    `ctx` (its freeze and the measure.seal settings of its config), the computed confirmation set under either unit
    (computed_seal_tiles: the tiles a record will hold, already sealed for reporting, as seal.scope_tiles treats
    them). The computed set counts while a record exists too: after a change of measure.seal it holds the tiles of
    the record that will replace it. A measure.seal that cannot be read raises ConfigError, with or without a record
    (fail closed: the record alone would name the computed tiles outside it)."""
    root = corpus_root if corpus_root is not None else getattr(ctx, "corpus_root", None)
    record: frozenset = frozenset()
    if root is not None:
        from .freeze import load_measure_seal
        scope = load_measure_seal(root)
        if scope is not None:
            freeze = None
            if ctx is not None and scope.excluded is not None:
                try:
                    freeze = ctx.freeze
                except Exception:  # noqa: BLE001 - measure_left_out loads the corpus's own (or fails closed)
                    freeze = None
            record = frozenset(scope.tiles) | measure_left_out(root, scope, freeze)
    if ctx is None:
        return record
    return record | computed_seal_tiles(ctx)


def computed_seal_tiles(ctx: Any) -> frozenset:
    """The confirmation tiles of measure.seal computed from ctx's freeze under both units (the 'event' set holds the
    'cluster' one; obsflood.measure.scope.confirmation_sets), with those of the seal defaults: protected_candidates,
    the tiles the guard protects at all times and the scope record will list, whichever unit it is written with.
    Empty when ctx has no freeze. Ids for redaction only: never written or logged."""
    try:
        freeze = ctx.freeze
    except Exception:  # noqa: BLE001 - no frozen split (nothing is sealed yet)
        return frozenset()
    return protected_candidates(freeze, getattr(ctx, "cfg", None) or {})   # a bad measure.seal raises ConfigError


def reporting_roles(roles: Mapping[str, str] | None, corpus_root: str | Path | None, ctx: Any = None,
                    extra: Iterable[str] = ()) -> dict[str, str]:
    """`roles` (tile -> frozen role) for console lines and error files: the tiles of the measurement seal are
    reported as SEAL_ROLE (a role outside schema.ROLES, so every 'is_sealed_role' check counts them as sealed and
    never names them): those of the scope record and, with `ctx`, the computed confirmation set
    (measure_sealed_tiles), and the tiles of `extra` (a caller's own sealed set). Without either: `roles` unchanged.
    A malformed record raises (fail closed)."""
    out = dict(roles or {})
    for tile in measure_sealed_tiles(corpus_root, ctx) | frozenset(extra or ()):
        out[tile] = SEAL_ROLE
    return out


def quantise_db(db: np.ndarray) -> np.ndarray:
    lo, hi = ARCHIVE_DB_RANGE
    db = np.asarray(db, np.float32)
    finite = np.isfinite(db)
    q = np.round((np.where(finite, db, lo) - lo) * (254.0 / (hi - lo)))
    out = np.clip(q, 0, 254).astype(np.uint8)
    out[~finite] = 255
    return out


def dequantise_db(q: np.ndarray) -> np.ndarray:
    lo, hi = ARCHIVE_DB_RANGE
    db = q.astype(np.float32) * ((hi - lo) / 254.0) + lo
    db[q == 255] = np.nan
    return db


class SealedAccessError(PermissionError):
    """A label read or write the frozen roles do not allow (T1, T2 and QUARANTINE labels stay unread)."""


# ------------------------------------------------------------------ the measurement seal (scope record and session)
_PROTECTED: dict[tuple, frozenset] = {}
_FREEZES: dict[tuple, Any] = {}
_PROTECTED_LOCK = threading.Lock()


def _seal_settings_of(cfg: Mapping | None) -> list[dict]:
    """measure.seal of the seal defaults and, when given, of `cfg` (a bad measure.seal raises ConfigError)."""
    from .measure.scope import seal_settings
    out = [seal_settings({})]
    if cfg:
        mine = seal_settings(cfg)
        if (mine["folds"], mine["datasets"]) != (out[0]["folds"], out[0]["datasets"]):
            out.append(mine)
    return out


def protected_candidates(freeze, cfg: Mapping | None = None) -> frozenset:
    """The computed confirmation candidates the measurement seal protects at all times, with or without a scope
    record (no label or CEMS layer of the new events is read or decoded before the registered read): the event- and
    the cluster-rule confirmation sets (obsflood.measure.scope.confirmation_sets: the frozen split and manifest only,
    label-free) under the seal defaults (measure.scope.SEAL_DEFAULTS, those of configs/mainline.yaml: a guard built
    without a config protects them) and under measure.seal of `cfg`. Empty for a freeze without a split (a stand-in).
    A measure.seal that cannot be read raises ConfigError (fail closed). Cached per freeze and settings. Ids: never
    printed."""
    if freeze is None or not hasattr(freeze, "partition"):
        return frozenset()
    from .measure.scope import confirmation_sets
    fid = str(getattr(freeze, "freeze_id", "") or "")
    out: set = set()
    for settings in _seal_settings_of(cfg):
        key = (fid, tuple(settings["folds"]), tuple(settings["datasets"]))
        with _PROTECTED_LOCK:
            hit = _PROTECTED.get(key) if fid else None
        if hit is None:
            try:
                sets = confirmation_sets(freeze, settings)
            except AttributeError:                # a stand-in freeze without a split (tests): nothing computed
                return frozenset()
            hit = frozenset(sets["event"]) | frozenset(sets["cluster"])
            if fid:
                with _PROTECTED_LOCK:
                    _PROTECTED[key] = hit
        out |= hit
    return frozenset(out)


def _current_freeze(corpus_root: str | Path):
    """The corpus's current frozen manifest (cached per corpus and freeze id); None when nothing is frozen yet. A
    frozen manifest that cannot be read raises ScopeError (fail closed)."""
    from .freeze import current_id, load_freeze
    try:
        fid = current_id(corpus_root)
    except OSError:
        fid = None
    if not fid:
        return None
    key = (_root_key(corpus_root), fid)
    with _PROTECTED_LOCK:
        if key in _FREEZES:
            return _FREEZES[key]
    try:
        freeze = load_freeze(corpus_root, fid)
    except Exception as error:  # noqa: BLE001 - FreezeError and unreadable files: fail closed
        from .measure.seal import ScopeError
        raise ScopeError(f"the frozen manifest cannot be read ({type(error).__name__}): the measurement seal's "
                         "protected tiles are unknown, every label and CEMS reference access is refused (fail "
                         "closed)") from None
    with _PROTECTED_LOCK:
        _FREEZES[key] = freeze
    return freeze


def corpus_candidates(corpus_root: str | Path, cfg: Mapping | None = None) -> frozenset:
    """protected_candidates of the corpus's current frozen manifest (a store without a guard); empty when nothing is
    frozen yet."""
    freeze = _current_freeze(corpus_root)
    return frozenset() if freeze is None else protected_candidates(freeze, cfg)


_LEFT_OUT: dict[tuple, frozenset] = {}
_LEFT_OUT_LOCK = threading.Lock()


def measure_left_out(corpus_root: str | Path | None, scope, freeze=None) -> frozenset:
    """The tiles the exclusion rule of `scope` (a loaded scope record, obsflood.measure.seal.Scope) left out
    (obsflood.measure.seal.left_out_tiles: the computed confirmation candidates under the record's unit, folds and
    datasets minus its tiles; the frozen manifest only, label-free), from `freeze`, else from the corpus's current
    frozen manifest; empty without a rule. Cached per record and freeze. A rule whose left-out tiles cannot be
    computed (no frozen manifest) raises ScopeError: fail closed. Ids: never printed."""
    if scope is None or getattr(scope, "excluded", None) is None:
        return frozenset()
    from .measure.seal import ScopeError, exclusion_rule, left_out_tiles
    if freeze is None and corpus_root is not None:
        freeze = _current_freeze(corpus_root)
    if freeze is None:
        raise ScopeError("the scope record's exclusion rule left tiles out that cannot be computed without the "
                         "frozen manifest: every label and CEMS reference access is refused (fail closed)")
    fid = str(getattr(freeze, "freeze_id", "") or "")
    key = (fid, scope.sha256, exclusion_rule(scope.excluded), scope.unit, tuple(scope.folds), tuple(scope.datasets))
    with _LEFT_OUT_LOCK:
        if fid and key in _LEFT_OUT:
            return _LEFT_OUT[key]
    out = left_out_tiles(freeze, scope)                                  # raises ScopeError: fail closed
    if fid:
        with _LEFT_OUT_LOCK:
            _LEFT_OUT[key] = out
    return out


class _ScopeWatch:
    """The sealed tiles of one measurement scope record file and the tiles its exclusion rule left out
    (measure_left_out, from `freeze`, else the frozen manifest of `corpus_root`, default the record's corpus),
    reloaded whenever the file changes (size, mtime, inode). No file: nothing sealed. A malformed record, or left-out
    tiles that cannot be computed, raise on every call until it is fixed (fail closed)."""

    def __init__(self, path: str | Path, corpus_root: str | Path | None = None, freeze=None):
        self.path = Path(path)
        self.corpus_root = Path(corpus_root) if corpus_root is not None else self.path.parent.parent
        self.freeze = freeze
        self._key: tuple | None = None
        self._tiles: frozenset = frozenset()
        self._left: frozenset = frozenset()
        self._lock = threading.Lock()

    def state(self) -> tuple[frozenset, frozenset]:
        """(the record's tiles, the tiles its exclusion rule left out) as the file is now."""
        try:
            st = os.stat(self.path)
            key: tuple | None = (st.st_mtime_ns, st.st_size, st.st_ino)
        except FileNotFoundError:
            key = None
        with self._lock:
            if key != self._key:
                if key is None:
                    tiles, left = frozenset(), frozenset()
                else:
                    from .freeze import load_measure_seal
                    scope = load_measure_seal(path=self.path)               # raises on a malformed record
                    tiles = frozenset(scope.tiles) if scope is not None else frozenset()
                    left = measure_left_out(self.corpus_root, scope, self.freeze)   # raises: fail closed
                self._key, self._tiles, self._left = key, tiles, left
            return self._tiles, self._left

    def tiles(self) -> frozenset:
        return self.state()[0]

    def left_out(self) -> frozenset:
        return self.state()[1]


_SESSIONS: dict[str, Any] = {}
_SESSIONS_LOCK = threading.Lock()


def _root_key(corpus_root: str | Path) -> str:
    return str(Path(corpus_root).expanduser().resolve())


@contextlib.contextmanager
def measurement_session(corpus_root: str | Path, session) -> Iterator[Any]:
    """Open `session` (obsflood.measure.seal.MeasurementSession: session_id, covers(tile), registration_sha256) for
    every store of `corpus_root` in this process for the duration of the block, so code that builds its own store
    (labels.cems, references) can write and read the CEMS layers of the tiles the session covers. One session per
    corpus at a time; the block's end closes it whatever happens."""
    if not str(getattr(session, "registration_sha256", "") or ""):
        raise SealedAccessError("a measurement session needs a verified registration")
    key = _root_key(corpus_root)
    with _SESSIONS_LOCK:
        if key in _SESSIONS:
            raise SealedAccessError("a measurement session is already open for this corpus")
        _SESSIONS[key] = session
    try:
        yield session
    finally:
        with _SESSIONS_LOCK:
            if _SESSIONS.get(key) is session:
                del _SESSIONS[key]


def active_measurement_session(corpus_root: str | Path | None):
    """The measurement session open for `corpus_root` in this process (measurement_session), else None."""
    if corpus_root is None:
        return None
    with _SESSIONS_LOCK:
        return _SESSIONS.get(_root_key(corpus_root))


def _covering(session, tile: str):
    """`session` when it is a verified measurement session that covers `tile`, else None."""
    if session is None or not str(getattr(session, "registration_sha256", "") or ""):
        return None
    try:
        return session if session.covers(tile) else None
    except Exception:  # noqa: BLE001 - a broken session covers nothing
        return None


def _log_measure_access(access_log: Path | None, tile: str, role: str | None, layer: str, purpose: str,
                        session) -> None:
    if access_log is None:
        return
    from .io import append_jsonl, now_iso
    append_jsonl(access_log, {"time": now_iso(), "tile": tile, "role": role, "layer": layer, "purpose": purpose,
                              "session": getattr(session, "session_id", None),
                              "registration_sha256": getattr(session, "registration_sha256", None)})


class TileStore:
    def __init__(self, corpus_root: str | Path, guard=None, *, cfg: Mapping | None = None):
        self.root = Path(corpus_root)
        self.tiles_root = self.root / "tiles"
        self.guard = guard
        self.cfg = cfg                         # measure.seal of a store without a guard (protected candidates)
        self._seal_watch: _ScopeWatch | None = None

    def tile_dir(self, tile: str) -> Path:
        dataset, key = tile.split("/", 1)
        return self.tiles_root / dataset / key

    def path(self, tile: str, layer: str) -> Path:
        if layer not in LAYERS:
            raise ValueError(f"unknown layer {layer!r}")
        return self.tile_dir(tile) / f"{layer}.npz"

    def has(self, tile: str, layer: str) -> bool:
        return self.path(tile, layer).is_file()

    def layers(self, tile: str) -> list[str]:
        return [layer for layer in LAYERS if self.has(tile, layer)]

    def write(self, tile: str, layer: str, arrays: Mapping[str, np.ndarray], meta: Mapping | None = None, *,
              purpose: str = "build") -> Path:
        if layer == "labels":
            self._guard().check(tile, f"write:{purpose}")
        elif layer in MEASURE_LAYERS:
            self._measure_check(tile, layer, f"write:{purpose}")
        meta = dict(meta or {})
        if layer != "native" and "grid" not in meta and self.has(tile, "native"):
            meta["grid"] = self.grid(tile).to_dict()
        return save_npz(self.path(tile, layer), arrays, meta=meta, compress=layer in COMPRESSED)

    def read(self, tile: str, layer: str, keys: Sequence[str] | None = None, *, purpose: str = "read") -> dict:
        if layer == "labels":
            self._guard().check(tile, purpose)
        elif layer in MEASURE_LAYERS:
            self._measure_check(tile, layer, purpose)
        path = self.path(tile, layer)
        if not path.is_file():
            raise FileNotFoundError(f"{tile}: layer {layer!r} not built ({path})")
        return load_npz(path, keys)

    def grid(self, tile: str) -> Grid:
        meta = load_npz(self.path(tile, "native"), keys=[])["meta"]
        return Grid.from_dict(meta["grid"])

    def tiles_with(self, layer: str, tiles: Iterable[str]) -> list[str]:
        return [t for t in tiles if self.has(t, layer)]

    def _guard(self):
        if self.guard is None:
            raise SealedAccessError("label access needs a LabelGuard built from the frozen manifest "
                                    "(obsflood.store.LabelGuard.from_freeze)")
        return self.guard

    def _measure_check(self, tile: str, layer: str, purpose: str) -> None:
        """The measurement seal for a CEMS reference layer: the guard decides; without one, the corpus's scope record,
        the process's open measurement session and the protected candidates of the corpus's current frozen manifest
        (corpus_candidates; with the tiles the record's exclusion rule left out: refused always) do."""
        if self.guard is not None and hasattr(self.guard, "check_measure"):
            self.guard.check_measure(tile, layer, purpose)
            return
        if self._seal_watch is None:
            self._seal_watch = _ScopeWatch(self.root / "access" / MEASURE_SEAL_FILE, self.root)
        sealed, left = self._seal_watch.state()
        if tile not in sealed:
            if tile in left or tile in corpus_candidates(self.root, self.cfg):
                raise SealedAccessError(f"{MEASURE_PROTECTED_REFUSAL} ({purpose})")
            return
        session = _covering(active_measurement_session(self.root), tile)
        if session is None:
            raise SealedAccessError(f"{MEASURE_REFUSAL} ({purpose})")
        _log_measure_access(self.root / "access" / "label_reads.jsonl", tile, "DEV", layer, purpose, session)


class LabelGuard:
    """Decides every label read and write from the frozen roles.

    DEV, COMPARE and XSENSOR labels may be read. T1, T2 and QUARANTINE labels are refused, except T1/T2 inside a
    sealed session (roles, covers(tile); the round-2 SealedSession of legacy/round4/obsflood/seal/final.py), which logs
    each read to corpus_root/access/label_reads.jsonl. Readers call
    `check` before decoding a label field, so a sealed label is never decoded. Tiles of the round-3 reserve
    (obsflood/reserve.py, an active corpus_root/access/reserve_round3.json) and of its buffer are refused whatever
    their role.

    The measurement seal (module docstring): the tiles of the scope records of `measure_records` (obsflood/measure/
    seal.py; reloaded whenever the file changes, a malformed one raises) and of `measure_sealed` (a fixed set) are
    refused for 'labels' (check) and the CEMS reference layers (check_measure) unless `measure_session` (or the
    measurement session open for `corpus_root` in this process, store.measurement_session) covers them; covered
    accesses are appended to the access log with the session and the registration sha256. The computed confirmation
    candidates (`measure_protected`: protected_candidates of the freeze and config; from_freeze computes them) and the
    tiles the records' exclusion rules left out (measure_left_out, from `freeze`, else the frozen manifest of
    `corpus_root`; `measure_left_out` a fixed set) are refused for both always, outside the records: no session covers
    them. Fail closed: what cannot be computed raises."""

    def __init__(self, roles: Mapping[str, str], *, access_log: Path | None = None, session=None,
                 reserved: frozenset | set = frozenset(), measure_sealed: Iterable[str] = frozenset(),
                 measure_session=None, measure_records: Sequence[str | Path] = (),
                 corpus_root: str | Path | None = None, measure_left_out: Iterable[str] = frozenset(),
                 measure_protected: Iterable[str] = frozenset(), freeze=None):
        self.roles = dict(roles)
        self.access_log = access_log
        self.session = session
        self.reserved = frozenset(reserved)
        self.measure_session = measure_session
        self.corpus_root = Path(corpus_root) if corpus_root is not None else None
        self._measure_fixed = frozenset(str(t) for t in (measure_sealed or ()))
        self._always_fixed = frozenset(str(t) for t in (measure_left_out or ())) | \
            frozenset(str(t) for t in (measure_protected or ()))
        self._measure_watches = [_ScopeWatch(p, self.corpus_root, freeze)
                                 for p in dict.fromkeys(Path(p) for p in measure_records)]
        # the corpus's own scope record and access log: a covered access of one of its tiles is always logged there
        # too, whatever access folder this guard logs to (another access folder never hides a read of the real seal)
        self._own_watch: _ScopeWatch | None = None
        self._own_log: Path | None = None
        if self.corpus_root is not None:
            own = self.corpus_root / "access" / MEASURE_SEAL_FILE
            self._own_watch = next((w for w in self._measure_watches if w.path == own), None)
            self._own_log = self.corpus_root / "access" / "label_reads.jsonl"

    @classmethod
    def from_freeze(cls, corpus_root: str | Path, freeze=None, *, session=None, measure_session=None,
                    access_root: str | Path | None = None, cfg: Mapping | None = None) -> "LabelGuard":
        """The guard of a corpus: roles and the round-3 reserve of the freeze, the measurement seal's scope record
        (freeze.measure_seal_path; absent: no record; malformed: raises here) and the protected confirmation
        candidates of the freeze under measure.seal (protected_candidates: the seal defaults and `cfg`'s).
        `access_root` (default <corpus_root>/access) holds the access log and a second scope record watched next to
        the corpus's own (the rehearsal of the sealed read on a temporary seal)."""
        from .freeze import load_freeze, measure_seal_path
        from .reserve import load_reserve
        freeze = freeze or load_freeze(corpus_root)
        reserved = getattr(freeze, "reserved", None)
        if reserved is None:                              # a freeze stand-in without the reserve: read it here
            reserve = load_reserve(corpus_root)
            reserved = reserve.tiles if reserve.active else frozenset()
        access = Path(access_root) if access_root is not None else Path(corpus_root) / "access"
        records = [measure_seal_path(corpus_root), access / MEASURE_SEAL_FILE]
        guard = cls(freeze.roles, access_log=access / "label_reads.jsonl", session=session, reserved=reserved,
                    measure_session=measure_session, measure_records=records, corpus_root=corpus_root,
                    measure_protected=protected_candidates(freeze, cfg), freeze=freeze)
        guard.measure_sealed                              # noqa: B018 - a malformed scope record fails here, closed
        return guard

    # -------------------------------------------------------------- the measurement seal
    @property
    def measure_record(self) -> frozenset:
        """The tiles of the scope records (and the fixed sealed set) as they are now: a session may cover them."""
        out = set(self._measure_fixed)
        for watch in self._measure_watches:
            out |= watch.tiles()
        return frozenset(out)

    @property
    def measure_always(self) -> frozenset:
        """The protected tiles outside the records (computed candidates, tiles left out): refused always."""
        out = set(self._always_fixed)
        for watch in self._measure_watches:
            out |= watch.left_out()
        return frozenset(out - self.measure_record)

    @property
    def measure_sealed(self) -> frozenset:
        """Every protected tile of the measurement seal (measure_record and measure_always)."""
        return self.measure_record | self.measure_always

    def _measure_of(self, tile: str) -> str | None:
        """'record' (a session may cover it), 'always' (refused always) or None (not protected)."""
        states = [w.state() for w in self._measure_watches]
        if tile in self._measure_fixed or any(tile in t for t, _ in states):
            return "record"
        if tile in self._always_fixed or any(tile in left for _, left in states):
            return "always"
        return None

    def is_measure_sealed(self, tile: str) -> bool:
        return self._measure_of(tile) is not None

    def is_measure_always(self, tile: str) -> bool:
        return self._measure_of(tile) == "always"

    def measure_covering(self, tile: str):
        """The verified measurement session that covers `tile` (this guard's, else the one open for its corpus),
        else None; never one for a protected tile outside the records."""
        if self._measure_of(tile) != "record":
            return None
        return _covering(self.measure_session or active_measurement_session(self.corpus_root), tile)

    def _refusal(self, tile: str, purpose: str) -> SealedAccessError:
        text = MEASURE_REFUSAL if self._measure_of(tile) == "record" else MEASURE_PROTECTED_REFUSAL
        return SealedAccessError(f"{text} ({purpose})")

    def check_measure(self, tile: str, layer: str, purpose: str = "read") -> None:
        """A CEMS reference layer (or labels) of `tile`: refused when the tile is protected and no verified session
        covers it (a protected tile outside the records: refused always); a covered access is logged. Other tiles
        pass (their CEMS layers are not guarded)."""
        if not self.is_measure_sealed(tile):
            return
        session = self.measure_covering(tile)
        if session is None:
            raise self._refusal(tile, purpose)
        self._log_measure(tile, self.roles.get(tile), layer, purpose, session)

    def _log_measure(self, tile: str, role: str | None, layer: str, purpose: str, session) -> None:
        """A covered access: to this guard's access log and, for a tile of the corpus's own scope record, to
        <corpus_root>/access/label_reads.jsonl as well (when that is another file)."""
        _log_measure_access(self.access_log, tile, role, layer, purpose, session)
        own = self._own_log
        if own is None or self._own_watch is None or tile not in self._own_watch.tiles():
            return
        if self.access_log is not None and Path(self.access_log).resolve() == own.resolve():
            return
        _log_measure_access(own, tile, role, layer, purpose, session)

    # -------------------------------------------------------------- labels
    def allowed(self, tile: str) -> bool:
        from .schema import LABEL_READABLE_ROLES
        if tile in self.reserved:
            return False
        if self.is_measure_sealed(tile) and self.measure_covering(tile) is None:
            return False
        role = self.roles.get(tile)
        if role in LABEL_READABLE_ROLES:
            return True
        return bool(self.session is not None and role in self.session.roles and self.session.covers(tile))

    def check(self, tile: str, purpose: str = "read") -> None:
        role = self.roles.get(tile)
        if role is None:
            raise SealedAccessError(f"{tile}: not in the frozen manifest; its labels may not be read")
        if tile in self.reserved:
            raise SealedAccessError(f"{tile}: reserved for the round-3 confirmation set; labels stay unread ({purpose})")
        measure = self.is_measure_sealed(tile)
        if measure and self.measure_covering(tile) is None:
            raise self._refusal(tile, purpose)
        if not self.allowed(tile):
            raise SealedAccessError(f"{tile}: role {role}; labels stay sealed ({purpose})")
        if role in ("T1", "T2") and self.access_log is not None:
            from .io import append_jsonl, now_iso
            append_jsonl(self.access_log, {"time": now_iso(), "tile": tile, "role": role, "purpose": purpose,
                                           "session": getattr(self.session, "session_id", None)})
        elif measure:
            self._log_measure(tile, role, "labels", purpose, self.measure_covering(tile))


def tiles_by_dataset(tiles: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for t in tiles:
        out.setdefault(dataset_of(t), []).append(t)
    return out
