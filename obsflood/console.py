"""Console output: one logging setup, progress bars that redraw in place, stage headers and tables.

Rules every command follows (tests/test_core.py checks the bars and the warnings):
- every loop with a known length shows one tqdm bar that redraws in place; messages printed while a bar is live go
  through tqdm.write (the logging handler below does this), so a bar is never broken into one line per update;
- the bar width is fixed from the real terminal (also when stdout is piped through tee) and kept one column short,
  so a redraw never wraps;
- nested loops use position=0 for the outer bar and leave=False for the inner one;
- without a controlling terminal (cron), or when the bars' stream is a regular file (nohup, '> run.out 2>&1'), bars
  redraw at most every 30 s in plain ASCII so log files stay small;
- only the main process draws bars (data-loader workers and fetch threads never do);
- Python warnings (numpy, scikit-learn, torch, rasterio) are logged as WARNING lines of 'obsflood.warnings', so they
  reach the console above the bars and every log file;
- a WARNING or ERROR line that repeats (same text up to its numbers) is shown REPEAT_LIMIT times per stage on the
  console, then counted; the stage's end (and the command's) prints how many more there were. Log files keep every
  line.
OBSFLOOD_PROGRESS=off disables bars, =plain forces the non-terminal behaviour.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import stat
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from tqdm import tqdm

_LOGGER_NAME = "obsflood"
_CONFIGURED: dict[str, Any] = {"done": False, "file": None, "console": None}
REPEAT_LIMIT = 5
_NUMBERS = re.compile(r"\d+")
_START = time.monotonic()


def _terminal_columns() -> int | None:
    for fd in (2, 1, 0):
        try:
            return os.get_terminal_size(fd).columns
        except OSError:
            continue
    try:
        with open("/dev/tty") as tty:
            return os.get_terminal_size(tty.fileno()).columns
    except OSError:
        return None


def _has_terminal() -> bool:
    return _terminal_columns() is not None


def _is_regular_file(stream) -> bool:
    """Whether a stream writes to a regular file (a redirect such as nohup's): bars there use the plain mode even
    when the process still has a controlling terminal."""
    try:
        return stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
    except (OSError, ValueError, AttributeError):        # StringIO and the like (io.UnsupportedOperation)
        return False


def bar_settings(stream=None) -> dict:
    """tqdm keyword arguments for the current console and the bar's stream (default sys.stderr)."""
    mode = os.environ.get("OBSFLOOD_PROGRESS", "auto").lower()
    if mode == "off":
        return {"disable": True}
    stream = sys.stderr if stream is None else stream
    columns = None if mode == "plain" or _is_regular_file(stream) else _terminal_columns()
    if columns is None:
        return {"ncols": 100, "mininterval": 30.0, "maxinterval": 120.0, "ascii": True, "file": stream}
    return {"ncols": max(60, min(columns, 200)) - 1, "mininterval": 0.5, "maxinterval": 10.0, "file": stream}


def progress(iterable: Iterable | None = None, *, total: int | None = None, desc: str = "", unit: str = "it",
             leave: bool = True, position: int | None = None, disable: bool = False, **kwargs) -> tqdm:
    """A progress bar that redraws in place (see the module rules)."""
    settings = bar_settings(kwargs.get("file"))
    if disable:
        settings["disable"] = True
    settings.update(kwargs)
    return tqdm(iterable, total=total, desc=desc, unit=unit, leave=leave, position=position,
                dynamic_ncols=False, smoothing=0.1, **settings)


class _TqdmHandler(logging.Handler):
    """Writes log records above live bars (tqdm.write), never through them; repeated WARNING/ERROR lines are shown
    REPEAT_LIMIT times, then counted (flush_repeats prints the counts)."""

    def __init__(self, stream=None):
        super().__init__()
        self.stream = stream
        self.repeats: dict[str, list] = {}           # shape -> [count, first message, level name]

    def _write(self, line: str) -> None:
        tqdm.write(line, file=self.stream or sys.stdout)
        (self.stream or sys.stdout).flush()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
            if record.levelno >= logging.WARNING:
                message = record.getMessage()
                key = f"{record.levelno}:{_NUMBERS.sub('#', message)[:400]}"
                entry = self.repeats.setdefault(key, [0, message, record.levelname])
                entry[0] += 1
                if entry[0] > REPEAT_LIMIT + 1:
                    return
                if entry[0] == REPEAT_LIMIT + 1:
                    line = self.format(logging.makeLogRecord({
                        "name": record.name, "levelno": record.levelno, "levelname": record.levelname,
                        "created": record.created, "msg": f"... more lines like the one above follow; they are "
                                                          f"counted here, the log and error files keep them"}))
            self._write(line)
        except Exception:  # noqa: BLE001 - logging must never raise
            self.handleError(record)

    def flush_repeats(self) -> None:
        """One line per repeated shape with the number of lines not shown; then the counts start again."""
        for count, message, level in self.repeats.values():
            if count > REPEAT_LIMIT:
                text = message if len(message) <= 160 else message[:159] + "~"
                self._write(self.format(logging.makeLogRecord({
                    "name": _LOGGER_NAME, "levelno": logging.WARNING, "levelname": "WARNING",
                    "msg": f"{count - REPEAT_LIMIT} more {level} line(s) like: {text}"})))
        self.repeats.clear()


def flush_repeats() -> None:
    """Print the counts of repeated console lines not shown (stage() ends and the CLI's exit call it)."""
    handler = _CONFIGURED.get("console")
    if handler is not None:
        try:
            handler.flush_repeats()
        except Exception:  # noqa: BLE001 - logging must never raise
            pass


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        elapsed = time.monotonic() - _START
        level = "" if record.levelno == logging.INFO else f"{record.levelname} "
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        return f"[obsflood {stamp} +{human_time(elapsed)}] {level}{record.getMessage()}"


def _showwarning(message, category, filename, lineno, file=None, line=None) -> None:
    """warnings.showwarning of a configured process: a warning becomes one WARNING line of 'obsflood.warnings'
    (console above the bars, every log file); a warning written to an explicit file keeps the standard output."""
    if file is not None:
        try:
            file.write(warnings.formatwarning(message, category, filename, lineno, line))
        except OSError:
            pass
        return
    logging.getLogger(f"{_LOGGER_NAME}.warnings").warning(
        f"{getattr(category, '__name__', category)}: {message} ({filename}:{lineno})")


def _file_handler(log_file: str | Path) -> logging.FileHandler:
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(_Formatter())
    return handler


def setup(log_file: str | Path | None = None, *, level: str | int = "INFO") -> logging.Logger:
    """Configure the 'obsflood' logger once per process: console (through tqdm.write), Python warnings routed into
    it, and an optional log file (plain lines, no bars). Calling it again only adds or swaps the file."""
    logger = logging.getLogger(_LOGGER_NAME)
    if not _CONFIGURED["done"]:
        logger.setLevel(level)
        logger.propagate = False
        handler = _TqdmHandler(sys.stdout)
        handler.setFormatter(_Formatter())
        logger.addHandler(handler)
        _CONFIGURED["console"] = handler
        warnings.showwarning = _showwarning            # not logging.captureWarnings: 'py.warnings' has no handler
        _CONFIGURED["done"] = True
    if log_file is not None:
        if _CONFIGURED["file"] is not None:
            logger.removeHandler(_CONFIGURED["file"])
            _CONFIGURED["file"].close()
        handler = _file_handler(log_file)
        logger.addHandler(handler)
        _CONFIGURED["file"] = handler
    return logger


class _DropMessages(logging.Filter):
    """Drops records whose text is one of `messages` (lines the main process already printed)."""

    def __init__(self, messages: Iterable[str]):
        super().__init__()
        self.messages = frozenset(messages)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return record.getMessage() not in self.messages
        except Exception:  # noqa: BLE001 - logging must never raise
            return True


def quiet_worker(said: Iterable[str] = ()) -> None:
    """In a worker process: no progress bars, and only WARNING and above (setup lines such as 'loading the table'
    are printed once by the main process, not once per worker; workers report through their results). `said`:
    WARNING lines the main process printed while preparing the workers; a worker does not repeat them."""
    os.environ["OBSFLOOD_PROGRESS"] = "off"
    logger = setup()
    logger.setLevel(logging.WARNING)
    said = [str(m) for m in said]
    if said:
        for handler in logger.handlers:
            handler.addFilter(_DropMessages(said))


@contextlib.contextmanager
def collect_warnings() -> Iterator[list[str]]:
    """The texts of the WARNING (and higher) lines logged inside the block (they are printed as usual)."""
    lines: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                lines.append(record.getMessage())
            except Exception:  # noqa: BLE001 - logging must never raise
                pass

    handler = _Collect(logging.WARNING)
    logger = setup()
    logger.addHandler(handler)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)


def current_log_file() -> Path | None:
    """The log file of setup() (None without one)."""
    handler = _CONFIGURED["file"]
    return Path(handler.baseFilename) if handler is not None else None


def add_log_file(path: str | Path) -> logging.Handler:
    """One more plain log file of the 'obsflood' logger next to setup()'s (e.g. a run's own log while a --log-file
    is set); remove it with remove_log_file()."""
    logger = setup()
    handler = _file_handler(path)
    logger.addHandler(handler)
    return handler


def remove_log_file(handler: logging.Handler | None) -> None:
    if handler is None:
        return
    logging.getLogger(_LOGGER_NAME).removeHandler(handler)
    handler.close()


def get_logger(name: str = "") -> logging.Logger:
    """A child of the 'obsflood' logger (configured on first use)."""
    if not _CONFIGURED["done"]:
        setup()
    return logging.getLogger(f"{_LOGGER_NAME}.{name}" if name else _LOGGER_NAME)


@contextlib.contextmanager
def stage(name: str, logger: logging.Logger | None = None) -> Iterator[dict]:
    """'==> name' on entry, '<== name done in 1m02s' (or FAILED) on exit; yields a dict for a closing note."""
    log = logger or get_logger()
    log.info(f"==> {name}")
    started = time.monotonic()
    note: dict = {}
    try:
        yield note
    except BaseException:
        flush_repeats()
        log.error(f"<== {name} FAILED after {human_time(time.monotonic() - started)}")
        raise
    flush_repeats()
    extra = f" | {note['summary']}" if note.get("summary") else ""
    log.info(f"<== {name} done in {human_time(time.monotonic() - started)}{extra}")


def banner(title: str, items: Mapping[str, Any], logger: logging.Logger | None = None) -> None:
    """A titled key/value block at the start of every command (paths, config, device, freeze)."""
    log = logger or get_logger()
    width = max([len(k) for k in items] + [4])
    log.info("=" * 78)
    log.info(title)
    for key, value in items.items():
        log.info(f"  {key:<{width}} : {value}")
    log.info("=" * 78)


def format_table(rows: Sequence[Mapping], columns: Sequence[str] | None = None, *, floatfmt: str = ".3f",
                 max_width: int = 40) -> str:
    """A plain-text table for the console (logs and reports keep the CSV)."""
    if not rows:
        return "(no rows)"
    columns = list(columns or rows[0].keys())

    def cell(value: Any) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return format(value, floatfmt) if value == value else "nan"
        text = str(value)
        return text if len(text) <= max_width else text[: max_width - 1] + "~"

    table = [[cell(r.get(c)) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in table)) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.rjust(w) if _numeric(v) else v.ljust(w) for v, w in zip(row, widths)) for row in table]
    return "\n".join(lines)


def _numeric(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def log_table(title: str, rows: Sequence[Mapping], columns: Sequence[str] | None = None,
              logger: logging.Logger | None = None, **kwargs) -> None:
    log = logger or get_logger()
    log.info(title)
    for line in format_table(rows, columns, **kwargs).splitlines():
        log.info("  " + line)


def human_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def human_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            return f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
        size /= 1024
    return f"{size:.1f}TB"
