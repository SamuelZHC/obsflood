"""Make a deterministic ZIP with only the files in the data manifest."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo

root = Path("ObsFlood_Sampling_Data")
manifest = root / "SHA256SUMS"
names = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
with ZipFile(root.with_suffix(".zip"), "w") as archive:
    for name in sorted(names | {"SHA256SUMS"}):
        path = root / name
        assert path.resolve().is_relative_to(root.resolve())
        info = ZipInfo(path.as_posix(), (2026, 12, 27, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        archive.writestr(info, path.read_bytes())
