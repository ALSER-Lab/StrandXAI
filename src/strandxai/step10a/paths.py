"""Location of CRyPTIC Release 3 v3.4.1 files on this cluster.

Large genomic files live under ``$WORK`` and are never committed. Every file
is addressed through this module so a path never appears inline in analysis
code, and so a missing download fails with a single clear message.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

ZENODO_RECORD = "22128395"
ZENODO_DOI = "10.5281/zenodo.22128395"
RELEASE_VERSION = "v3.4.1"
RELEASE_DATE = "2026-09-12"
RELEASE_LICENSE = "CC-BY-4.0"


def work_root() -> Path:
    work = os.environ.get("WORK")
    if not work:
        raise RuntimeError("$WORK is not set; refusing to guess a storage location")
    return Path(work) / "strandxai"


def search_dirs() -> list[Path]:
    """Directories searched for Release 3 files, in order."""
    root = work_root()
    return [root / "step10a" / "r3", root / "step09a" / "r3"]


def r3_file(name: str) -> Path:
    for d in search_dirs():
        p = d / name
        if p.exists() and p.stat().st_size > 0:
            return p
    raise FileNotFoundError(
        f"{name} not found under {[str(d) for d in search_dirs()]}. "
        f"Download it from Zenodo record {ZENODO_RECORD} into "
        f"{search_dirs()[0]} before running this step."
    )


def have(name: str) -> bool:
    try:
        r3_file(name)
    except FileNotFoundError:
        return False
    return True


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class FileRecord:
    name: str
    size_bytes: int
    sha256: str

    def as_dict(self) -> dict:
        return {"name": self.name, "size_bytes": self.size_bytes, "sha256": self.sha256}


def manifest(names: list[str]) -> list[FileRecord]:
    """SHA-256 manifest for the Release 3 files actually present."""
    out = []
    for n in sorted(names):
        if not have(n):
            continue
        p = r3_file(n)
        out.append(FileRecord(n, p.stat().st_size, sha256(p)))
    return out
