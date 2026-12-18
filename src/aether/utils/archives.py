"""Read portable AEG payloads without applying archive permissions or links."""

from __future__ import annotations

import shutil
import stat
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import BinaryIO

_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³"
}


def _checked_target(root: Path, name: str, directory: bool) -> Path:
    parts = name.replace("\\", "/").split("/")
    if parts[0] == "" or any(
        part == ".."
        or ":" in part
        or part.partition(".")[0].rstrip().upper() in _DEVICE_NAMES
        or (part not in {"", "."} and part.endswith((" ", ".")))
        for part in parts
    ):
        raise ValueError(f"unsafe archive member path: {name!r}")
    target = root.joinpath(*parts)
    if target == root and not directory:
        raise ValueError(f"unsafe archive member path: {name!r}")
    # Reject links already present in a reused destination, including junctions.
    for path in (target, *target.parents):
        try:
            info = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            ):
                raise ValueError(f"unsafe archive member link: {name!r}")
        if path == root:
            break
    return target


def _copy_payload(source: BinaryIO, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    # Replace the directory entry rather than writing through an existing hard link.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            temporary = Path(output.name)
            shutil.copyfileobj(source, output)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_payloads(archive: tarfile.TarFile | zipfile.ZipFile, destination: Path) -> None:
    """Validate every entry before streaming regular files into the destination."""
    root = destination.absolute()
    entries: list[tuple[Path, tarfile.TarInfo | zipfile.ZipInfo, bool]] = []
    if isinstance(archive, tarfile.TarFile):
        for member in archive.getmembers():
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unsafe archive member type: {member.name!r}")
            target = _checked_target(root, member.name, member.isdir())
            entries.append((target, member, member.isdir()))
    else:
        for info in archive.infolist():
            kind = stat.S_IFMT(info.external_attr >> 16)
            if kind and kind != (stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
                raise ValueError(f"unsafe archive member type: {info.filename!r}")
            target = _checked_target(root, info.filename, info.is_dir())
            entries.append((target, info, info.is_dir()))

    for path, entry, is_directory in entries:
        if is_directory:
            path.mkdir(parents=True, exist_ok=True)
        elif isinstance(archive, zipfile.ZipFile) and isinstance(entry, zipfile.ZipInfo):
            with archive.open(entry) as stream:
                _copy_payload(stream, path)
        elif isinstance(archive, tarfile.TarFile) and isinstance(entry, tarfile.TarInfo):
            payload = archive.extractfile(entry)
            if payload is None:
                raise ValueError(f"missing archive payload: {entry.name!r}")
            with payload:
                _copy_payload(payload, path)
