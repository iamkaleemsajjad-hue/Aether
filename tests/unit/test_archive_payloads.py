"""Exercise the Hub and AEG archive readers using in-memory packages."""

from __future__ import annotations

import io
import tarfile
import zipfile
from typing import TYPE_CHECKING

import pytest

from aether.core.aeg_format import _safe_extract_tar as unpack_aeg
from aether.core.exceptions import AEGFormatError, HubError
from aether.hub.client import _safe_extract_tar as unpack_hub
from aether.hub.client import _safe_extract_zip

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE]
)
def test_tar_rejects_special_files_before_any_writes(tmp_path: Path, kind: bytes) -> None:
    """Validate the complete member list before extracting regular files."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        archive.addfile(tarfile.TarInfo("ok.txt"))
        entry = tarfile.TarInfo("special")
        entry.type = kind
        archive.addfile(entry)
    data.seek(0)
    with tarfile.open(fileobj=data) as archive:
        with pytest.raises(AEGFormatError, match="unsafe archive member"):
            unpack_aeg(archive, tmp_path)
        with pytest.raises(HubError, match="unsafe archive member"):
            unpack_hub(archive, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["C:/weights", "dir\\..\\file", "weights:other", "NUL.txt"])
def test_zip_checks_portable_names(tmp_path: Path, name: str) -> None:
    """Use the same name restrictions on all hosts."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(name, b"payload")
    with zipfile.ZipFile(data) as archive, pytest.raises(HubError, match="unsafe archive member"):
        _safe_extract_zip(archive, tmp_path)
    assert not list(tmp_path.iterdir())


def test_package_roundtrip_and_replacement(tmp_path: Path) -> None:
    """Both formats preserve nested payload bytes and support repeat downloads."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        directory = tarfile.TarInfo("model")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        info = tarfile.TarInfo("model/weights")
        info.size = 3
        archive.addfile(info, io.BytesIO(b"one"))
    data.seek(0)
    with tarfile.open(fileobj=data) as archive:
        unpack_aeg(archive, tmp_path)
    weights = tmp_path / "model" / "weights"
    assert weights.read_bytes() == b"one"
    alias = tmp_path / "original"
    alias.hardlink_to(weights)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("model/", b"")
        archive.writestr("model/weights", b"two")
    with zipfile.ZipFile(data) as archive:
        _safe_extract_zip(archive, tmp_path)
    assert weights.read_bytes() == b"two"
    assert alias.read_bytes() == b"one"
