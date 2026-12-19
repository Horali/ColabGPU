"""Tests for local export staging and integrity checks."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from factory.export_rollout import Export, install, sha256, unpack


def test_install_and_verify_without_overwriting_existing_files(tmp_path: Path):
    source = tmp_path / "outputs" / "candidate"
    source.mkdir(parents=True)
    project = tmp_path / "Demo"
    (project / ".git").mkdir(parents=True)
    payload = b"test export"
    manifest = {"files": {"model.json": {"sha256": hashlib.sha256(payload).hexdigest()}}}
    zip_path = source / "export.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.writestr("model.json", payload)
        archive.writestr("export_manifest.json", json.dumps(manifest))
    export = Export("Demo", "candidate", "export.zip", sha256(zip_path), "hold", "Fixture.")
    outputs = source.parent

    first = install(export, outputs, tmp_path)
    assert first["state"] == "installed"
    assert install(export, outputs, tmp_path)["state"] == "verified_existing"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        install(replace(export, sha256="0" * 64), outputs, tmp_path)

    edited = Path(first["path"]) / "model.json"
    edited.write_text("local change", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        install(export, outputs, tmp_path)
    assert edited.read_text(encoding="utf-8") == "local change"


@pytest.mark.parametrize("unsafe", ["../outside.json", "C:/outside.json", "CON.json"])
def test_unpack_rejects_unsafe_paths(tmp_path: Path, unsafe: str):
    zip_path = tmp_path / "export.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.writestr(unsafe, "bad")
    with pytest.raises(ValueError, match="Unsafe or duplicate ZIP path"):
        unpack(zip_path, tmp_path / "extract", manifest_required=False)


def test_unpack_rejects_files_missing_from_manifest(tmp_path: Path):
    zip_path = tmp_path / "export.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.writestr("model.onnx", "fixture")
        archive.writestr("export_manifest.json", '{"files": []}')
    with pytest.raises(ValueError, match="Export manifest members do not match"):
        unpack(zip_path, tmp_path / "extract", manifest_required=True)
