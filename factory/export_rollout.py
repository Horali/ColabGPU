"""Install the seven December 19 exports in versioned local candidate folders."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import DEFAULT_OUTPUTS_DIR, FACTORY_ROOT

RELEASE = "colab-20261219"


@dataclass(frozen=True)
class Export:
    project: str
    name: str
    archive: str
    sha256: str
    decision: str
    reason: str


EXPORTS = (
    Export("ClipMaker", "clipmaker_m6_wave1", "m6_viral_scorer_export_20261219_021252.zip",
           "60583772e00dce4a46eb954c7e3ed48b5e396f11a8d13a9f04c29b4151ab3432",
           "hold", "Public AUC 0.5889 and CPU p95 131.5 ms missed their gates."),
    Export("ClipMaker", "clipmaker_m6_r2_rescue", "m6_viral_scorer_export_20261219_075836.zip",
           "c47a5ec97fcda5c762d518f1876f4c852a088b482f884b7414483ea6dfa7bab1",
           "hold", "Public AUC 0.5833 and CPU p95 97.28 ms missed their gates. One positive clip was rejected."),
    Export("CrunchDAO", "datacrunch2_ensemble", "datacrunch2_submission_20261219_092912.zip",
           "ebec9d3b5ba32c17b6bed4cdf40090cf1ab60f7beb07e279988c37d1aa4271b0",
           "needs_crunch_test", "The CPU package passed local replay. Official crunch test requires project authentication."),
    Export("MetaculusBot", "metaculus_r2_baserate", "05_baserate_export_20261219_022306.zip",
           "33cc0a63dadaab588e3ee4f9f2a4a3f7d34d390dcc49dfb86732be531be241e2",
           "hold", "Sealed binary Brier was 0.28717 versus 0.27076 for the incumbent."),
    Export("QuantBot", "quantbot_r2_deeplob", "quantbot_deeplob_exec_export_20261219_090242.zip",
           "9e707799e97e27c1cc194fb42fd3be4e82df8c18cd365d67437485d81ce55939",
           "hold", "Calm 1x Perold cost was 3.72 bps versus 3.44 bps for R5B."),
    Export("QuantBot", "quantbot_r2_meta_vol", "quantbot_meta_vol_export_20261219_024520.zip",
           "cc20bb300de808448a2bd528edfef025d9272b109a6c37815b08700fc89adb39",
           "hold", "Head B won 12/12 against the no-ML baseline but lost to the incumbent on the original cohort."),
    Export("QuantBot", "quantbot_r2_shock_nlp", "shock_nlp_export_20261219_110336.zip",
           "436add41efc5d2054bc1178faee8cc68b321334a19283cbc547793d659968493",
           "hold", "Frozen F1 improved, while false alarms and calibration error increased."),
)
SCORECARD_SHA = "30f8df0abf840d1c4b3a2d945e7c88d5d12d0a747eef66f60fcd1d65322338b4"
PORTABLE_SHA = "913fa4c1beccbcdc997060cd43c595e70b13d56f190ea1f7d8226c1a3d210394"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_digest(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def unpack(archive: Path, dest: Path, *, manifest_required: bool) -> None:
    with ZipFile(archive) as bundle:
        if (bad := bundle.testzip()) is not None:
            raise ValueError(f"Invalid ZIP member in {archive}: {bad}")
        names: set[str] = set()
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            if (
                str(path) != member.filename or not path.parts or path.is_absolute()
                or any(part == ".." for part in path.parts)
                or any(PureWindowsPath(part).is_reserved() for part in path.parts)
                or ":" in member.filename or "\\" in member.filename
                or member.filename.casefold() in names
            ):
                raise ValueError(f"Unsafe or duplicate ZIP path: {member.filename!r}")
            names.add(member.filename.casefold())
            target = dest.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)

    if manifest_required:
        manifest = json.loads((dest / "export_manifest.json").read_text(encoding="utf-8"))
        entries = manifest["files"]
        digests = (
            {entry["path"]: entry["sha256"] for entry in entries}
            if isinstance(entries, list)
            else {name: entry["sha256"] for name, entry in entries.items()}
        )
        if len(digests) != len(entries) or set(digests) != names_of_files(dest) - {"export_manifest.json"}:
            raise ValueError(f"Export manifest members do not match {archive}")
        for name, digest in digests.items():
            check_digest(dest / name, digest)


def names_of_files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def install(export: Export, outputs: Path, projects: Path) -> dict:
    source_dir = outputs / export.name
    original = source_dir / export.archive
    check_digest(original, export.sha256)
    project = projects / export.project
    if not (project / ".git").exists():
        raise FileNotFoundError(f"Missing project checkout: {project}")
    crunch = export.project == "CrunchDAO"
    archive = original
    if crunch:
        with ZipFile(original) as bundle:
            if (bad := bundle.testzip()) is not None:
                raise ValueError(f"Invalid original CrunchDAO ZIP member: {bad}")
        archive = source_dir / "unpacked" / "datacrunch2_v1_cpu_portable.zip"
        check_digest(archive, PORTABLE_SHA)

    base = project / ("dist" if crunch else "models") / "candidates" / RELEASE
    dest = base / export.name
    if dest.resolve() != dest or not dest.is_relative_to(project.resolve()):
        raise ValueError(f"Candidate path leaves project directory: {dest}")
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage-", dir=base) as temp:
        stage = Path(temp) / "candidate"
        unpack(archive, stage, manifest_required=not crunch)
        if export.name == "clipmaker_m6_wave1":
            scorecard = source_dir / "synthetic_scorecard_tier2.jsonl"
            check_digest(scorecard, SCORECARD_SHA)
            shutil.copyfile(scorecard, stage / scorecard.name)
            check_digest(stage / scorecard.name, SCORECARD_SHA)
        reports = (
            source_dir / "unpacked" / "frozen_benchmark.json",
            source_dir / "unpacked" / "regime_gate_benchmark.json",
            source_dir / "unpacked" / "local_onnx_latency.json",
        )
        for report in reports:
            if report.is_file():
                shutil.copyfile(report, stage / report.name)
        files = {name: sha256(stage / name) for name in sorted(names_of_files(stage))}
        receipt = {
            "export": export.name, "project": export.project, "release": RELEASE,
            "decision": export.decision, "reason": export.reason,
            "original_sha256": export.sha256,
            "staged_archive_sha256": PORTABLE_SHA if crunch else export.sha256,
            "files": files,
        }
        (stage / "rollout_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if dest.exists():
            expected = (*files, "rollout_receipt.json")
            if set(expected) != names_of_files(dest):
                raise ValueError(f"Existing candidate has different files: {dest}")
            for name in expected:
                check_digest(dest / name, sha256(stage / name))
            state = "verified_existing"
        else:
            stage.rename(dest)
            state = "installed"
    return {"export": export.name, "decision": export.decision, "state": state, "path": str(dest)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--projects", type=Path, default=FACTORY_ROOT.parent)
    parser.add_argument("--export", choices=[item.name for item in EXPORTS])
    args = parser.parse_args()
    for item in EXPORTS:
        if args.export is None or item.name == args.export:
            print(json.dumps(install(item, args.outputs.resolve(), args.projects.resolve())), flush=True)


if __name__ == "__main__":
    main()
