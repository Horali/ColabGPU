"""Continuous permanent-value data-feeder for the 24/7 Colab G4 factory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import DEFAULT_DB_PATH, FACTORY_ROOT
from .queue_db import QueueDB

DEFAULT_CATALOG_PATH: Path = Path(__file__).resolve().parent / "catalog.json"


@dataclass(frozen=True)
class FeedReportItem:
    """Status of one catalog pipeline evaluated by ``data_feeder``."""

    name: str
    project: str
    priority: int
    gpu: str
    cu_estimate: float
    state: str
    repo_root: str | None
    bundle_path: str | None
    detail: str
    job_id: int | None = None


def load_catalog(catalog_path: str | Path = DEFAULT_CATALOG_PATH) -> list[dict[str, Any]]:
    """Load pipeline definitions from ``catalog.json``."""
    raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    return list(raw.get("pipelines", []))


def _resolve_repo_and_script(entry: Mapping[str, Any]) -> tuple[Path | None, Path | None]:
    script_rel = str(entry.get("script_rel") or "")
    for cand in entry.get("repo_candidates", ()):
        repo = Path(str(cand))
        script = repo / script_rel
        if repo.is_dir() and script.is_file():
            return repo, script
    return None, None


def _find_latest_bundle(repo_root: Path, bundle_glob: str, *, allow_dryrun: bool = False) -> Path | None:
    if not bundle_glob:
        return None
    matches = sorted(repo_root.glob(bundle_glob), key=lambda p: p.stat().st_mtime)
    if not allow_dryrun:
        matches = [m for m in matches if "dryrun" not in m.name.lower()]
    return matches[-1] if matches else None


def _run_prep_steps(
    repo_root: Path,
    entry: Mapping[str, Any],
    *,
    prep_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[bool, str]:
    py_exe = str(entry.get("python_exe") or sys.executable)
    if not Path(py_exe).exists():
        py_exe = sys.executable

    for step in entry.get("prep_steps", ()):
        only_missing = step.get("only_if_missing")
        if only_missing and (repo_root / str(only_missing)).exists():
            continue
        cmd = [str(part).replace("{python}", py_exe) for part in step.get("cmd", ())]
        if not cmd:
            continue
        if prep_runner is None:
            res = subprocess.run(
                cmd,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            res = prep_runner(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or "").strip()[-400:]
            return False, f"prep command failed ({' '.join(cmd)}): {tail}"
    return True, "prep ok"


def inspect_or_feed(
    *,
    db: QueueDB | None = None,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
    dry_run: bool = True,
    prep_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    include_failed: bool = False,
) -> list[FeedReportItem]:
    """Evaluate all permanent-value catalog pipelines and enqueue ready ones when ``dry_run=False``."""
    queue_db = db or QueueDB(DEFAULT_DB_PATH)
    queue_db.init_db()
    pipelines = load_catalog(catalog_path)
    results: list[FeedReportItem] = []

    for entry in sorted(pipelines, key=lambda e: int(e.get("priority", 50))):
        name = str(entry["name"])
        project = str(entry.get("project", "unknown"))
        priority = int(entry.get("priority", 50))
        gpu = str(entry.get("gpu", "G4")).upper()
        cu_est = float(entry.get("cu_estimate", 0.0))
        enabled = bool(entry.get("enabled", True))
        allow_dryrun = bool(entry.get("allow_dryrun_bundle", False))

        if not enabled:
            results.append(FeedReportItem(name, project, priority, gpu, cu_est, "disabled", None, None, "disabled in catalog"))
            continue

        existing = queue_db.get_job(name)
        skip_statuses = (
            ("pending", "running", "done")
            if include_failed
            else ("pending", "running", "done", "failed", "cancelled")
        )
        if existing is not None and existing.status in skip_statuses:
            results.append(
                FeedReportItem(
                    name,
                    project,
                    priority,
                    gpu,
                    cu_est,
                    f"already_{existing.status}",
                    None,
                    None,
                    f"job already {existing.status} (id={existing.id})",
                    job_id=existing.id,
                )
            )
            continue

        repo_root, script_path = _resolve_repo_and_script(entry)
        if repo_root is None or script_path is None:
            results.append(
                FeedReportItem(
                    name,
                    project,
                    priority,
                    gpu,
                    cu_est,
                    "missing_source",
                    None,
                    None,
                    f"missing repo or script ({entry.get('script_rel')})",
                )
            )
            continue

        bundle_glob = str(entry.get("bundle_glob") or "")
        bundle = _find_latest_bundle(repo_root, bundle_glob, allow_dryrun=allow_dryrun)
        prep_steps = list(entry.get("prep_steps") or [])

        if bundle is None and prep_steps:
            if dry_run:
                missing_req = [r for r in entry.get("required_prep_files", ()) if not (repo_root / str(r)).exists()]
                detail = (
                    f"needs local prep ({len(prep_steps)} step(s); missing {len(missing_req)} data file(s))"
                    if missing_req
                    else "needs local bundle pack"
                )
                results.append(FeedReportItem(name, project, priority, gpu, cu_est, "needs_prep", str(repo_root), None, detail))
                continue
            ok, msg = _run_prep_steps(repo_root, entry, prep_runner=prep_runner)
            if not ok:
                results.append(FeedReportItem(name, project, priority, gpu, cu_est, "prep_failed", str(repo_root), None, msg))
                continue
            bundle = _find_latest_bundle(repo_root, bundle_glob, allow_dryrun=allow_dryrun)

        if bundle_glob and bundle is None:
            results.append(
                FeedReportItem(
                    name,
                    project,
                    priority,
                    gpu,
                    cu_est,
                    "waiting_for_bundle",
                    str(repo_root),
                    None,
                    f"no matching bundle at {bundle_glob}",
                )
            )
            continue

        if dry_run:
            results.append(
                FeedReportItem(
                    name,
                    project,
                    priority,
                    gpu,
                    cu_est,
                    "ready_to_enqueue",
                    str(repo_root),
                    str(bundle) if bundle else None,
                    "bundle and script verified",
                )
            )
            continue

        upload_paths = [str(bundle)] if bundle else []
        job_id = queue_db.enqueue_job(
            name=name,
            project=project,
            script_path=str(script_path),
            priority=priority,
            gpu=gpu,
            upload_paths=upload_paths,
            download_map=dict(entry.get("download_map") or {}),
            env_vars=dict(entry.get("env_vars") or {}),
            pip_packages=list(entry.get("pip_packages") or []),
            max_hours=float(entry.get("max_hours", 10.0)),
            cu_estimate=cu_est,
            replace_if_inactive=True,
        )
        results.append(
            FeedReportItem(
                name,
                project,
                priority,
                gpu,
                cu_est,
                "enqueued",
                str(repo_root),
                str(bundle) if bundle else None,
                f"enqueued job id={job_id}",
                job_id=job_id,
            )
        )
    return results


def refill_queue(
    *,
    db: QueueDB | None = None,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
    prep_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[FeedReportItem]:
    """Non-dry-run feeder hook invoked by ``g4_daemon`` when pending work drops low."""
    return inspect_or_feed(db=db, catalog_path=catalog_path, dry_run=False, prep_runner=prep_runner)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab G4 permanent-value data feeder")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH))
    parser.add_argument("--dry-run", action="store_true", help="Inspect readiness without running prep or enqueuing")
    parser.add_argument("--enqueue", action="store_true", help="Run safe local prep and enqueue ready jobs")
    parser.add_argument("--retry-failed", action="store_true", help="Re-enqueue previously failed or cancelled jobs")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    dry_run = bool(args.dry_run or not args.enqueue)
    items = inspect_or_feed(
        db=QueueDB(args.db),
        catalog_path=args.catalog,
        dry_run=dry_run,
        include_failed=bool(args.retry_failed),
    )
    if args.json:
        print(json.dumps([item.__dict__ for item in items], indent=2))
    else:
        mode = "DRY-RUN" if dry_run else "FEED"
        print(f"=== G4 Data Feeder ({mode}) ===")
        for item in items:
            print(f"- [{item.state}] p={item.priority} {item.name} ({item.project}, ~{item.cu_estimate:.0f} CU): {item.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
