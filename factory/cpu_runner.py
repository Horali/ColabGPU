"""Isolated concurrent High-RAM CPU sidecar runner for Google Colab.

Runs CPU-only workloads (e.g. LightGBM, Ridge, feature sweeps) alongside an
active GPU worker by isolating session state under ``cpu_worker.json`` and
stopping ONLY the CPU session in a ``finally`` block.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import DEFAULT_LOGS_DIR
from .colab_runner import ColabRunner, ColabRunnerError, CommandRunner, default_wsl_runner

CPU_WORKER_CONFIG_WSL: str = "/home/horali/.config/colab-cli/cpu_worker.json"
DEFAULT_CPU_SESSION: str = "cpu_highram_sidecar"
CPU_HIGHRAM_CU_RATE: float = 0.26

_FORBIDDEN_CONFIG_NAMES: tuple[str, ...] = ("worker_1.json", "worker_2.json")
_SPEC_RE = re.compile(r"cpus\s*=\s*(\d+)\s+ram_gib\s*=\s*(\d+(?:\.\d+)?)", re.I)


def parse_cpu_specs(output: str) -> tuple[int, float]:
    """Parse ``cpus=<int> ram_gib=<float>`` from the inline CPU probe stdout."""
    match = _SPEC_RE.search(output or "")
    if not match:
        raise ColabRunnerError(f"Could not parse CPU runtime specs from output: {output!r}")
    return int(match.group(1)), float(match.group(2))


def _assert_isolated_config(config_path_wsl: str) -> None:
    low = (config_path_wsl or "").replace("\\", "/").lower()
    if any(name in low for name in _FORBIDDEN_CONFIG_NAMES):
        raise ValueError(
            f"Refusing non-isolated Colab config {config_path_wsl!r}; "
            "cpu_runner must never share worker_1.json or worker_2.json."
        )


def run_concurrent_cpu_job(
    *,
    name: str,
    script_path: str | Path,
    upload_paths: Sequence[str] = (),
    download_map: Mapping[str, str] | None = None,
    env_vars: Mapping[str, str] | None = None,
    pip_packages: Sequence[str] = (),
    drive_root_rel: str | None = None,
    max_hours: float = 6.0,
    min_ram_gb: float = 32.0,
    session: str = DEFAULT_CPU_SESSION,
    config_path_wsl: str = CPU_WORKER_CONFIG_WSL,
    logs_dir: Path = DEFAULT_LOGS_DIR,
    command_runner: CommandRunner = default_wsl_runner,
) -> dict[str, Any]:
    """Run one isolated High-RAM CPU job on Colab and always stop its session."""
    _assert_isolated_config(config_path_wsl)
    src = Path(script_path)
    if not src.is_file():
        raise FileNotFoundError(f"CPU job script not found: {src}")

    runner = ColabRunner(
        worker_id=99,
        command_runner=command_runner,
        logs_dir=logs_dir,
        config_path_override=config_path_wsl,
    )
    job_log = Path(logs_dir) / f"job_{name}.log"
    created = False
    t0 = time.monotonic()

    try:
        runner._invoke(
            ["new", "-s", session, "--high-mem"],
            use_worker_config=True,
            timeout_s=180.0,
            check=True,
        )
        created = True
        t0 = time.monotonic()

        probe_code = (
            "import os, pathlib\n"
            "mem_line = next(l for l in pathlib.Path('/proc/meminfo').read_text().splitlines() "
            "if l.startswith('MemTotal:'))\n"
            "kb = int(mem_line.split()[1])\n"
            "print(f'cpus={os.cpu_count()} ram_gib={kb / (1024 * 1024):.2f}')\n"
        )
        spec_res = runner._exec_inline(session, probe_code, timeout_s=60.0, retries=1)
        cpus, ram_gib = parse_cpu_specs(spec_res.stdout)
        if float(min_ram_gb) > 0.0 and ram_gib < float(min_ram_gb):
            raise ColabRunnerError(
                f"Allocated CPU runtime has {ram_gib:.2f} GiB RAM, below required min_ram_gb={min_ram_gb:.1f}."
            )

        runner.install_headless_drive_shim(session, drive_root_rel=drive_root_rel or None)
        if upload_paths:
            runner.upload_inputs(
                session,
                upload_paths,
                remote_dir=f"/content/jobs/{name}",
                drive_root_rel=drive_root_rel or None,
            )
        if pip_packages:
            runner.install_packages(session, pip_packages)

        merged_env: dict[str, str] = {"COLAB_GPU": "0", "ALLOW_CPU_SMOKE": "0"}
        if env_vars:
            merged_env.update(dict(env_vars))

        runner.exec_job(
            session,
            job_name=name,
            script_path=src,
            env_vars=merged_env,
            max_hours=max_hours,
            log_file=job_log,
        )
        downloaded = runner.download_outputs(session, download_map or {})
        elapsed_s = max(0.0, time.monotonic() - t0)
        return {
            "ok": True,
            "name": name,
            "session": session,
            "cpus": cpus,
            "ram_gib": ram_gib,
            "elapsed_s": elapsed_s,
            "estimated_cu": (elapsed_s / 3600.0) * CPU_HIGHRAM_CU_RATE,
            "log_file": str(job_log),
            "downloaded": [str(p) for p in downloaded],
        }
    finally:
        if created:
            runner.stop_session(session)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated concurrent Colab High-RAM CPU sidecar runner")
    parser.add_argument("--name", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--upload", action="append", default=[])
    parser.add_argument("--download", action="append", default=[], help="REMOTE=LOCAL_DIR")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE")
    parser.add_argument("--pip", action="append", default=[])
    parser.add_argument("--drive-root-rel", default="")
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--min-ram-gb", type=float, default=32.0)
    parser.add_argument("--session", default=DEFAULT_CPU_SESSION)
    args = parser.parse_args(argv)

    dl_map: dict[str, str] = {}
    for item in args.download:
        if "=" not in item:
            raise ValueError(f"Expected REMOTE=LOCAL_DIR for --download, got: {item!r}")
        remote, local = item.split("=", 1)
        dl_map[remote.strip()] = local.strip()

    env_vars: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got: {item!r}")
        k, v = item.split("=", 1)
        env_vars[k.strip()] = v

    summary = run_concurrent_cpu_job(
        name=args.name,
        script_path=args.script,
        upload_paths=args.upload,
        download_map=dl_map,
        env_vars=env_vars,
        pip_packages=args.pip,
        drive_root_rel=args.drive_root_rel or None,
        max_hours=args.max_hours,
        min_ram_gb=args.min_ram_gb,
        session=args.session,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
