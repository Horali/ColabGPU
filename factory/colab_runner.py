"""Headless WSL2 google-colab-cli wrapper with strict GPU guard and zero-Drive shim."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import DEFAULT_LOGS_DIR, FACTORY_ROOT

WSL_DISTRO: str = "Ubuntu"
WSL_ENV_SCRIPT: str = "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_env.sh"
WSL_COLAB_PYTHON: str = "/home/horali/.local/share/uv/tools/google-colab-cli/bin/python3"
WSL_ADOPT_SCRIPT: str = "/mnt/c/Users/child/PROJECTS/ColabGPU/wsl/colab_adopt.py"

CHUNK_UPLOAD_THRESHOLD_BYTES: int = 24 * 1024 * 1024
CHUNK_UPLOAD_SIZE_BYTES: int = 16 * 1024 * 1024
CHUNK_UPLOAD_MAX_RETRIES: int = 3

GPU_CU_RATES: dict[str, float] = {
    "G4": 12.35,
    "A100": 12.5,
    "H100": 19.0,
}

_APPROVED_GPU_TOKENS: tuple[str, ...] = ("rtx pro 6000", "blackwell", "a100", "h100", "h200")
_FORBIDDEN_GPU_TOKENS: tuple[str, ...] = ("t4", "tesla t4", "l4", "no_gpu", "cpu")
_FORBIDDEN_DRIVE_NAMES: tuple[str, ...] = ("mlbb-bbai-lab", "mlbb_bbai_colab_pack")

_WIN_DRIVE_RE = re.compile(r"^([a-zA-Z]):[\\/](.*)$")
_WSL_MOUNT_RE = re.compile(r"^/mnt/([a-zA-Z])/(.*)$")

_SESSION_LOST_PHRASES: tuple[str, ...] = (
    "session not found",
    "appears to be lost",
    "no active sessions",
    "runtime not found",
    "session expired",
)
_SESSION_LOST_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:http(?:/[\d.]+)?\s+|status(?:\s+code)?[:=\s]+|returned\s+|\()40[14]\b", re.I),
    re.compile(r"\b404\s+not\s+found\b", re.I),
    re.compile(r"\b401\s+unauthorized\b", re.I),
    re.compile(r"session\s+['\"][^'\"]+['\"]\s+not\s+found", re.I),
)
_CAPACITY_PHRASES: tuple[str, ...] = (
    "service unavailable",
    "capacity",
    "unavailable",
    "resource exhausted",
    "no gpu",
    "timed out",
    "timeout",
)
_CAPACITY_STATUS_RE = re.compile(
    r"(?:http(?:/[\d.]+)?\s+|status(?:\s+code)?[:=\s]+|returned\s+|^|\s)(?:400|502|503|504)\b",
    re.I,
)
_AUTH_ERROR_PHRASES: tuple[str, ...] = (
    "enter the authorization code",
    "no valid default credentials",
    "invalid_grant",
    "could not refresh",
    "access_denied",
    "403 forbidden",
)
_AUTH_ERROR_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:http(?:/[\d.]+)?\s+|status(?:\s+code)?[:=\s]+|returned\s+)403\b", re.I),
    re.compile(r"\b403\s+(?:forbidden|client\s+error)\b", re.I),
)
_CLI_ERROR_LINE_PREFIXES: tuple[str, ...] = (
    "[colab]",
    "colabrequesterror",
    "httperror",
    "error:",
)


def matches_auth_error(text: str) -> bool:
    """Return True only for explicit Colab OAuth/HTTP 403 authentication errors."""
    low = (text or "").lower()
    if any(p in low for p in _AUTH_ERROR_PHRASES):
        return True
    return any(rx.search(low) for rx in _AUTH_ERROR_RES)


def matches_session_lost(text: str) -> bool:
    """Return True only for explicit Colab session-lost or HTTP 401/404 errors."""
    low = (text or "").lower()
    if any(p in low for p in _SESSION_LOST_PHRASES):
        return True
    return any(rx.search(low) for rx in _SESSION_LOST_RES)


def matches_capacity_error(text: str) -> bool:
    """Return True for Colab GPU capacity exhaustion or HTTP 400/502/503/504 errors."""
    low = (text or "").lower()
    if any(p in low for p in _CAPACITY_PHRASES):
        return True
    return bool(_CAPACITY_STATUS_RE.search(low))


def _extract_cli_diagnostic_text(res: CommandResult) -> str:
    """Filter ``colab exec`` output down to stderr and CLI diagnostic lines (ignore notebook stdout)."""
    parts: list[str] = []
    if res.stderr:
        parts.append(res.stderr)
    for line in (res.stdout or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith(_CLI_ERROR_LINE_PREFIXES):
            parts.append(stripped)
    return "\n".join(parts)


class ColabRunnerError(RuntimeError):
    """Base error for headless Colab operations."""


class WrongGpuError(ColabRunnerError):
    """Raised when Colab assigns an unapproved GPU (L4, T4, or CPU)."""


class ColabSessionLostError(ColabRunnerError):
    """Raised when a remote Colab runtime disconnects or returns 401/404."""


class ColabAuthError(ColabRunnerError):
    """Raised when OAuth credentials are missing, expired, or require interactive login."""


class ColabCapacityError(ColabRunnerError):
    """Raised when Colab GPU capacity/503 prevents provisioning."""


@dataclass(frozen=True)
class CommandResult:
    """Captured result from invoking a WSL/Colab command."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def combined(self) -> str:
        return f"{self.stdout}\n{self.stderr}".strip()


CommandRunner = Callable[..., CommandResult]


def win_to_wsl_path(path: str | Path) -> str:
    """Convert a Windows drive path (e.g. ``C:\\foo``) to WSL ``/mnt/c/foo``."""
    raw = str(path).strip()
    if raw.startswith("/"):
        return raw
    m = _WIN_DRIVE_RE.match(raw)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return raw.replace("\\", "/")


def wsl_to_win_path(wsl_path: str) -> Path:
    """Convert a WSL ``/mnt/<drive>/...`` path to a Windows ``Path``."""
    raw = str(wsl_path).strip()
    m = _WSL_MOUNT_RE.match(raw)
    if m:
        drive = m.group(1).upper()
        rest = m.group(2).replace("/", "\\")
        return Path(f"{drive}:\\{rest}")
    return Path(raw)


def _assert_safe_drive_rel(drive_root_rel: str | None) -> None:
    if not drive_root_rel:
        return
    low = drive_root_rel.lower()
    for bad in _FORBIDDEN_DRIVE_NAMES:
        if bad in low:
            raise ValueError(f"Refusing forbidden Drive folder reference: {drive_root_rel!r}")


def parse_nvidia_smi_gpu(output: str) -> str:
    """Extract the first non-empty GPU line from ``nvidia-smi`` CSV output."""
    for line in (output or "").splitlines():
        clean = line.strip()
        if clean:
            return clean
    return "NO_GPU"


def parse_nvidia_smi_vram_gb(gpu_line: str) -> float | None:
    """Parse VRAM in GiB from ``nvidia-smi`` line (e.g. ``'40960 MiB' -> 40.0``)."""
    text = gpu_line or ""
    m_mib = re.search(r"(\d+(?:\.\d+)?)\s*mib\b", text, re.I)
    if m_mib:
        return float(m_mib.group(1)) / 1024.0
    m_gib = re.search(r"(\d+(?:\.\d+)?)\s*gib\b", text, re.I)
    if m_gib:
        return float(m_gib.group(1))
    return None


def is_approved_gpu(gpu_line: str) -> bool:
    """Return True strictly for G4 (RTX PRO 6000 / Blackwell), A100, or H100/H200."""
    low = (gpu_line or "").strip().lower()
    if not low or low == "no_gpu":
        return False
    # Guard against T4 / L4 (avoid matching L40 if ever present, though L40 is also unapproved).
    for bad in _FORBIDDEN_GPU_TOKENS:
        if re.search(rf"(?<![a-z0-9]){re.escape(bad)}(?![a-z0-9])", low):
            return False
    return any(ok in low for ok in _APPROVED_GPU_TOKENS)


def classify_gpu_tier(gpu_line: str) -> str:
    """Map an ``nvidia-smi`` name to canonical tier ``G4``, ``A100``, or ``H100``."""
    low = (gpu_line or "").lower()
    if "h100" in low or "h200" in low:
        return "H100"
    if "a100" in low:
        return "A100"
    if "rtx pro 6000" in low or "blackwell" in low or "g4" in low:
        return "G4"
    return "G4"


def estimate_cu_burn(gpu_tier: str, elapsed_seconds: float) -> float:
    """Estimate compute units burned from GPU tier rate and active elapsed seconds."""
    rate = GPU_CU_RATES.get(gpu_tier.upper(), 8.0)
    return max(0.0, (elapsed_seconds / 3600.0) * rate)


def make_wsl_runner(env_script: str = WSL_ENV_SCRIPT) -> CommandRunner:
    """Create a WSL2 command runner sourcing ``env_script`` before each ``colab`` call."""

    def _run_wsl(
        args: Sequence[str],
        *,
        timeout_s: float | None = None,
        log_file: Path | None = None,
    ) -> CommandResult:
        """Execute a ``colab ...`` command inside WSL2 ``Ubuntu`` with PlaintextKeyring env."""
        quoted = " ".join(shlex.quote(a) for a in args)
        bash_cmd = f"source {shlex.quote(env_script)} && {quoted}"
        full_cmd = ["wsl.exe", "-d", WSL_DISTRO, "--", "bash", "-c", bash_cmd]

        if log_file is None:
            no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.run(
                    full_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    stdin=subprocess.DEVNULL,
                    creationflags=no_window,
                )
                return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
                raise ColabRunnerError(f"Command timed out after {timeout_s}s: {quoted}\n{out}\n{err}") from exc

        log_file.parent.mkdir(parents=True, exist_ok=True)
        stdout_chunks: list[str] = []
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            full_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=no_window,
        )
        deadline = (time.monotonic() + timeout_s) if timeout_s else None
        try:
            assert proc.stdout is not None
            with log_file.open("a", encoding="utf-8", errors="replace") as lf:
                while True:
                    if deadline is not None and time.monotonic() > deadline:
                        proc.kill()
                        raise ColabRunnerError(f"Job exceeded max wall-clock timeout ({timeout_s:.0f}s)")
                    line = proc.stdout.readline()
                    if line:
                        stdout_chunks.append(line)
                        lf.write(line)
                        lf.flush()
                    elif proc.poll() is not None:
                        break
                    else:
                        time.sleep(0.1)
                rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        return CommandResult(rc, "".join(stdout_chunks), "")

    return _run_wsl


_DEFAULT_WSL_RUNNER_IMPL: CommandRunner = make_wsl_runner(WSL_ENV_SCRIPT)


def default_wsl_runner(
    args: Sequence[str],
    *,
    timeout_s: float | None = None,
    log_file: Path | None = None,
) -> CommandResult:
    """Execute a ``colab ...`` command inside WSL2 ``Ubuntu`` with PlaintextKeyring env."""
    return _DEFAULT_WSL_RUNNER_IMPL(args, timeout_s=timeout_s, log_file=log_file)


class ColabRunner:
    """Headless orchestrator around ``google-colab-cli`` running in WSL2 Ubuntu."""

    def __init__(
        self,
        *,
        worker_id: int = 1,
        command_runner: CommandRunner = default_wsl_runner,
        logs_dir: Path = DEFAULT_LOGS_DIR,
        exec_idle_timeout_s: float = 0.0,
        config_path_override: str | None = None,
    ) -> None:
        self.worker_id = int(worker_id)
        self._run = command_runner
        self.logs_dir = Path(logs_dir)
        self.exec_idle_timeout_s = float(exec_idle_timeout_s)
        self._config_path_override = config_path_override

    def _worker_config_wsl(self) -> str:
        """Resolved per-worker or per-slot colab-cli config JSON path in WSL."""
        return self._config_path_override or f"/home/horali/.config/colab-cli/worker_{self.worker_id}.json"

    def config_path_wsl(self) -> str:
        """Isolated per-worker session config path inside WSL ``~/.config/colab-cli``."""
        return self._config_path_override or f"~/.config/colab-cli/worker_{self.worker_id}.json"

    def _build_cmd(self, subargs: Sequence[str], *, use_worker_config: bool = True) -> list[str]:
        cmd = ["colab"]
        if use_worker_config:
            cmd.extend(["--config", self._worker_config_wsl()])
        cmd.extend(subargs)
        return cmd

    def _invoke(
        self,
        subargs: Sequence[str],
        *,
        use_worker_config: bool = True,
        timeout_s: float | None = 120.0,
        log_file: Path | None = None,
        check: bool = True,
    ) -> CommandResult:
        cmd = self._build_cmd(subargs, use_worker_config=use_worker_config)
        res = self._run(cmd, timeout_s=timeout_s, log_file=log_file)
        if check and res.returncode != 0:
            is_exec = bool(subargs and subargs[0] == "exec")
            combined_low = res.combined.lower()
            if is_exec and "[colab] saving notebook with outputs" in combined_low:
                raise ColabRunnerError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.combined}")
            diag = _extract_cli_diagnostic_text(res) if is_exec else res.combined
            if matches_auth_error(diag):
                raise ColabAuthError(f"Colab authentication required or expired. Run .\\g4.ps1 auth.\n{res.combined}")
            if matches_session_lost(diag):
                raise ColabSessionLostError(f"Colab session lost/404: {res.combined}")
            raise ColabRunnerError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.combined}")
        return res

    def check_whoami(self) -> CommandResult:
        """Verify active Google identity and scopes (`0` CU)."""
        return self._invoke(["whoami"], use_worker_config=False, timeout_s=30.0, check=False)

    def test_public_api(self) -> CommandResult:
        """Probe Colab Public and Tunnel API access (`0` CU)."""
        return self._invoke(["test-public-api"], use_worker_config=False, timeout_s=30.0, check=False)

    def get_usage(self) -> CommandResult:
        """Fetch live Colab CU rate and remaining balance (`0` CU)."""
        return self._invoke(["usage"], use_worker_config=False, timeout_s=30.0, check=False)

    def list_sessions(self) -> CommandResult:
        """List active Colab sessions on the account (`0` CU)."""
        return self._invoke(["sessions"], use_worker_config=True, timeout_s=30.0, check=False)

    def stop_session(self, session: str) -> None:
        """Best-effort stop for ``session`` so zero idle CU burns."""
        self._invoke(["stop", "-s", session], use_worker_config=True, timeout_s=60.0, check=False)

    def stop_all_sessions(self) -> None:
        """Best-effort stop for all sessions tracked by this worker config."""
        self._invoke(["stop", "--all"], use_worker_config=True, timeout_s=60.0, check=False)

    def adopt_existing_session(
        self,
        session: str,
        *,
        min_vram_gb: float = 0.0,
        require_accelerator: str | None = None,
        prefer_accelerator: str | None = None,
    ) -> bool:
        """Adopt an unclaimed live Chrome/Colab session (0 POST /tun/m/assign calls)."""
        peer_id = 2 if self.worker_id == 1 else 1
        cmd = [
            WSL_COLAB_PYTHON,
            WSL_ADOPT_SCRIPT,
            "--config",
            self._worker_config_wsl(),
            "--session",
            session,
            "--min-vram-gb",
            str(float(min_vram_gb)),
        ]
        if self._config_path_override is None:
            cmd.extend(["--peer-config", f"/home/horali/.config/colab-cli/worker_{peer_id}.json"])
        clean_req = (require_accelerator or "").strip().upper()
        if clean_req:
            cmd.extend(["--require-accelerator", clean_req])
        clean_pref = (prefer_accelerator or "").strip().upper()
        if clean_pref:
            cmd.extend(["--prefer-accelerator", clean_pref])
        try:
            res = self._run(cmd, timeout_s=45.0)
        except ColabRunnerError:
            return False
        if res.returncode != 0:
            return False
        for raw_line in reversed(res.stdout.splitlines()):
            line = raw_line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return bool(json.loads(line).get("adopted"))
                except json.JSONDecodeError:
                    return False
        return False

    def _promote_session(self, src_session: str, dst_session: str) -> bool:
        """Move ``src_session`` metadata onto ``dst_session`` and unregister ``src_session``."""
        cfg = self._worker_config_wsl()
        cmd = [
            WSL_COLAB_PYTHON,
            WSL_ADOPT_SCRIPT,
            "--config",
            cfg,
            "--session",
            dst_session,
            "--clone-from",
            cfg,
            "--from-session",
            src_session,
        ]
        try:
            res = self._run(cmd, timeout_s=30.0)
        except ColabRunnerError:
            return False
        if res.returncode != 0:
            return False
        for raw_line in reversed(res.stdout.splitlines()):
            line = raw_line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    if bool(json.loads(line).get("cloned")):
                        self._unregister_local_session(src_session)
                        return True
                    return False
                except json.JSONDecodeError:
                    return False
        return False

    def _try_upgrade_to_tier(
        self,
        session: str,
        *,
        target_tier: str,
        min_vram_gb: float = 0.0,
    ) -> tuple[str, str] | None:
        """Try unclaimed adoption then a fresh CLI probe for ``target_tier`` before keeping a slower GPU."""
        tier_up = target_tier.strip().upper()
        probe_session = f"{session}_{tier_up.lower()}_probe"

        if self.adopt_existing_session(probe_session, min_vram_gb=min_vram_gb, require_accelerator=tier_up):
            try:
                probe_line, probe_tier = self.verify_gpu_or_abort(
                    probe_session, min_vram_gb=min_vram_gb, stop_on_low_vram=False
                )
            except ColabAuthError:
                raise
            except (ColabSessionLostError, ColabCapacityError, WrongGpuError, ColabRunnerError):
                self._unregister_local_session(probe_session)
            else:
                if probe_tier == tier_up:
                    self.stop_session(session)
                    self._promote_session(probe_session, session)
                    return probe_line, probe_tier
                self._unregister_local_session(probe_session)

        try:
            self._invoke(
                ["new", "-s", probe_session, "--gpu", tier_up],
                use_worker_config=True,
                timeout_s=120.0,
                check=True,
            )
        except ColabAuthError:
            raise
        except ColabRunnerError:
            self._unregister_local_session(probe_session)
            return None

        try:
            probe_line, probe_tier = self.verify_gpu_or_abort(
                probe_session, min_vram_gb=min_vram_gb, stop_on_low_vram=True
            )
        except ColabAuthError:
            raise
        except (ColabSessionLostError, ColabCapacityError, WrongGpuError, ColabRunnerError):
            self._unregister_local_session(probe_session)
            return None

        if probe_tier == tier_up:
            self.stop_session(session)
            self._promote_session(probe_session, session)
            return probe_line, probe_tier

        self.stop_session(probe_session)
        return None

    def _try_upgrade_to_g4(self, session: str, *, min_vram_gb: float = 0.0) -> tuple[str, str] | None:
        """Try unclaimed G4 adoption first, then a fresh CLI G4 probe, before keeping a slower GPU."""
        return self._try_upgrade_to_tier(session, target_tier="G4", min_vram_gb=min_vram_gb)

    def _unregister_local_session(self, session: str) -> None:
        """Remove ``session`` from this worker's local store without terminating the remote VM."""
        cmd = [
            WSL_COLAB_PYTHON,
            WSL_ADOPT_SCRIPT,
            "--config",
            self._worker_config_wsl(),
            "--session",
            session,
            "--unregister",
        ]
        try:
            self._run(cmd, timeout_s=30.0)
        except Exception:
            pass

    def clone_session_to_slot(self, src_session: str, *, slot_id: int) -> tuple["ColabRunner", str]:
        """Clone an active VM session into an isolated slot config with an independent kernel."""
        if self._config_path_override is not None:
            base_cfg = Path(self._config_path_override)
            slot_cfg = base_cfg.with_name(f"{base_cfg.stem}_slot_{int(slot_id)}.json").as_posix()
        else:
            slot_cfg = f"/home/horali/.config/colab-cli/worker_{self.worker_id}_slot_{int(slot_id)}.json"
        slot_session = f"{src_session}_slot_{int(slot_id)}"
        cmd = [
            WSL_COLAB_PYTHON,
            WSL_ADOPT_SCRIPT,
            "--config",
            slot_cfg,
            "--session",
            slot_session,
            "--clone-from",
            self._worker_config_wsl(),
            "--from-session",
            src_session,
        ]
        res = self._run(cmd, timeout_s=30.0)
        cloned_ok = False
        if res.returncode == 0:
            for raw_line in reversed(res.stdout.splitlines()):
                line = raw_line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        cloned_ok = bool(json.loads(line).get("cloned"))
                        break
                    except json.JSONDecodeError:
                        pass
        if not cloned_ok:
            raise ColabRunnerError(
                f"Failed to clone session '{src_session}' into slot {slot_id}: {res.combined}"
            )
        slot_runner = ColabRunner(
            worker_id=self.worker_id,
            command_runner=self._run,
            logs_dir=self.logs_dir,
            exec_idle_timeout_s=self.exec_idle_timeout_s,
            config_path_override=slot_cfg,
        )
        return slot_runner, slot_session

    def cleanup_slot(self, slot_runner: "ColabRunner", slot_session: str) -> None:
        """Remove a cloned slot session locally without stopping the shared remote VM."""
        slot_runner._unregister_local_session(slot_session)

    def verify_gpu_or_abort(
        self,
        session: str,
        *,
        min_vram_gb: float = 0.0,
        stop_on_low_vram: bool = True,
    ) -> tuple[str, str]:
        """Verify attached GPU is G4/A100/H100 (and meets ``min_vram_gb``) via ``nvidia-smi``."""
        py = (
            "import subprocess; "
            "r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],"
            "capture_output=True,text=True); "
            "print(r.stdout.strip() if r.returncode==0 and r.stdout.strip() else 'NO_GPU')"
        )
        res = self._exec_inline(session, py, timeout_s=90.0)
        gpu_line = parse_nvidia_smi_gpu(res.stdout)
        if not is_approved_gpu(gpu_line):
            self.stop_session(session)
            raise WrongGpuError(
                f"ABORTED & STOPPED session '{session}': unapproved GPU {gpu_line!r}. "
                "Only G4 (RTX PRO 6000 / Blackwell), A100, and H100 are permitted (never L4/T4/CPU)."
            )
        if float(min_vram_gb) > 0.0:
            vram_gb = parse_nvidia_smi_vram_gb(gpu_line)
            if vram_gb is not None and vram_gb < float(min_vram_gb):
                if stop_on_low_vram:
                    self.stop_session(session)
                else:
                    self._unregister_local_session(session)
                raise ColabCapacityError(
                    f"Assigned GPU {gpu_line!r} ({vram_gb:.1f} GB) is below required min_vram_gb={min_vram_gb:.0f} GB; "
                    + ("stopped session." if stop_on_low_vram else "released local adoption.")
                )
        return gpu_line, classify_gpu_tier(gpu_line)

    def ensure_session(
        self,
        session: str,
        *,
        gpu: str = "G4",
        allow_a100_fallback: bool = True,
        min_vram_gb: float = 0.0,
        prefer_g4_upgrade: bool = True,
        prefer_h100: bool = False,
    ) -> tuple[str, str]:
        """Ensure an active, GPU-verified Colab runtime for ``session``."""
        target = gpu.strip().upper()
        if target not in ("G4", "A100", "H100"):
            raise WrongGpuError(f"Requested unapproved GPU {gpu!r}. Use G4, A100, or H100.")
        desired_tier = (
            "H100"
            if (target == "H100" or (target == "G4" and prefer_h100 and float(min_vram_gb) < 75.0))
            else target
        )

        try:
            status = self._invoke(["status", "-s", session], use_worker_config=True, timeout_s=45.0, check=False)
        except ColabAuthError:
            raise
        except ColabRunnerError as exc:
            status = CommandResult(1, "", str(exc))
        if status.returncode == 0 and not matches_session_lost(status.combined):
            try:
                gpu_line, tier = self.verify_gpu_or_abort(session, min_vram_gb=min_vram_gb)
                if desired_tier in ("G4", "H100") and prefer_g4_upgrade and tier != desired_tier:
                    upgraded = self._try_upgrade_to_tier(
                        session, target_tier=desired_tier, min_vram_gb=min_vram_gb
                    )
                    if upgraded is not None:
                        return upgraded
                return gpu_line, tier
            except (ColabSessionLostError, ColabCapacityError):
                self.stop_session(session)

        if self.adopt_existing_session(
            session,
            min_vram_gb=min_vram_gb,
            prefer_accelerator="H100" if desired_tier == "H100" else None,
        ):
            try:
                return self.verify_gpu_or_abort(session, min_vram_gb=min_vram_gb, stop_on_low_vram=False)
            except ColabSessionLostError:
                self._unregister_local_session(session)
            except ColabCapacityError:
                pass

        if desired_tier == "H100":
            candidates: list[tuple[str, bool]] = [("H100", False)]
            if allow_a100_fallback:
                if float(min_vram_gb) >= 75.0:
                    candidates.extend([("G4", False), ("A100", True)])
                else:
                    candidates.extend([("G4", False), ("A100", True), ("A100", False)])
        else:
            candidates = [(target, False)]
            if float(min_vram_gb) >= 75.0:
                if target == "G4" and allow_a100_fallback:
                    candidates.extend([("H100", False), ("A100", True)])
                elif target == "A100":
                    candidates = [("A100", True), ("H100", False)]
            else:
                if target == "G4" and allow_a100_fallback:
                    candidates.extend([("H100", False), ("A100", True), ("A100", False)])
                elif target == "A100":
                    candidates.extend([("A100", True), ("H100", False)])

        last_err: Exception | None = None
        for cand, high_mem in candidates:
            new_cmd = ["new", "-s", session, "--gpu", cand]
            if high_mem:
                new_cmd.append("--high-mem")
            try:
                self._invoke(new_cmd, use_worker_config=True, timeout_s=240.0, check=True)
                return self.verify_gpu_or_abort(session, min_vram_gb=min_vram_gb)
            except ColabAuthError:
                raise
            except WrongGpuError:
                raise
            except ColabCapacityError as exc:
                last_err = exc
                if (cand, high_mem) != candidates[-1]:
                    continue
                raise
            except ColabRunnerError as exc:
                last_err = exc
                low = str(exc).lower()
                if matches_capacity_error(str(exc)):
                    if (cand, high_mem) != candidates[-1]:
                        continue
                    raise ColabCapacityError(str(exc)) from exc
                raise
        assert last_err is not None
        raise last_err

    def _exec_inline(
        self,
        session: str,
        python_code: str,
        *,
        timeout_s: float = 120.0,
        retries: int = 0,
    ) -> CommandResult:
        """Execute a short Python snippet by writing a temp file in ``logs/`` (no shell escaping bugs)."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".py",
            prefix=f"inline_w{self.worker_id}_",
            dir=self.logs_dir,
            delete=False,
        ) as tf:
            tf.write(python_code)
            tmp_path = Path(tf.name)
        try:
            wsl_file = win_to_wsl_path(tmp_path)
            max_attempts = max(0, int(retries)) + 1
            for attempt in range(max_attempts):
                try:
                    return self._invoke(
                        ["exec", "-s", session, "--timeout", str(int(timeout_s)), "-f", wsl_file],
                        use_worker_config=True,
                        timeout_s=timeout_s + 30.0,
                        check=True,
                    )
                except (ColabAuthError, ColabSessionLostError):
                    raise
                except ColabRunnerError as exc:
                    if attempt >= max_attempts - 1 or "timed out" not in str(exc).lower():
                        raise
            raise AssertionError("unreachable")
        finally:
            tmp_path.unlink(missing_ok=True)

    def install_headless_drive_shim(self, session: str, *, drive_root_rel: str | None = None) -> None:
        """Stub ``google.colab.drive.mount`` to use local VM disk (zero real Drive touches)."""
        _assert_safe_drive_rel(drive_root_rel)
        subdirs = ["bundles", "datasets", "checkpoints", "exports", "logs"]
        rel_repr = repr(drive_root_rel or "")
        code = (
            "import os, pathlib, sys, types\n"
            "os.environ.setdefault('COLAB_GPU', '1')\n"
            "base = pathlib.Path('/content/drive/MyDrive')\n"
            "base.mkdir(parents=True, exist_ok=True)\n"
            f"rel = {rel_repr}\n"
            "if rel:\n"
            "    root = base / rel\n"
            "    root.mkdir(parents=True, exist_ok=True)\n"
            f"    for sub in {subdirs!r}:\n"
            "        (root / sub).mkdir(parents=True, exist_ok=True)\n"
            "try:\n"
            "    import google.colab.drive as _gd\n"
            "except Exception:\n"
            "    gc = sys.modules.setdefault('google.colab', types.ModuleType('google.colab'))\n"
            "    _gd = types.ModuleType('google.colab.drive')\n"
            "    gc.drive = _gd\n"
            "    sys.modules['google.colab.drive'] = _gd\n"
            "def _headless_mount(mountpoint='/content/drive', force_remount=False, timeout_ms=120000, readonly=False):\n"
            "    pathlib.Path(mountpoint, 'MyDrive').mkdir(parents=True, exist_ok=True)\n"
            "    print(f'[headless] drive.mount skipped; local workspace at {mountpoint}')\n"
            "_gd.mount = _headless_mount\n"
        )
        self._exec_inline(session, code, timeout_s=120.0, retries=1)

    def _resolve_local_upload_targets(self, upload_paths: Sequence[str]) -> list[Path]:
        resolved: list[Path] = []
        for raw in upload_paths:
            p = Path(raw)
            if any(ch in raw for ch in ("*", "?", "[")):
                parent = p.parent if p.parent != Path("") else FACTORY_ROOT
                matches = sorted(parent.glob(p.name))
                if not matches:
                    raise FileNotFoundError(f"Upload glob matched 0 files: {raw}")
                resolved.extend(matches)
            else:
                if not p.exists():
                    raise FileNotFoundError(f"Upload path missing: {raw}")
                resolved.append(p)
        return resolved

    def upload_inputs(
        self,
        session: str,
        upload_paths: Sequence[str],
        *,
        remote_dir: str,
        drive_root_rel: str | None = None,
    ) -> list[str]:
        """Upload files/dirs to ``remote_dir`` on the VM (and mirror bundles into local VM Drive dir)."""
        _assert_safe_drive_rel(drive_root_rel)
        targets = self._resolve_local_upload_targets(upload_paths)
        if not targets and not drive_root_rel:
            return []

        mkdir_code = f"import pathlib; pathlib.Path({remote_dir!r}).mkdir(parents=True, exist_ok=True)"
        self._exec_inline(session, mkdir_code, timeout_s=120.0, retries=1)

        uploaded: list[str] = []
        for item in targets:
            if item.is_file():
                remote_target = f"{remote_dir.rstrip('/')}/{item.name}"
                file_size = item.stat().st_size
                if file_size > CHUNK_UPLOAD_THRESHOLD_BYTES:
                    self._upload_file_chunked(item, session, remote_dir=remote_dir, remote_target=remote_target)
                else:
                    self._invoke(
                        ["upload", "-s", session, win_to_wsl_path(item), remote_target],
                        use_worker_config=True,
                        timeout_s=1800.0,
                        check=True,
                    )
                uploaded.append(remote_target)
                if drive_root_rel and item.suffix.lower() == ".zip":
                    bundles_dest = f"/content/drive/MyDrive/{drive_root_rel.strip('/')}/bundles/{item.name}"
                    copy_code = (
                        "import pathlib, shutil\n"
                        f"dst = pathlib.Path({bundles_dest!r}); dst.parent.mkdir(parents=True, exist_ok=True)\n"
                        f"shutil.copy2({remote_target!r}, dst)\n"
                    )
                    self._exec_inline(session, copy_code, timeout_s=180.0, retries=1)
            elif item.is_dir():
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    suffix=".zip", prefix=f"up_{item.name}_", dir=self.logs_dir, delete=False
                ) as tf:
                    zip_local = Path(tf.name)
                try:
                    with zipfile.ZipFile(zip_local, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        for child in sorted(item.rglob("*")):
                            if not child.is_file():
                                continue
                            rel = child.relative_to(item)
                            if any(part in ("__pycache__", ".git", ".pytest_cache") for part in rel.parts):
                                continue
                            if child.suffix.lower() in (".pyc", ".pyo"):
                                continue
                            zf.write(child, arcname=rel.as_posix())
                    remote_zip = f"{remote_dir.rstrip('/')}/_{item.name}.zip"
                    remote_extract = f"{remote_dir.rstrip('/')}/{item.name}"
                    self._invoke(
                        ["upload", "-s", session, win_to_wsl_path(zip_local), remote_zip],
                        use_worker_config=True,
                        timeout_s=600.0,
                        check=True,
                    )
                    extract_code = (
                        "import pathlib, zipfile\n"
                        f"dst = pathlib.Path({remote_extract!r}); dst.mkdir(parents=True, exist_ok=True)\n"
                        f"with zipfile.ZipFile({remote_zip!r}, 'r') as zf: zf.extractall(dst)\n"
                        f"pathlib.Path({remote_zip!r}).unlink(missing_ok=True)\n"
                    )
                    self._exec_inline(session, extract_code, timeout_s=180.0)
                    uploaded.append(remote_extract)
                finally:
                    zip_local.unlink(missing_ok=True)
        return uploaded

    def _upload_file_chunked(
        self,
        item: Path,
        session: str,
        *,
        remote_dir: str,
        remote_target: str,
    ) -> None:
        """Split a large file into ``.partXXXX`` chunks, upload with retries, and verify SHA-256 on the VM."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"chunk_{item.stem}_", dir=self.logs_dir))
        part_remotes: list[str] = []
        hasher = hashlib.sha256()
        try:
            part_locals: list[Path] = []
            with item.open("rb") as src:
                idx = 0
                while True:
                    chunk = src.read(CHUNK_UPLOAD_SIZE_BYTES)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    part_local = tmp_dir / f"{item.name}.part{idx:04d}"
                    part_local.write_bytes(chunk)
                    part_locals.append(part_local)
                    part_remotes.append(f"{remote_dir.rstrip('/')}/.{item.name}.part{idx:04d}")
                    idx += 1
            expected_sha = hasher.hexdigest()

            for part_local, part_remote in zip(part_locals, part_remotes):
                last_exc: Exception | None = None
                for attempt in range(1, CHUNK_UPLOAD_MAX_RETRIES + 1):
                    try:
                        self._invoke(
                            ["upload", "-s", session, win_to_wsl_path(part_local), part_remote],
                            use_worker_config=True,
                            timeout_s=600.0,
                            check=True,
                        )
                        last_exc = None
                        break
                    except (ColabAuthError, ColabSessionLostError):
                        raise
                    except ColabRunnerError as exc:
                        last_exc = exc
                        if attempt < CHUNK_UPLOAD_MAX_RETRIES:
                            continue
                        raise
                if last_exc is not None:
                    raise last_exc

            reassemble_code = (
                "import hashlib, pathlib\n"
                f"parts = {part_remotes!r}\n"
                f"dst = pathlib.Path({remote_target!r})\n"
                "dst.parent.mkdir(parents=True, exist_ok=True)\n"
                "h = hashlib.sha256()\n"
                "try:\n"
                "    with dst.open('wb') as out:\n"
                "        for rp in parts:\n"
                "            pp = pathlib.Path(rp)\n"
                "            with pp.open('rb') as inp:\n"
                "                while True:\n"
                "                    buf = inp.read(1024 * 1024)\n"
                "                    if not buf:\n"
                "                        break\n"
                "                    h.update(buf)\n"
                "                    out.write(buf)\n"
                "    actual = h.hexdigest()\n"
                f"    if actual != {expected_sha!r}:\n"
                "        dst.unlink(missing_ok=True)\n"
                f"        raise RuntimeError(f'SHA-256 mismatch for {{dst}}: {{actual}} != {{{expected_sha!r}}}')\n"
                "finally:\n"
                "    for rp in parts:\n"
                "        pathlib.Path(rp).unlink(missing_ok=True)\n"
            )
            self._exec_inline(session, reassemble_code, timeout_s=420.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def release_kernel_vram(self, session: str) -> None:
        """Best-effort release of cached CUDA memory inside ``session`` after a job finishes."""
        code = (
            "import gc\n"
            "gc.collect()\n"
            "try:\n"
            "    import torch\n"
            "    if torch.cuda.is_available():\n"
            "        torch.cuda.empty_cache()\n"
            "except Exception:\n"
            "    pass\n"
        )
        try:
            self._exec_inline(session, code, timeout_s=30.0)
        except Exception:
            pass

    def install_packages(self, session: str, packages: Sequence[str]) -> None:
        """Install optional pip packages on the remote VM."""
        clean = [p.strip() for p in packages if p and p.strip()]
        if not clean:
            return
        self._invoke(
            ["install", "-s", session, *clean],
            use_worker_config=True,
            timeout_s=600.0,
            check=True,
        )

    def _prepare_notebook_copy(self, script_path: Path, job_name: str) -> Path:
        """Copy an ``.ipynb`` into ``logs/`` so ``colab exec`` never litters source repos."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", job_name)
        staged = self.logs_dir / f"{safe}_staged.ipynb"
        shutil.copy2(script_path, staged)
        return staged

    def exec_job(
        self,
        session: str,
        *,
        job_name: str,
        script_path: str | Path,
        env_vars: Mapping[str, str] | None = None,
        max_hours: float = 10.0,
        log_file: Path | None = None,
    ) -> CommandResult:
        """Run a ``.py`` or ``.ipynb`` file in ``session`` while streaming logs."""
        src = Path(script_path)
        if not src.is_file():
            raise FileNotFoundError(f"Job script not found: {src}")

        staged_nb: Path | None = None
        target = src
        if src.suffix.lower() == ".ipynb":
            staged_nb = self._prepare_notebook_copy(src, job_name)
            target = staged_nb

        cmd = [
            "exec",
            "-s",
            session,
            "--timeout",
            str(int(self.exec_idle_timeout_s)),
            "-f",
            win_to_wsl_path(target),
        ]
        for k, v in sorted((env_vars or {}).items()):
            cmd.extend(["--env", f"{k}={v}"])

        log_dest = log_file or (self.logs_dir / f"job_{job_name}.log")
        return self._invoke(
            cmd,
            use_worker_config=True,
            timeout_s=max(60.0, float(max_hours) * 3600.0),
            log_file=log_dest,
            check=True,
        )

    def download_outputs(
        self,
        session: str,
        download_map: Mapping[str, str],
    ) -> list[Path]:
        """Download exact paths, directories, or glob patterns from the VM to Windows."""
        if not download_map:
            return []
        downloaded: list[Path] = []
        patterns = list(download_map.keys())
        expand_code = (
            "import glob, json, pathlib\n"
            f"pats = {patterns!r}\n"
            "out = {}\n"
            "for p in pats:\n"
            "    pp = pathlib.Path(p)\n"
            "    if p.endswith('/') or (pp.exists() and pp.is_dir()):\n"
            "        files = sorted(str(x) for x in pp.rglob('*') if x.is_file())\n"
            "    else:\n"
            "        files = sorted(str(x) for x in glob.glob(p, recursive=True) if pathlib.Path(x).is_file())\n"
            "    out[p] = files\n"
            "print('__DL_JSON__' + json.dumps(out))\n"
        )
        res = self._exec_inline(session, expand_code, timeout_s=120.0)
        mapping: dict[str, list[str]] = {}
        for line in res.stdout.splitlines():
            if "__DL_JSON__" in line:
                payload = line.split("__DL_JSON__", 1)[1].strip()
                mapping = json.loads(payload)
                break

        for remote_pat, local_dest_raw in download_map.items():
            files = mapping.get(remote_pat, [])
            local_dest = Path(local_dest_raw)
            local_dest.mkdir(parents=True, exist_ok=True)
            for remote_file in files:
                dest_file = local_dest / Path(remote_file).name
                self._invoke(
                    ["download", "-s", session, remote_file, win_to_wsl_path(dest_file)],
                    use_worker_config=True,
                    timeout_s=600.0,
                    check=True,
                )
                downloaded.append(dest_file)
        return downloaded
