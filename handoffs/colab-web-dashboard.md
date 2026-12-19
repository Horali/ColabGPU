Status: active
Needs user: no
Updated: 2026-12-20 06:01
Agent: T3 Code, Orchestrator (Neon), ColabGPU Live Web Dashboard

## Goal and why
Build a fast, zero-bloat local web dashboard (`http://127.0.0.1:8797`, launched via `.\g4.ps1 dashboard`) so Queen Hora can visually monitor all ColabGPU GPU and High-RAM CPU sessions, active job progress bars, elapsed hours, ETA, live GPU/VRAM/CPU/CU telemetry charts, completed exports ("Just Finished"), and real-time updating logs/milestone feed.

## Current state
- Implemented and pushed on branch `feat/colab-dashboard` (worktree `C:\Users\child\.t3\worktrees\ColabGPU\feat-colab-dashboard-bfd860ea58696d58`).
- Live read-only dashboard is running detached at `http://127.0.0.1:8797` (`PID 33696`, auto-resolved root `C:\Users\child\PROJECTS\ColabGPU`, log `%TEMP%\colabgpu_dashboard_8797.log`).
- Port `8787` (QuantBot `PID 21400`) and `Worker 1` (`PID 12528`) were never touched.
- Tests verified: `python -m pytest -q tests/test_dashboard.py tests/test_g4_factory.py` -> `48 passed in 4.05s`.
- Headless Chromium QA (`browser-automation/browser.mjs`) verified live `clipmaker_wave4_m6_vision` (`4,750 / 6,550 clips`, `72.5%`, `6.4h` elapsed, `1.1h` ETA), `G4` session telemetry, active `cpu_highram_sidecar` (`8` vCPU, `51.0 GiB`, `+0.26 CU/hr`), CU arc gauge (`1,979.18 CU`, `12.61 CU/hr`), 4 SVG telemetry charts (`261` samples), `11` verified exports, `40` milestones, live SSE logs, and `0` console errors.

## Next steps
1. Review and merge `feat/colab-dashboard` into `main` when ready.
2. When merged, remove this task file and its `Active tasks` line in `HANDOFF.md`.

## Open problems
None.

## Decisions and lessons
- Default port is `8797` (`DEFAULT_DASHBOARD_PORT = 8797`) because QuantBot (`PID 21400`) owns `127.0.0.1:8787`.
- Set `allow_reuse_address = (os.name != "nt")` on `ThreadingHTTPServer` so Windows raises `WSAEADDRINUSE` instead of co-binding a busy port.
- `.\g4.ps1 dashboard` launches `pythonw.exe` directly via `Win32_Process.Create` (no `cmd.exe /c`) so the server survives shell exit and writes startup/error lines via `--log-file`.
- STRICT READ-ONLY on live factory state: SQLite opened with `?mode=ro` + `PRAGMA query_only = ON`; WSL `colab sessions` / `usage` polled read-only in a background thread (`>= 25s`, `12s` timeout) with graceful `watchdog.log` fallback.
- Real Chrome only (`chrome.exe` / Playwright); never T3 `preview_*`.

## Where to look
- `factory/dashboard/` (`__init__.py`, `__main__.py`, `parsers.py`, `service.py`, `server.py`, `static/index.html`, `static/app.css`, `static/app.js`)
- `g4.ps1` (`dashboard` action, `-Port 8797`, `-NoBrowser`, `-Foreground`, `-FactoryRoot`)
- `tests/test_dashboard.py`
