Status: active
Needs user: no
Updated: 2026-12-20 08:29
Agent: T3 Code, Astra, ColabGPU Live Web Dashboard

## Goal and why
Build a fast, zero-bloat local web dashboard (`http://127.0.0.1:8797`, launched via `.\g4.ps1 dashboard`) so Queen Hora can visually monitor all ColabGPU GPU and High-RAM CPU sessions, active job progress bars, elapsed hours, ETA, live GPU/VRAM/CPU/CU telemetry charts, completed exports ("Just Finished"), and real-time updating logs/milestone feed.

## Current state
- Branch feat/colab-dashboard at 1f289b3 runs on http://127.0.0.1:8797 (PID 39068).
- Verified dc2_top1_gpu1, dc2_top1_cpu2a and dc2_top1_cpu2b on Overview and three rows under Running.
- Chromium at 1440 x 900 opened both CPU logs independently with zero console errors and zero failed requests.
- python -m pytest -q tests/test_dashboard.py tests/test_g4_factory.py passed all 55 tests.

## Next steps
1. Review and merge `feat/colab-dashboard` into `main` when ready.
2. When merged, remove this task file and its `Active tasks` line in `HANDOFF.md`.

## Open problems
None.

## Decisions and lessons
- Colab can report the same default name for both CPU endpoints. Use log headers for local session aliases.
- Match each upload by its remote job path and local chunk directory. Separate jobs can share one ZIP name.
- Default port is `8797` (`DEFAULT_DASHBOARD_PORT = 8797`) because QuantBot (`PID 21400`) owns `127.0.0.1:8787`.
- Set `allow_reuse_address = (os.name != "nt")` on `ThreadingHTTPServer` so Windows raises `WSAEADDRINUSE` instead of co-binding a busy port.
- `.\g4.ps1 dashboard` launches `pythonw.exe` directly via `Win32_Process.Create` (no `cmd.exe /c`) so the server survives shell exit and writes startup/error lines via `--log-file`.
- STRICT READ-ONLY on live factory state: SQLite opened with `?mode=ro` + `PRAGMA query_only = ON`; WSL `colab sessions` / `usage` polled read-only in a background thread (`>= 25s`, `12s` timeout) with graceful `watchdog.log` fallback.
- Real Chrome only (`chrome.exe` / Playwright); never T3 `preview_*`.

## Where to look
- `factory/dashboard/` (`__init__.py`, `__main__.py`, `parsers.py`, `service.py`, `server.py`, `static/index.html`, `static/app.css`, `static/app.js`)
- `g4.ps1` (`dashboard` action, `-Port 8797`, `-NoBrowser`, `-Foreground`, `-FactoryRoot`)
- `tests/test_dashboard.py`
