Status: active
Needs user: no
Updated: 2026-12-20 05:45
Agent: T3 Code, Orchestrator (Neon), ColabGPU Live Web Dashboard

## Goal and why
Build a fast, zero-bloat local web dashboard (`http://127.0.0.1:8787`, launched via `.\g4.ps1 dashboard`) so Queen Hora can visually monitor all ColabGPU GPU and High-RAM CPU sessions, active job progress bars, elapsed hours, ETA, live GPU/VRAM/CPU/CU telemetry charts, completed exports ("Just Finished"), and real-time updating logs/milestone feed.

## Current state
- Factory runs live on `C:\Users\child\PROJECTS\ColabGPU` (`queue/g4_factory.sqlite3`, `logs/watchdog.log`, `logs/daemon_w1.log`, `logs/job_*.log`, `outputs/*/`).
- Active `G4` session runs `Worker 1` (`PID 12528`, job `14 clipmaker_wave4_m6_vision`).
- No web UI exists yet.

## Next steps
1. Inspect `g4.ps1`, `factory/queue_db.py`, `factory/watchdog.py`, `factory/cli.py`, `logs/watchdog.log`, and `logs/job_*.log` (read-only) to design the data model.
2. Build `factory/dashboard/` (Python stdlib `ThreadingHTTPServer` backend + clean single-page dark UI with SSE `/api/stream` + SVG gauges/sparklines, zero Node/npm build step) reading live factory state strictly read-only (`sqlite3 ...?mode=ro`, throttled read-only WSL `colab ls`/`usage` cache with graceful fallback to `watchdog.log`, live log tailing + progress/ETA parsers for Tier-2 clip counts, notebook cells, folds/trials, and time-cap fallbacks).
3. Wire `.\g4.ps1 dashboard [-Port 8787] [-NoBrowser]` to start the dashboard and open `http://127.0.0.1:8787` in real Chrome (`chrome.exe`, never T3 preview).
4. Add `tests/test_dashboard.py`, run `python -m pytest -q tests/test_dashboard.py tests/test_g4_factory.py`, start the server against `C:\Users\child\PROJECTS\ColabGPU` read-only, visually verify via headless browser screenshot + zero console/network errors (`browser-automation` skill), and commit/push to `feat/colab-dashboard`.

## Open problems
None yet.

## Decisions and lessons
- STRICT READ-ONLY on live factory state (`C:\Users\child\PROJECTS\ColabGPU` via `--factory-root` / `COLABGPU_FACTORY_ROOT`, auto-resolving main checkout when run from a git worktree).
- NEVER kill/restart `Worker 1` (`PID 12528`), NEVER write `queue/g4_factory.sqlite3`, NEVER run `colab stop`/`colab new`/`colab exec`, NEVER touch `mlbb-bbai-lab` on Drive.
- Real Chrome only (`chrome.exe` / Playwright); never T3 `preview_*`.

## Where to look
- `g4.ps1`, `factory/queue_db.py`, `factory/watchdog.py`, `factory/cli.py`, `logs/watchdog.log`, `outputs/`.
