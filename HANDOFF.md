# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab `G4` (`96 GB`, `~8.0` CU/hr) GPU training factory via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-18)
- `google-colab-cli==0.8.1` + `keyrings.alt==5.0.2` (`PlaintextKeyring`) installed and verified in WSL2 `Ubuntu` via `wsl/install_colab_cli.sh`.
- Built autonomous `G4` factory under `factory/`:
  - `factory/queue_db.py`: SQLite WAL queue + CU burn ledger (`queue/g4_factory.sqlite3`).
  - `factory/colab_runner.py`: WSL2 `colab` runner enforcing **strict GPU guard** (`G4`/`A100`/`H100` only; immediately stops `L4`/`T4`/CPU), per-worker `--config`, and zero-Drive `google.colab.drive.mount` shim.
  - `factory/g4_daemon.py`: 24/7 worker loop (`1,700` CU cap, `5` min idle VM auto-stop, `3` retries on 401/404 disconnects).
  - `factory/data_feeder.py` + `factory/catalog.json`: permanent-value catalog (`ClipMaker M6`, `MetaculusBot v4.5`, `QuantBot R2`, `DataCrunch #2`; zero Zindi/DrivenData).
  - `g4.ps1`: Windows entrypoint (`auth`, `whoami`, `usage`, `status`, `feed`, `enqueue`, `start`, `stop`).
- **Needs 1-time user step:** run `.\g4.ps1 auth` to complete Google OAuth once in WSL2 for `horalixscripts11@gmail.com`.

## Next steps
1. User runs `.\g4.ps1 auth` (`10s` one-time browser consent).
2. Run `.\g4.ps1 feed` to prepare/enqueue ready permanent-value bundles, then `.\g4.ps1 start -Workers 1`.

## Decisions and lessons
- Never run `L4`/`T4`; never mount or touch Google Drive `mlbb-bbai-lab`.
- Legacy `colab.ps1` SSH + Cloudflare tunnel stays intact as a manual backup.

## Active tasks
- None.
