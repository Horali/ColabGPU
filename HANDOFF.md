# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-18)
- **WSL2 OAuth verified:** `horalixscripts11@gmail.com` (`2,261.46 CU` balance, `Tunnel API: OK`, `google-colab-cli==0.8.1`, `PlaintextKeyring`).
- **24/7 Daemon & Fallback (`20` tests passing):**
  - `g4.ps1 start` launches persistent Scheduled Task `ColabGPU-G4-Worker1` (`pythonw.exe` + `CREATE_NO_WINDOW`, survives closing T3/PowerShell).
  - `factory/colab_runner.py` + `wsl/colab_env.sh`: single-shot (`COLAB_CLI_ASSIGN_RETRIES=0`) fallback `G4 -> A100 -> A100 --high-mem -> H100`, strict `verify_gpu_or_abort` (never `L4`/`T4`/CPU), zero-Drive `google.colab.drive.mount` shim, `--timeout 0`, `COLAB_GPU=1`.
  - `factory/queue_db.py` + `factory/g4_daemon.py`: non-fatal `180s -> 240s -> 300s` `503` capacity backoff via `requeue_without_retry_penalty()` (`retries` unchanged).
- **Wave 1 Queued (`clipmaker_m6_wave1`, `explore/m6-viral-clip-scorer` `852caad`):**
  - Harvested locally (`0` CU): `9,630` Twitch (`47` ch) + `2,901` YouTube (`14` ch) = `12,531` kept rows (`9,931` train / `1,014` val / `1,586` holdout), `1,604` Tier-2 pairs (`38` ch).
  - Verified bundle `dist/colab_bundles/clipmaker_m6_bundle_r1_g4.zip` (`0` holdout leakage; raw dumps isolated in `raw_cache/`).
  - `train_m6_teachers.py` auto-downshifts `Qwen2.5-32B` -> `Qwen2.5-14B` on `< 60 GB` VRAM (`A100-40GB` verified in Probe A).
- **Live Snapshot (`13:49 UTC`):** `ColabGPU-G4-Worker1` (`PID 51252`) is running cleanly in `180s` `503` capacity backoff (`pending=1 retries=0`, `0.00 CU` burned) and will auto-claim the next free `G4`/`A100`/`H100` slot.

## Check / Stop Commands & Logs
- Status: `powershell -ExecutionPolicy Bypass -File .\g4.ps1 status`
- Balance / burn: `powershell -ExecutionPolicy Bypass -File .\g4.ps1 usage`
- Stop cleanly: `powershell -ExecutionPolicy Bypass -File .\g4.ps1 stop`
- Logs: `logs\daemon_w1.log`, `logs\job_clipmaker_m6_wave1.log`

## Next steps
1. Monitor `clipmaker_m6_wave1` progress once off-peak `G4`/`A100`/`H100` capacity allocates.
2. Pack & enqueue Wave 2 bundles locally (`0` CU): `QuantBot R2` (`02_train_deeplob_exec`, `01_train_crypto_meta_vol`, `04_train_shock_nlp`) + `MetaculusBot v4.5` (`06_train_binary_specialist`).

## Decisions and lessons
- Never run `L4`/`T4`/CPU; never run `colab drivemount` or touch `mlbb-bbai-lab`.
- Standard `--gpu A100` provisions `NVIDIA A100-SXM4-40GB` (`40 GB` VRAM), so `< 60 GB` runs use `Qwen2.5-14B` to avoid CPU offload.
- Peak hours can return HTTP `503` across all high-tier GPUs; gentle non-fatal `180s–300s` backoff avoids anti-abuse flags and preserves `retries`.

## Active tasks
- None.
