# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-18)
- **WSL2 OAuth verified:** `horalixscripts11@gmail.com` (`2,261.46 CU` balance, `Tunnel API: OK`, `google-colab-cli==0.8.1`, `PlaintextKeyring`).
- **24/7 Scheduled Tasks (`Worker 1 + Worker 2`):**
  - `ColabGPU-G4-Worker1` + `ColabGPU-G4-Worker2` (`pythonw.exe` + `CREATE_NO_WINDOW`) run both Colab Ultra slots in parallel with `15s` startup stagger.
  - Worker 1 strictly guards `80 GB+` (`G4 -> A100 --high-mem (80GB) -> H100`, rejecting `40 GB` A100s) for `clipmaker_m6_wave1`; Worker 2 prefers Wave 2 (`40 GB`-capable) jobs first (`prefer_low_vram_first=True`) and uses `G4 -> A100 -> A100 --high-mem -> H100`.
  - **Chrome session adoption (`wsl/colab_adopt.py`):** Workers check `GET /tun/m/assignments` (`0 CU`) to adopt unclaimed live Chrome GPUs (`G4` `12.35 CU/hr`) without calling `POST /tun/m/assign` or killing Chrome VMs.
  - Anti-abuse `503` cooldown caps at `30m` (`5m -> 10m -> 20m -> 30m` via `--capacity-backoff-s 300 --max-capacity-backoff-s 1800`) without consuming job `retries`; transient `colab status` 45s timeouts fall cleanly into `new` allocation / capacity backoff.
- **5-Job Permanent-Value Queue (`~730` CU total, `0.00` CU spent locally):**
  1. `p=10` `clipmaker_m6_wave1` (`~140` CU) — `clipmaker_m6_bundle_r1_g4.zip`, `12,531` Tier-1 rows, `3,998` pure `>=5x/<=0.25x` round-robin Tier-2 pairs (`38` channels), strict `80 GB+` (`COLAB_MIN_VRAM_GB=75`, `M6_ALLOW_40GB_OMNI_FALLBACK=0`) for `Qwen/Qwen3-Omni-30B-A3B-Instruct` with `8.5h` safe cutoff.
  2. `p=15` `metaculus_r2_baserate` (`~110` CU, pending) — `metaculus_ml_bundle_v20261218_r2baserate.zip` (`9.0 MB`), `roberta-large` teacher + 5-seed `bge-small`.
  3. `p=20` `quantbot_r2_deeplob` (`~180` CU, pending) — `quantbot_deeplob_exec_bundle_20261217_135858_8ddfe75.zip` (`154.5 MB`).
  4. `p=22` `quantbot_r2_shock_nlp` (`~150` CU, pending) — `quantbot_shock_nlp_bundle_20261217_131527_3c360b4.zip` (`9.3 MB`), `Qwen2.5-14B` rubric enabled (`6,000` samples).
  5. `p=24` `quantbot_r2_meta_vol` (`~150` CU, pending) — `quantbot_meta_vol_bundle_20261217_100738_25ad925.zip` (`68.0 MB`), `120` Optuna trials.

## Check / Stop Commands & Logs
- Status / Usage / Stop: `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 stop`
- Logs: `logs\daemon_w1.log`, `logs\job_<name>.log`

## Next steps
1. Let `ColabGPU-G4-Worker1` (`ClipMaker M6` `80 GB+`) and `ColabGPU-G4-Worker2` (`Metaculus` + `QuantBot`) wait out peak `503` contention and auto-run all 5 queued jobs off-peak.
2. When exports land in `outputs\<job>\`, unpack and benchmark on untouched frozen holdouts before enabling live.

## Decisions and lessons
- Chrome often provisions `G4` during regional CLI `POST /tun/m/assign` `503` waves (`google-colab-cli` Issue #273); `colab_adopt.py` adopts Chrome's live assignment via `GET /tun/m/assignments` safely without conflicting between Worker 1 and Worker 2 (`--peer-config`).
- `clipmaker_m6_wave1` uses native video+audio `Qwen/Qwen3-Omni-30B-A3B-Instruct` strictly on `80 GB+` GPUs (`COLAB_MIN_VRAM_GB=75`, `M6_ALLOW_40GB_OMNI_FALLBACK=0`, zero `Qwen2.5` downgrade), grading live `.mp4` clips up to `M6_TIER2_MAX_HOURS=8.5` before immediate deletion.
- Regular notebook/script `exec` errors keep healthy live GPU VMs warm instead of terminating them; only true `404`/`ColabSessionLostError` tears down the VM.

## Active tasks
- None.
