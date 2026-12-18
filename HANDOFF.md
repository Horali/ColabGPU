# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-18)
- **WSL2 OAuth verified:** `horalixscripts11@gmail.com` (`2,261.46 CU` balance, `Tunnel API: OK`, `google-colab-cli==0.8.1`, `PlaintextKeyring`).
- **24/7 Scheduled Task (`21` tests passing):**
  - `ColabGPU-G4-Worker1` (`PID 50276`, `pythonw.exe` + `CREATE_NO_WINDOW`) survives closing T3/PowerShell with zero Chrome hijack.
  - Fallback chain `G4 -> A100 -> A100 --high-mem -> H100` (`COLAB_CLI_ASSIGN_RETRIES=0`, strict `verify_gpu_or_abort` blocking `L4`/`T4`/CPU), `COLAB_GPU=1`, zero-Drive shim.
  - Anti-abuse `503` cooldown caps at `15m` (`180s -> 360s -> 720s -> 900s`) without consuming job `retries`; transient `colab status` 45s timeouts fall cleanly into `new` allocation / capacity backoff.
- **5-Job Permanent-Value Queue (`~710` CU total, `0.00` CU spent locally):**
  1. `p=10` `clipmaker_m6_wave1` (`~120` CU) — `clipmaker_m6_bundle_r1_g4.zip`, `12,531` Tier-1 rows, `1,604` Tier-2 pairs, native video+audio `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`40 GB` fallback `Qwen/Qwen2.5-Omni-7B`).
  2. `p=15` `metaculus_r2_baserate` (`~110` CU, pending) — `metaculus_ml_bundle_v20261218_r2baserate.zip` (`9.0 MB`), `roberta-large` teacher + 5-seed `bge-small`.
  3. `p=20` `quantbot_r2_deeplob` (`~180` CU, pending) — `quantbot_deeplob_exec_bundle_20261217_135858_8ddfe75.zip` (`154.5 MB`).
  4. `p=22` `quantbot_r2_shock_nlp` (`~150` CU, pending) — `quantbot_shock_nlp_bundle_20261217_131527_3c360b4.zip` (`9.3 MB`), `Qwen2.5-14B` rubric enabled (`6,000` samples).
  5. `p=24` `quantbot_r2_meta_vol` (`~150` CU, pending) — `quantbot_meta_vol_bundle_20261217_100738_25ad925.zip` (`68.0 MB`), `120` Optuna trials.

## Check / Stop Commands & Logs
- Status / Usage / Stop: `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 stop`
- Logs: `logs\daemon_w1.log`, `logs\job_<name>.log`

## Next steps
1. Let `ColabGPU-G4-Worker1` wait out peak `503` contention and auto-run all 5 queued jobs off-peak.
2. When exports land in `outputs\<job>\`, unpack and benchmark on untouched frozen holdouts before enabling live.

## Decisions and lessons
- Peak evening hours trigger `GFE 503` at ~30s across all high-tier pools (`asia-southeast1` Probe A proved `A100-40GB` works off-peak); `900s` backoff prevents anti-abuse flags.
- `clipmaker_m6_wave1` uses native video+audio `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`< 64 GB` VRAM fallback: `Qwen/Qwen2.5-Omni-7B`) in Thinker-only / `disable_talker()` mode, grading each `.mp4` live before immediate deletion.

## Active tasks
- None.
