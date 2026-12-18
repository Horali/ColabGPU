# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-19)
- **WSL2 OAuth verified:** `horalixscripts11@gmail.com` (`~2,260 CU` balance, `Tunnel API: OK`, `google-colab-cli==0.8.1`, `PlaintextKeyring`).
- **Single-Worker Multi-Job G4 Packer (`Worker 1`):**
  - Default `.\g4.ps1 start` runs 1 worker (`--max-packed-jobs 4 --vram-budget-gb 80`; live `PID 13276` uses `3` until restart) so compatible small jobs share one `G4` VM via isolated per-slot Jupyter kernels (`wsl/colab_adopt.py --clone-from`) instead of fighting Google's 1-heavy-GPU session cap (`Allocation refused` on Worker 2).
  - Packing uses `COLAB_PACK_GROUP` + `COLAB_VRAM_EST_GB` with `25s` Cell 1 stagger, per-slot cleanup without `colab stop`, single-VM CU billing, and `12 GB` VRAM headroom (`effective_budget = min(80, live_vram - 12)`).
  - **Chrome session adoption (`wsl/colab_adopt.py`):** Checks `GET /tun/m/assignments` (`0 CU`) to adopt live Chrome GPUs (`G4` `12.35 CU/hr`).
  - Anti-abuse `503` cooldown caps at `30m` (`5m -> 10m -> 20m -> 30m` via `--capacity-backoff-s 300 --max-capacity-backoff-s 1800`) without consuming job `retries`; regular `exec` script errors keep healthy VMs warm.
- **Headless Background Agent Chrome:**
  - `chrome-devtools` MCP points to `C:\Users\child\.chrome-agent-profile\chrome-devtools-mcp.cmd` (`--userDataDir "C:\Users\child\.chrome-agent-profile" --headless --no-usage-statistics`): lazy launch, zero visible windows, zero Allow popups.
- **6-Job Permanent-Value Queue (`~910` CU un-packed estimate, `pack_std_ml` saves ~3-4x):**
  1. `p=10` `clipmaker_m6_wave1` (`running` on live `G4`, `m6_omni_exclusive`, `75 GB`) — `Qwen/Qwen3-Omni-30B-A3B-Instruct`, `3,998` pure Tier-2 pairs, `8.5h` safe cutoff.
  2. `p=15` `metaculus_r2_baserate` (`pending`, `pack_std_ml`, `12 GB`) — `roberta-large` + 5-seed `bge-small`.
  3. `p=20` `quantbot_r2_deeplob` (`pending`, `pack_std_ml`, `10 GB`) — DeepLOB execution upgrade.
  4. `p=22` `quantbot_r2_shock_nlp` (`pending`, `pack_shock_dc2`, `35 GB`, isolated `transformers<5.0`, `QWEN_BATCH_SIZE=64`) — `Qwen2.5-14B` rubric.
  5. `p=24` `quantbot_r2_meta_vol` (`pending`, `pack_std_ml`, `8 GB`) — 120 Optuna trials.
  6. `p=30` `datacrunch2_ensemble` (`pending`, `pack_shock_dc2`, `20 GB`) — 5-family ensemble (`Horali/CrunchDAO`).

## Check / Stop Commands & Logs
- Status / Usage / Watch / Stop: `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 watch`, `.\g4.ps1 stop`
- Watchdog: Scheduled Task `ColabGPU-G4-Watchdog` runs `pythonw -m factory.watchdog --check` every 5 min (0 AI tokens, reuses 1 `0 MiB` `watchdog_ro` kernel) and appends to `logs\watchdog.log`. T3 2h monitor (`scheduled-task:7af08429-83af-4713-b4e4-7199ac6bc07e`) escalates any issue via `t3_thread_send` to thread `5957342e-d21b-4560-990b-86f28f124b8d` for autonomous repair.
- Logs: `logs\daemon_w1.log`, `logs\job_<name>.log`, `logs\watchdog.log`

## Next steps
1. Let live `Worker 1` (`PID 13276`, already on commit `1c62a76` with `--max-packed-jobs 3 --vram-budget-gb 80`) finish `clipmaker_m6_wave1` and automatically pack `pack_std_ml` (`metaculus_r2_baserate` + `quantbot_r2_deeplob` + `quantbot_r2_meta_vol`).
2. When exports land in `outputs\<job>\`, unpack and benchmark on untouched frozen holdouts before enabling live.

## Decisions and lessons
- Chrome often provisions `G4` during regional CLI `POST /tun/m/assign` `503` waves (`google-colab-cli` Issue #273); `colab_adopt.py` adopts Chrome's live assignment via `GET /tun/m/assignments` (`0 CU`).
- `quantbot_r2_shock_nlp` (`35 GB`, `transformers<5.0`) shares Wave 3 (`pack_shock_dc2`, `55 GB / 80 GB`) only with `datacrunch2_ensemble` (`20 GB`, zero `transformers` import, isolated `/content/datacrunch2_work`).
- Regular notebook/script `exec` errors keep healthy live GPU VMs warm; only `404`/`ColabSessionLostError` tears down the VM.

## Active tasks
- None.
