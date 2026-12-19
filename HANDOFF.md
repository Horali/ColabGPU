# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-19, PAUSED)
- **Queue intentionally paused (`0` active Colab sessions, `0.00 CU/hr`, `2,141.73 CU` balance):** safe to restart laptop.
- **Completed & verified exports (`done=3`, `testzip()` passed on all zips):**
  1. `clipmaker_m6_wave1`: `outputs\clipmaker_m6_wave1\m6_viral_scorer_export_20261219_021252.zip` (`98.99 MB`, `11` entries) + `synthetic_scorecard_tier2.jsonl` (`34.53 MB`).
  2. `metaculus_r2_baserate`: `outputs\metaculus_r2_baserate\05_baserate_export_20261219_022306.zip` (`65.17 MB`, `9` entries, rescued after fixing `05_baserate/` glob).
  3. `quantbot_r2_meta_vol`: `outputs\quantbot_r2_meta_vol\quantbot_meta_vol_export_20261219_024520.zip` (`4.33 MB`, `6` entries, `120 / 120` Optuna trials).
- **Remaining paused queue (`pending=3`, `retries=0` each):**
  1. `p=20` `quantbot_r2_deeplob` (`pack_std_ml`, `10 GB`, `154.5 MB` bundle — now uses chunked upload).
  2. `p=22` `quantbot_r2_shock_nlp` (`pack_shock_dc2`, `35 GB`, `QWEN_BATCH_SIZE=64`).
  3. `p=30` `datacrunch2_ensemble` (`pack_shock_dc2`, `20 GB`, `692.1 MB` bundle — now uses chunked upload).
- **Monitoring paused:** Scheduled Task `ColabGPU-G4-Watchdog` is `Disabled`; T3 2h monitor (`scheduled-task:7af08429-83af-4713-b4e4-7199ac6bc07e`) is `enabled: false`.
- **WSL2 OAuth & Chrome:** `horalixscripts11@gmail.com` (`PlaintextKeyring`) persists across reboots. `chrome-devtools` MCP runs headless via `C:\Users\child\.chrome-agent-profile\chrome-devtools-mcp.cmd`.

## Resume / Check / Stop Commands
- **Resume queue:** `Enable-ScheduledTask -TaskName ColabGPU-G4-Watchdog; .\g4.ps1 start -Workers 1 -CuCap 1700` (and re-enable T3 task `scheduled-task:7af08429-83af-4713-b4e4-7199ac6bc07e`).
- **Status / Usage / Watch / Stop:** `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 watch`, `.\g4.ps1 stop`
- **Logs:** `logs\daemon_w1.log`, `logs\job_<name>.log`, `logs\watchdog.log`

## Next steps
1. After laptop restart, unpack and benchmark the 3 completed exports on untouched frozen holdouts before enabling live.
2. When ready to resume the remaining 3 jobs, run the Resume command above (`.\g4.ps1 start` now defaults to `--max-packed-jobs 4` and commit `226e369` chunked uploads + `release_kernel_vram()`).

## Decisions and lessons
- Single-PUT uploads > ~100 MB timed out via `google-colab-cli`; commit `226e369` adds `.partXXXX` chunking + SHA-256 verification in `factory/colab_runner.py`, and WSL `colab_cli/contents.py` is patched for native `12 MiB` chunked Jupyter PUTs (`3` retries).
- Warm-VM runs leaked `Qwen3-Omni` VRAM (`61,292 MiB`) in idle kernels; commit `226e369` adds best-effort `release_kernel_vram()` after completed jobs.
- Chrome often provisions `G4` during regional CLI `POST /tun/m/assign` `503` waves (`google-colab-cli` Issue #273); `wsl/colab_adopt.py` adopts live Chrome GPUs (`0 CU`).
- `quantbot_r2_shock_nlp` (`35 GB`, `transformers<5.0`) packs in `pack_shock_dc2` (`55 GB / 80 GB`) only with `datacrunch2_ensemble` (`20 GB`, zero `transformers` import).

## Active tasks
- None.
