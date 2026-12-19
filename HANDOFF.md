# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-19 13:49 WIB, WAITING ON G4 ALLOCATION)
- **Resumed after laptop reboot:** WSL2 OAuth `horalixscripts11@gmail.com` (`PlaintextKeyring`, `colab whoami` valid) verified; `2,141.73 CU` balance at `0.00 CU/hr`, `Active assignments: 0` (`112.02 CU` logged prior).
- **Current blocker:** `Worker 1` (`PID 20116`) hit `5` consecutive `HTTP 503` allocation errors (`google-colab-cli 0.8.1` Issue `#273` on `POST /tun/m/assign`, `wait #1 300s` -> `wait #5 1800s`, retrying every `30m` with `0` CU burned). Headless `.chrome-agent-profile` is not signed in to `horalixscripts11@gmail.com` yet (`Sign in` screen verified at `13:48 WIB`).
- **Completed & verified exports (`done=3`, `testzip()` passed on all zips):**
  1. `clipmaker_m6_wave1`: `outputs\clipmaker_m6_wave1\m6_viral_scorer_export_20261219_021252.zip` (`98.99 MB`, `11` entries) + `synthetic_scorecard_tier2.jsonl` (`34.53 MB`).
  2. `metaculus_r2_baserate`: `outputs\metaculus_r2_baserate\05_baserate_export_20261219_022306.zip` (`65.17 MB`, `9` entries, rescued after fixing `05_baserate/` glob).
  3. `quantbot_r2_meta_vol`: `outputs\quantbot_r2_meta_vol\quantbot_meta_vol_export_20261219_024520.zip` (`4.33 MB`, `6` entries, `120 / 120` Optuna trials).
- **Active queue (`pending=4`, `Worker 1` runs `--max-packed-jobs 4 --vram-budget-gb 80`):**
  1. `p=5` `clipmaker_m6_r2_rescue` (`exclusive:m6_rescue`, `24 GB`, `~6–10m` / `< 2–5 CU`) — leak-free `public_val` Tier-2 merge, drops noisy Omni targets, strips `streamer=` meta, distills `FacebookAI/roberta-large` -> `bge-small` INT8 (`Horali/ClipMaker` `466c10f`, `r2_rescue` bundle).
  2. `p=20` `quantbot_r2_deeplob` (`pack_std_ml`, `10 GB`, `154.5 MB` bundle — chunked upload).
  3. `p=22` `quantbot_r2_shock_nlp` (`pack_shock_dc2`, `35 GB`, `QWEN_BATCH_SIZE=64`).
  4. `p=30` `datacrunch2_ensemble` (`pack_shock_dc2`, `20 GB`, `692.1 MB` bundle — chunked upload).
- **Monitoring active:** Scheduled Task `ColabGPU-G4-Watchdog` enabled (5-min check, `0` AI tokens); T3 2h monitor (`scheduled-task:7af08429-83af-4713-b4e4-7199ac6bc07e`) enabled.

## Check / Stop Commands & Logs
- **Status / Usage / Watch / Stop:** `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 watch`, `.\g4.ps1 stop`
- **Logs:** `logs\daemon_w1.log`, `logs\job_<name>.log`, `logs\watchdog.log`

## Next steps
1. Sign `horalixscripts11@gmail.com` into `C:\Users\child\.chrome-agent-profile` once (or connect `1` `G4` in Chrome), then wake `Worker 1` to adopt it and run `clipmaker_m6_r2_rescue` (`~6–10m`).
2. Inspect `outputs\clipmaker_m6_r2_rescue\` (`tier2_5fold_creator_auc`, `tier2_enriched_val_auc`, `public_val_top25_auc`, scaled `taste_weight`).
3. Let `quantbot_r2_deeplob` and Wave 3 (`quantbot_r2_shock_nlp` + `datacrunch2_ensemble`) run cleanly, then benchmark all exports on untouched frozen holdouts.

## Decisions and lessons
- `google-colab-cli 0.8.1` (latest on PyPI) hits Issue `#273` (`HTTP 503` on `POST /tun/m/assign` for `G4`/`A100`/`H100`) even when OAuth (`colab whoami`) is valid; keep `Worker 1` running on `30m` backoff (`0.00 CU/hr`) until signed-in browser allocates `1` `G4` for `wsl/colab_adopt.py`.
- Wave 1 `0.6369` AUC suffered from missing `public_val` Tier-2 merge, 260-clip val-to-train overlap, `0.5278`-AUC Omni targets (`33.5%` placeholder critiques), `streamer=` shortcut, and `0.65` `taste_weight` on only `34` picks. Commit `466c10f` fixes all five.
- Single-PUT uploads > ~100 MB timed out via `google-colab-cli`; commit `226e369` adds `.partXXXX` chunking + SHA-256 check in `factory/colab_runner.py`, and WSL `colab_cli/contents.py` is patched for native `12 MiB` chunked PUTs (`3` retries).
- Warm-VM runs leaked `Qwen3-Omni` VRAM (`61,292 MiB`) in idle kernels; commit `226e369` adds best-effort `release_kernel_vram()`.

## Active tasks
- None.
