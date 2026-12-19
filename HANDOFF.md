# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`G4`/`A100`/`H100` ONLY) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## State (2026-12-19 17:53 WIB, FINAL JOB ACTIVE ON G4)
- **Live runtime:** `Worker 1` (`PID 35480`) holds `gpu-g4-s-use5c1-11ma6wga7zpge` (`NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, `12.35 CU/hr`, `~2,112 CU` left).
- **Running job:** `[4]` `quantbot_r2_shock_nlp` (final queued job) passed Cell 1 + Cell 2 (`train=39,825 | val=11,199`), reused all `6,000` cached Qwen rubric rows (`pending=0`), and is running Cell 4 (`deberta-v3-large` -> `bge-small` INT8 distillation).
- **Completed & verified exports (`done=6`, `testzip()` passed on all zips):**
  1. `clipmaker_m6_wave1`: `outputs\clipmaker_m6_wave1\m6_viral_scorer_export_20261219_021252.zip` (`98.99 MB`, `11` entries) + `synthetic_scorecard_tier2.jsonl` (`34.53 MB`).
  2. `metaculus_r2_baserate`: `outputs\metaculus_r2_baserate\05_baserate_export_20261219_022306.zip` (`65.17 MB`, `9` entries, rescued after fixing `05_baserate/` glob).
  3. `quantbot_r2_meta_vol`: `outputs\quantbot_r2_meta_vol\quantbot_meta_vol_export_20261219_024520.zip` (`4.33 MB`, `6` entries, `120 / 120` Optuna trials).
  4. `clipmaker_m6_r2_rescue`: `outputs\clipmaker_m6_r2_rescue\m6_viral_scorer_export_20261219_075836.zip` (`133.8 MiB`, `8` entries, `~4.10 CU`, `public_val_top25_auc=0.6744`, `tier2_enriched_val_auc=0.8505`, `tier2_5fold_creator_auc=0.7675`, `picks_val_auc=0.7778`, `taste_weight=0.235`).
  5. `quantbot_r2_deeplob`: `outputs\quantbot_r2_deeplob\quantbot_deeplob_exec_export_20261219_090242.zip` (`3.26 MiB`, `5` entries, `10.1m`, `~2.08 CU`).
  6. `datacrunch2_ensemble`: `outputs\datacrunch2_ensemble\datacrunch2_submission_20261219_092912.zip` (`9.09 MiB`, `5` entries, `26.5m`, `~2.73 CU`) + `benchmark_report.json`.
- **Active queue (`running=1 pending=0 done=6 failed=0`, `--max-packed-jobs 4 --vram-budget-gb 80`):**
  1. `p=22` `quantbot_r2_shock_nlp` (`running`, `pack_shock_dc2`, `35 GB`, `QWEN_BATCH_SIZE=64`).
- **Monitoring active:** Scheduled Task `ColabGPU-G4-Watchdog` enabled (5-min check, `0` AI tokens); T3 2h monitor (`scheduled-task:7af08429-83af-4713-b4e4-7199ac6bc07e`) enabled.

## Check / Stop Commands & Logs
- **Status / Usage / Watch / Stop:** `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 watch`, `.\g4.ps1 stop`
- **Logs:** `logs\daemon_w1.log`, `logs\job_<name>.log`, `logs\watchdog.log`

## Next steps
1. Let `quantbot_r2_shock_nlp` finish Cell 4 (`deberta-v3-large` -> `bge-small` INT8) and Cell 5 export, then `Worker 1` auto-stops the idle `G4` VM after `5m`.
2. Unpack and benchmark all `7` completed exports on untouched frozen holdouts before enabling live.

## Decisions and lessons
- Warm-VM `pip install -q -e .` from `deeplob` (`/content/quantbot_ml2_work`) shadowed `quantbot.ml.shock_nlp`; `QuantBot` `319b481` uninstalls `quantbot` and clears `sys.meta_path` / `sys.modules` in `04_train_shock_nlp.ipynb` Cell 1.
- `data_feeder.inspect_or_feed` re-enqueued `failed` jobs whenever `feed_hook=True` ran, creating an infinite burn loop; `ColabGPU` `1bfa35a` skips `failed`/`cancelled` by default (`--retry-failed` opts in, `33 passed`).
- Bare `"403"` matched `118403` in `quantbot_r2_deeplob` stdout and triggered false `auth_error` VM teardown; `ColabGPU` `cef2cbe` enforces explicit HTTP status/phrase matching and ignores notebook stdout on `colab exec` failures (`32 passed`).
- `torch.Tensor.device == torch.device("cuda")` is `False` for `cuda:0` tensors; `QuantBot` `6dccdf7` compares `device.type` and wraps tensors safely in `predict_torch_outputs`.
- `google-colab-cli 0.8.1` hits Issue `#273` (`HTTP 503` on `POST /tun/m/assign` for `G4`/`A100`/`H100`); permanent hands-off fix is T3 `playwright` MCP Bridge (`@playwright/mcp --extension --browser chrome --profile-dir-name "Profile 1" --background`) opening `https://colab.research.google.com/notebook?authuser=4#create=true` (`?authuser=4` MUST precede `#`) so `wsl/colab_adopt.py` adopts the VM.
- Wave 1 `0.6369` AUC suffered from missing `public_val` Tier-2 merge, 260-clip val-to-train overlap, `0.5278`-AUC Omni targets (`33.5%` placeholder critiques), `streamer=` shortcut, and `0.65` `taste_weight` on only `34` picks. Commit `466c10f` fixes all five.
- Single-PUT uploads > ~100 MB timed out via `google-colab-cli`; commit `226e369` adds `.partXXXX` chunking + SHA-256 check in `factory/colab_runner.py`, and WSL `colab_cli/contents.py` is patched for native `12 MiB` chunked PUTs (`3` retries).
- Warm-VM runs leaked `Qwen3-Omni` VRAM (`61,292 MiB`) in idle kernels; commit `226e369` adds best-effort `release_kernel_vram()`.

## Active tasks
- None.
