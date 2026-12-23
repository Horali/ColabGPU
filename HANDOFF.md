# HANDOFF: ColabGPU

Goal: headless 24/7 Google Colab GPU training factory (`L4` on `xscripts5` by default; `G4`/`A100` only when a job needs it) via `google-colab-cli` in WSL2 `Ubuntu`, plus legacy SSH bridge (`colab.ps1`).
Rules: private repo `Horali/ColabGPU` (`main`), Conventional Commits, zero AI attribution, stage files by name, never commit secrets/queues/models/logs.

## Colab manager (2026-12-23)
- T3 thread `b90c0d34-3caf-45e3-a841-c8582a4138b0` manages all Colab work. Other threads send jobs there, not to "metaculus bot".
- The manager queues the job, checks the run, verifies the outputs, and replies to the thread that sent it (`reply_thread` in the queue JSON).
- A request needs: job name, code ZIP path and SHA-256, data, exact commands, expected outputs, run time, priority, and the reason if it needs `G4`.
- Only the manager edits `queue/*.json` or starts Colab sessions.

## State (2026-12-19 19:28 WIB, ALL 7 JOBS DONE — IDLE, 0.00 CU/hr)
- **Live runtime:** None (`Active assignments: 0`, `0.00 CU/hr`, `2,107.79 CU` remaining, `139.10 CU` logged). `Worker 1` (`PID 35480`) auto-stopped the `G4` VM at `18:09 WIB` (`idle_300s`).
- **Completed & verified exports (`done=7`, `testzip()` passed on all zips):**
  1. `clipmaker_m6_wave1`: `outputs\clipmaker_m6_wave1\m6_viral_scorer_export_20261219_021252.zip` (`98.99 MB`, `11` entries) + `synthetic_scorecard_tier2.jsonl` (`34.53 MB`).
  2. `metaculus_r2_baserate`: `outputs\metaculus_r2_baserate\05_baserate_export_20261219_022306.zip` (`65.17 MB`, `9` entries, `val_brier=0.2122`, `val_meta=+11.61`).
  3. `quantbot_r2_meta_vol`: `outputs\quantbot_r2_meta_vol\quantbot_meta_vol_export_20261219_024520.zip` (`4.33 MB`, `6` entries, `120 / 120` Optuna trials, CPU `p50=0.064 ms`).
  4. `clipmaker_m6_r2_rescue`: `outputs\clipmaker_m6_r2_rescue\m6_viral_scorer_export_20261219_075836.zip` (`133.80 MB`, `8` entries, `~4.10 CU`, `public_val_top25_auc=0.6744`, `tier2_enriched_val_auc=0.8505`, `tier2_5fold_creator_auc=0.7675`, `picks_val_auc=0.7778`, `taste_weight=0.235`).
  5. `quantbot_r2_deeplob`: `outputs\quantbot_r2_deeplob\quantbot_deeplob_exec_export_20261219_090242.zip` (`3.26 MB`, `5` entries, `10.1m`, `~2.08 CU`, blind S2 Hybrid `roc_auc_1s=0.8779`, `roc_auc_5s=0.7978`, `+0.1591` vs R5B, CPU `p50=0.026 ms`).
  6. `datacrunch2_ensemble`: `outputs\datacrunch2_ensemble\datacrunch2_submission_20261219_092912.zip` (`9.09 MB`, `5` entries, `26.5m`, `~2.73 CU`, 637-moon OOF `sharpe_ic=1.3163`, `mean_ic=0.0325`, `hit_rate=90.6%`, holdout `mean_ic=0.0347`) + `benchmark_report.json`.
  7. `quantbot_r2_shock_nlp`: `outputs\quantbot_r2_shock_nlp\shock_nlp_export_20261219_110336.zip` (`28.06 MB`, `5` entries, `12.3m`, `~2.52 CU`, `val_macro_f1=0.7425`, `anchor_rec=91.3%`, `far=0.98%`, `ECE=0.0036`, INT8 `36.56 MB`, CPU `p95=3.35 ms`).
- **Active queue (`pending=0 running=0 done=7 failed=0`):** Idle until Wave 4 upgrades are implemented and queued.
- **Monitoring active:** Scheduled Task `ColabGPU-G4-Watchdog` enabled (5-min check, `0` AI tokens); T3 2h monitor (`scheduled-task:7af08429-83af-4713-b4e4-7199ac6bc07e`) enabled.

## Check / Stop Commands & Logs
- **Status / Usage / Watch / Stop:** `.\g4.ps1 status`, `.\g4.ps1 usage`, `.\g4.ps1 watch`, `.\g4.ps1 stop`
- **Logs:** `logs\daemon_w1.log`, `logs\job_<name>.log`, `logs\watchdog.log`

## Next steps
1. Wave 4 rollout (owned by fresh `Codex Pro 2` `gpt-6.2-sol` thread): unpack/benchmark all `7` exports (CrunchDAO Sunday `12:00 UTC` priority), pack/queue missing R2 specialists (`QuantBot 03_train_macro_regime`, `MetaculusBot 06_train_binary_specialist`), and build/test/queue `DataCrunch #2` v2, `ClipMaker M6` Vision + 10k Whisper, and `QuantBot DeepLOB` v3 calm-regime upgrade.

## Decisions and lessons
- Warm-VM `pip install -q -e .` from `deeplob` (`/content/quantbot_ml2_work`) shadowed `quantbot.ml.shock_nlp`; `QuantBot` `319b481` uninstalls `quantbot` and clears `sys.meta_path` / `sys.modules` in `04_train_shock_nlp.ipynb` Cell 1.
- `data_feeder.inspect_or_feed` re-enqueued `failed` jobs whenever `feed_hook=True` ran, creating an infinite burn loop; `ColabGPU` `1bfa35a` skips `failed`/`cancelled` by default (`--retry-failed` opts in, `33 passed`).
- Bare `"403"` matched `118403` in `quantbot_r2_deeplob` stdout and triggered false `auth_error` VM teardown; `ColabGPU` `cef2cbe` enforces explicit HTTP status/phrase matching and ignores notebook stdout on `colab exec` failures (`32 passed`).
- `torch.Tensor.device == torch.device("cuda")` is `False` for `cuda:0` tensors; `QuantBot` `6dccdf7` compares `device.type` and wraps tensors safely in `predict_torch_outputs`.
- `google-colab-cli 0.8.1` hits Issue `#273` (`HTTP 503` on `POST /tun/m/assign` for `G4`/`A100`/`H100`); permanent hands-off fix is T3 `playwright` MCP Bridge (`@playwright/mcp --extension --browser chrome --profile-dir-name "Profile 1" --background`) opening `https://colab.research.google.com/notebook?authuser=4#create=true` (`?authuser=4` MUST precede `#`) so `wsl/colab_adopt.py` adopts the VM.
- Wave 1 `0.6369` AUC suffered from missing `public_val` Tier-2 merge, 260-clip val-to-train overlap, `0.5278`-AUC Omni targets (`33.5%` placeholder critiques), `streamer=` shortcut, and `0.65` `taste_weight` on only `34` picks. Commit `466c10f` fixes all five.
- Single-PUT uploads > ~100 MB timed out via `google-colab-cli`; commit `226e369` adds `.partXXXX` chunking + SHA-256 check in `factory/colab_runner.py`, and WSL `colab_cli/contents.py` is patched for native `12 MiB` chunked PUTs (`3` retries).
- Warm-VM runs leaked `Qwen3-Omni` VRAM (`61,292 MiB`) in idle kernels; commit `226e369` adds best-effort `release_kernel_vram()`.
- High-RAM CPU concurrency works alongside live `G4` (`2026-12-20` probe): `colab new -s cpu_probe --high-mem` returned `READY` (`8` CPUs, `51.0 GiB` RAM, `+0.26 CU/hr`, `Active assignments: 2`); probe stopped cleanly back to `1` assignment (`12.35 CU/hr`).
- `H100`-first priority (`--prefer-h100`, default on in `g4.ps1 start`, opt out with `-NoPreferH100`) orders `< 75 GB` jobs `H100 -> G4 -> A100 High-RAM -> A100` while keeping `>= 75 GB` jobs (e.g. `ClipMaker`) `G4`-first. Takes effect on next clean `Worker 1` restart.
- Isolated concurrent High-RAM CPU sidecar runner (`.\g4.ps1 run-cpu` / `factory/cpu_runner.py`) runs CPU jobs alongside `G4` using `cpu_worker.json` only and always stops only its own CPU session in `finally`.

## Active tasks
- [Round 51 GPU recovery](handoffs/round51-gpu-recovery.md) — recover the interrupted xscripts5 GPU queue and verify the next export.
- [Wave 4 GPU rollout](../MetaculusBot/handoffs/wave-4-gpu.md) ? jobs 12, 10, 11, 13 and 14 in priority order. Worker 1 adopted A100 High-RAM.
- [ColabGPU Live Web Dashboard](handoffs/colab-web-dashboard.md) — local web UI for GPU/CPU sessions, progress/ETA, telemetry charts, finished exports, and live logs (branch `feat/colab-dashboard`).
- [Priority-2 Domain Base Models Queue](handoffs/priority2-domain-models-queue.md) — holds `domain_fin_news_shock_base_v1` (`f3ac75d`) and `domain_forecasting_base_v1` (`bb96088`), both verified, strictly until DataCrunch #2 Round 50 finishes.
- [DC2 Ultra3 Quota Takeover Watcher](handoffs/dc2-ultra-takeover-watcher.md) — 5-min `freshSession` watcher (`scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6`) to auto-takeover via `opencode_api` DeepSeek 1214 Max if `Ultra3` hits quota before `19:00 WIB`.
