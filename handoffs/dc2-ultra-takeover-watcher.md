Status: takeover_in_progress
Needs user: no
Updated: 2026-12-20 15:12
Agent: T3 Code, Orchestrator (Neon Pro), ColabGPU Operator
Touches: CrunchDAO
ScheduledTaskId: scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6

## Goal and why
Run all remaining DataCrunch #2 Wave 2 + Wave 3 ML training concurrently across 3 Colab Pro accounts (`horalixscripts11`, `xscripts5`, `anwar`) so all 4 Round 50 bots ship before `2026-12-20 19:00 +07:00` (`12:00 UTC`). `Ultra3` exhausted both Gemini and Claude Opus 5.5 at `14:47 WIB`; `95dce637...` is now running Tier 2 (`antigravity` main + `opencode_api` `deepseek-v4.1-flash` `max`).

## Current state (2026-12-20 15:12 WIB)
- All 3 `MetaculusBot` `Ultra3` threads paused (`603b9847`, `b066946f`, `152a9b0c`); `Astra` (`7379bfa5`) untouched.
- Main Sprint thread: `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa` (Tier 2 active).
- Completed & verified local outputs:
  - `dc2_top1_gpu1` (`837.17 MB`, `$28.32/wk`), `dc2_top1_cpu2a` (`176.8 MB`, `0.04061` IC, `$8.31/wk`).
  - `dc2_top1_cpu2b` (`274.1 MB`, `41` entries, `testzip()=None`, `$25.28/wk`, `14.59%` Top-1%, VM stopped).
- **6 Powerhouse VMs Live Across 3 Accounts (`3 GPUs + 3x 8-core 51 GiB High-RAM CPUs`, `0` leaks, all WMI-safe):**
  - `horalixscripts11` (`1,910.10 CU`, `10.11/hr`, `3/3`):
    - `dc2_top1_gpu2` (`id=16`, `A100 40GB`): Wave 2 `catboost_deep_hurdle_v5_exp` done (`0.03661`), now `catboost_deep_hurdle_v5_416` `split 2/4`.
    - `dc2_top1_cpu3a` (`CPU_HIGHRAM 8v/51G`, `PID 45252`): Wave 3 `lgbm_pearson_v6_exp,lgbm_pearson_dro_v6_exp,lgbm_fulltail_v6_exp` (uploading `gpu3.zip`).
    - `dc2_w2b_cpu_h11` (`CPU_HIGHRAM 8v/51G`, `PID 14116`): Wave 2 `lgbm_deep_vfeat_v5_exp,hermite_era_all45_exp,kernel_poly_rbf_v3_exp` (**`SEED_ALL_OK` `134.6s` over GCP!**).
    - Queued `dc2_top1_gpu3` (`id=17`, `p=6`, `A100` behind `gpu2`): backup Wave 3 GPU run.
  - `anwar` (`anwarsahuleka@gmail.com`, `256.38 CU`, `1.58/hr`, `2/3`):
    - `dc2_w3_gpu_anwar` (`T4 15.36 GiB`, `PID 16560`): Wave 3 `res_film_v6_exp,isab_film_v6_exp,realmlp_v6_exp` (uploading `gpu3.zip`).
    - `dc2_w2b_cpu_anwar` (`CPU_HIGHRAM 8v/51G`, `PID 14828`): Wave 2 `xgb_deep_vfeat_v5_exp,xgb_deep_vfeat_v5_416` (uploading `gpu2.zip`).
  - `xscripts5` (`537.53 CU`, `1.32/hr`, `1/3`):
    - `dc2_w3_gpu_x5` (`T4 15.36 GiB`, `PID 15088`): Wave 3 `xgb_pearson_v6_exp,xgb_pearson_dro_v6_416,tabm_compact_v6_exp,tabm_compact_v6_hl260` (GCP seeding now!).
- Last check: `2026-12-20 15:12 WIB — Tier 2 active on 95dce637; 6 powerhouse VMs live across 3 accounts; GCP seeding proven (1.90 GB in 134.6s); cpu2b verified.`

## Next steps
1. Monitor all 6 live VMs (`logs/job_*.log`); if `cpu3a`, `anwar_gpu`, or `anwar_cpu` hit `SSLEOFError` while finishing old uploads, immediately relaunch them with `--seed-from-worker1` (135s GCP seeding!).
2. Notify `95dce637...` as each worker finishes (`testzip()=None`, JSON validated).
3. Start 4-bot CrunchDAO deploy by `17:30 WIB` latest (create 3 extra projects in Chrome, push all 4 zero-torch bots, verify cloud runs, select all 4 before `19:00 WIB`).

## Open problems
- `dc2_top1_cpu3a`, `dc2_w3_gpu_anwar`, and `dc2_w2b_cpu_anwar` are still on legacy ISP uploads (started before `--seed-from-worker1`). Do not interrupt unless one hits `SSLEOFError`.

## Decisions and lessons
- GCP-to-GCP `/files/content/dc2_gpu2/data/*` seeding from `g4_factory_w1` (`14.1 MB/s`, `134.6s` for `1.90 GB`, zero ISP bytes) eliminates `SSLEOFError` completely.
- Always spawn Windows Colab drivers via WMI `Win32_Process.Create`.
- On `run_dc2_concurrent_worker.py`, keep `anwar` isolated under `/home/horali/.colab_accounts/anwar/`. Never log or commit proxy/OAuth tokens.

## Where to look
- `C:\Users\child\PROJECTS\ColabGPU\scripts\run_dc2_concurrent_worker.py`
- `C:\Users\child\PROJECTS\ColabGPU\logs\job_dc2_*.log`
