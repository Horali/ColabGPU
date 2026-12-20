Status: takeover_in_progress
Needs user: no
Updated: 2026-12-20 16:07
Agent: T3 Code, Orchestrator (Neon Pro), ColabGPU Operator
Touches: CrunchDAO
ScheduledTaskId: scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6

## Goal and why
Run all remaining DataCrunch #2 Wave 2 + Wave 3 ML training concurrently across 3 Colab Pro accounts (`horalixscripts11`, `xscripts5`, `anwar`) so all 4 Round 50 bots ship before `2026-12-20 19:00 +07:00` (`12:00 UTC`). `Ultra3` exhausted both Gemini and Claude Opus 5.5 at `14:47 WIB`; `95dce637...` is running on `codex_pro3` `gpt-6.3-astra`.

## Current state (2026-12-20 16:07 WIB)
- All 3 `MetaculusBot` `Ultra3` threads paused (`603b9847`, `b066946f`, `152a9b0c`); `Astra` (`7379bfa5`) untouched.
- Main Sprint thread: `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa`.
- Completed & verified local outputs:
  - `dc2_top1_gpu1` (`837.17 MB`, `$28.32/wk`), `dc2_top1_cpu2a` (`176.8 MB`, `0.04061` IC, `$8.31/wk`).
  - `dc2_top1_cpu2b` (`274.1 MB`, `41` entries, `testzip()=None`, `$25.28/wk`, `14.59%` Top-1%, VM stopped).
- **6 Active VMs Across 3 Accounts (`3 GPUs + 3x 8-core 51 GiB High-RAM CPUs`, `0` leaks, all WMI-safe):**
  - `horalixscripts11` (`1,901.68 CU`, `10.11/hr`, `3/3`):
    - `dc2_top1_gpu2` (`id=16`, `A100 40GB`): 12 Wave 2 families done (incl. `catboost_multiclass3=0.03935`, `tabm_direct_ic=0.03863`, `xgb_deep_vfeat=0.03791`); now `lgbm_deep_vfeat_v5_exp` (`ETA 16:50–17:05 WIB`).
    - `dc2_top1_cpu3a` (`CPU_HIGHRAM 8v/51G`, `PID 45252`): Wave 3 `lgbm_pearson_v6_exp` split 4/4 done (`ETA 17:50–18:10 WIB`, Round 51).
    - `dc2_w2b_cpu_h11` (`CPU_HIGHRAM 8v/51G`, `PID 14116`): Wave 2 `lgbm_deep_vfeat_v5_exp` split 4/4 hit `0.04664` (`ETA 16:30–16:40 WIB`).
    - Queued `dc2_top1_gpu3` (`id=17`, `p=6`, `A100` behind `gpu2`): backup Wave 3 GPU run.
  - `anwar` (`anwarsahuleka@gmail.com`, `254.79 CU`, `1.58/hr`, `2/3`):
    - `dc2_w3_gpu_anwar` (`T4 15.36 GiB`, `PID 16560`): Wave 3 `res_film_v6_exp` split 4/4 done (`ETA 17:20–17:40 WIB`, Round 51).
    - `dc2_strict_fresh_v8` (`CPU_HIGHRAM 8v/51G`, WMI `PID 7920`, remote `pid=3726`): overlay SHA-256 `e6e54e81f019991d399230bdc9b1de78bbdc0b5af9f86bcb50d1f82564fd6744` verified, GCP-seeded `gpu3` (`34.5s`, `55.2 MB/s`), `4` threads, `FRESH_V8_RAM_LIMIT_MB=6500`, `ETA 16:20–16:35 WIB`, outputs `C:\Users\child\PROJECTS\ColabGPU\outputs\dc2_strict_fresh_v8\`.
    - `dc2_w2b_cpu_anwar` (`PID 37716` / `anwar_w2b_cpu`): **STOPPED** cleanly (100% duplicate of finished `dc2_top1_gpu2` XGBoost families), freeing `1` `anwar` slot.
  - `xscripts5` (`536.48 CU`, `1.32/hr`, `1/3`):
    - `dc2_w3_gpu_x5` (`T4 15.36 GiB`, `PID 15088`): Wave 3 `xgb_pearson_v6_exp` split 3/4 done (`ETA 18:20–19:00 WIB`, Round 51).
- Last check: `2026-12-20 16:07 WIB — dc2_strict_fresh_v8 running (pid=3726, GCP seed 34.5s); duplicate dc2_w2b_cpu_anwar stopped (anwar 2/3); Queen Hora set 17:00 WIB hard deploy start.`

## Next steps
1. Enforce Queen Hora's **`17:00 WIB` hard deploy start** (keep high-value final gains running until `16:50–17:00 WIB`, skip slow paper checks/3h TabM validation, deploy `slot0` on `horali-g4-v1` first keeping run `149186` as fallback, then Slots 3, 4, 2 before `19:00 WIB`).
2. As soon as `C:\Users\child\PROJECTS\ColabGPU\outputs\dc2_strict_fresh_v8\completion_report.json` appears (or `job_dc2_strict_fresh_v8.log` finishes/fails), immediately message `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa` with exit status, SHA-256 hashes, peak RSS, and the 5 fixed fold ICs (`stack_ridge` vs `base_inf`).
3. Notify `95dce637...` immediately as `dc2_w2b_cpu_h11` (`ETA 16:30–16:40 WIB`) and `dc2_top1_gpu2` (`ETA 16:50–17:05 WIB`) finish (`testzip()=None`, JSON validated).

## Open problems
- Wave 3 jobs (`dc2_w3_gpu_anwar`, `dc2_top1_cpu3a`, `dc2_w3_gpu_x5`) finish after `17:00 WIB`; keep them for Round 51 without blocking Round 50 deployment.

## Decisions and lessons
- GCP-to-GCP `/files/content/dc2_gpu2/data/*` seeding from `g4_factory_w1` (`14.1 MB/s`, `134.6s` for `1.90 GB`, zero ISP bytes) eliminates `SSLEOFError` completely.
- Always spawn Windows Colab drivers via WMI `Win32_Process.Create`.
- On `run_dc2_concurrent_worker.py`, keep `anwar` isolated under `/home/horali/.colab_accounts/anwar/`. Never log or commit proxy/OAuth tokens.

## Where to look
- `C:\Users\child\PROJECTS\ColabGPU\scripts\run_dc2_concurrent_worker.py`
- `C:\Users\child\PROJECTS\ColabGPU\logs\job_dc2_*.log`
