Status: takeover_in_progress
Needs user: no
Updated: 2026-12-20 14:47
Agent: T3 Code, Orchestrator (Neon Pro), DC2 Takeover Watcher
Touches: CrunchDAO
ScheduledTaskId: scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6

## Goal and why
Monitor DataCrunch #2 on `Ultra3` every 5 minutes (`freshSession=true`). Use a 2-tier failover cascade so all 4 Round 50 bots ship before `2026-12-20 19:00 +07:00` (`12:00 UTC`):
- **Tier 1 (`active` -> `opus_active`):** On `Ultra3` Gemini 5hr quota/capacity hit, switch `95dce637...` to `Ultra3` Claude Opus 5.5 High (`claude-opus-5-5`, `thought_level: "high"`) and keep this watcher enabled.
- **Tier 2 (`opus_active` -> `takeover_in_progress`):** Only if `Ultra3` Claude Opus 5.5 also hits quota/capacity, pause this watcher and delegate to `opencode_api` (`opencode-go/deepseek-v4.1-flash`, `variant: "max"`).

## Current state (2026-12-20 14:47 WIB)
- All 3 `MetaculusBot` `Ultra3` threads paused (`603b9847`, `b066946f`, `152a9b0c`); `Astra` (`7379bfa5`) untouched (`completed`).
- Watched DC2 threads (Tier 2 active directly on `95dce637...`):
  1. `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa` — `DataCrunch #2 Top-1% Delusional Sprint` (`explore/top1-datacrunch2`, switched directly to `antigravity` `gemini-pro-orchestrator-neon` + `opencode_api` `opencode-go/deepseek-v4.1-flash` `variant: "max"` delegates, resumed run 65). `Ultra3` Gemini & Opus 5.5 exhausted (`~4h50m` reset); watcher disabled; temp watcher delegate cancelled.
  2. `mcp:launch:1161d1b016256de767c79f274089b86a8732c6f2edf0e55da0f210a5d1d77415` — `DC2 4-Bot Cloud Ops` (`completed`, `88415d9`, `0ddb6ac`).
- Live Colab (**FULL `6/6` VMs**, `0` leaks, all WMI-safe, survived T3 restart):
  - `horalixscripts11` (`1,914.25 CU`, `10.11 CU/hr`, `3/3`):
    - `dc2_top1_gpu2` (`id=16`, `A100 40GB`, `g4_daemon 12528`): Wave 2 `isab` `split 4/4` done (next: 6 GBDTs).
    - `dc2_top1_cpu2b` (`PID 38172`, `High-RAM CPU`): **DONE `rc=0`** (`$25.28/wk`, `14.59%` Top-1%), downloading `top1_outputs.zip`.
    - `dc2_top1_cpu3a` (`PID 45252`, `High-RAM CPU 8v/51GiB`): uploading Wave 3 `lgbm_pearson_v6_exp,lgbm_pearson_dro_v6_exp,lgbm_fulltail_v6_exp`.
    - Queued `dc2_top1_gpu3` (`id=17`, `p=6`, `A100` behind `gpu2`): Wave 3 `res_film_v6_exp,isab_film_v6_exp,realmlp_v6_exp` first, then 4 others.
  - `xscripts5` (`537.89 CU`, `1.48 CU/hr`, `3/3`):
    - `dc2_w3_gpu_x5_t4` (`PID 43644`, `T4 15.36GiB`): uploading Wave 3 `xgb_pearson_v6_exp,xgb_pearson_dro_v6_416,tabm_compact_v6_exp,tabm_compact_v6_hl260`.
    - `dc2_w2b_cpu_x5_a` (`PID 23772`, `CPU_STANDARD 2v/12.67GiB`, `0.08/hr`): uploading Wave 2 `hermite_era_all45_exp,kernel_poly_rbf_v3_exp`.
    - `dc2_w2b_cpu_x5_b` (`PID 43124`, `CPU_STANDARD 2v/12.67GiB`, `0.08/hr`): uploading Wave 2 `lgbm_deep_vfeat_v5_exp`.
  - Done: `dc2_top1_gpu1` (`837.17 MB`, `$28.32/wk`), `dc2_top1_cpu2a` (`176.8 MB`, `0.04061` IC, `$8.31/wk`).
- Last check: `2026-12-20 14:47 WIB — TIER 2 active: Ultra3 Gemini & Opus 5.5 exhausted; 95dce637 switched directly to antigravity (gemini-pro-orchestrator-neon) + opencode_api opencode-go/deepseek-v4.1-flash (variant=max) delegates (run 65); watcher disabled (enabled=false); temp watcher delegate cancelled so only 95dce637 edits explore/top1-datacrunch2; FULL 6/6 Colab VMs active & cpu2b rc=0 downloading.`

## Next steps (2-tier failover cascade)
### Tier 1 — On `Ultra3` Gemini 5hr quota/capacity hit (`Status: active` -> `Status: opus_active`)
1. Check `95dce637...` and active non-archived DC2 child subagents for quota/capacity/429/rate-limit/exhausted errors.
2. Call `t3_thread_configure` on `95dce637...` with `modelSelection: {"instanceId": "antigravity_antigravity_ultra", "model": "claude-opus-5-5", "options": {"thought_level": "high"}}`.
3. Call `t3_thread_send` on `95dce637...`: state Gemini 5hr quota ran out, list finished vs quota-failed subagents, instruct it to finish high-priority work (`merge-cloud-ops-speedups`, Wave 2/3 merge, 4-bot deploy before `19:00 WIB`), DO NOT spawn Gemini on `Ultra3` (use `claude-opus-5-5` or `claude-sonnet-5-5` with `thought_level: "high"` or execute directly), park non-winning V7, keep `MetaculusBot` paused.
4. Set `Status: opus_active`, update `Last check:`, commit & push this file. **KEEP** `scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6` **ENABLED**.

### Tier 2 — ONLY if `Ultra3` Claude Opus 5.5 also hits quota/capacity (`Status: opus_active` -> `Status: takeover_in_progress`)
1. Set `Status: takeover_in_progress`, disable `scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6`, commit & push this file.
2. Gather all commits, CV metrics, and Colab outputs (`gpu1`, `gpu2`, `cpu2a`, `cpu2b`, `cpu3a`, `x5_t4`, `x5_a`, `x5_b`, `gpu3`). NEVER read archived threads.
3. Delegate heavy coding/merging/testing to `delegate_task` on `providerInstanceId: "opencode_api"`, `model: "opencode-go/deepseek-v4.1-flash"`, `options: {"variant": "max"}`.
4. Build 4 diverse zero-torch bots (`Spearman < 0.90`), create the 3 extra CrunchDAO projects, push, verify cloud runs, and select all 4 before `19:00 WIB`.

### Auto-stop (any tier)
- Once all 4 CrunchDAO bots are verified deployed and selected, set `Status: completed` and disable watcher. After `2026-12-20 19:05 +07:00`, disable watcher.

## Open problems
- `xscripts5` refuses extra `L4` (1-GPU cap) and `--high-mem` CPU (`HTTP 503` ToS/capacity), but allows `2x` `CPU_STANDARD` (`2 vCPU / 12.67 GiB`, `0.08 CU/hr`).

## Decisions and lessons
- `freshSession: true` keeps 5-min checks tiny. On `Ultra3`, `claude-opus-5-5` uses `{"thought_level": "high"}`.
- Launch long-running Windows Colab drivers via WMI `Win32_Process.Create` so T3 restarts never kill them (verified at `14:44 WIB`).

## Where to look
- `C:\Users\child\PROJECTS\ColabGPU\logs\job_dc2_top1_gpu2.log`, `job_dc2_top1_cpu2b.log`, `job_dc2_top1_cpu3a.log`, `job_dc2_w3_gpu_x5_t4.log`, `job_dc2_w2b_cpu_x5_a.log`, `job_dc2_w2b_cpu_x5_b.log`
- `C:\Users\child\PROJECTS\ColabGPU\scripts\run_dc2_concurrent_worker.py`
