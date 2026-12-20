Status: active
Needs user: no
Updated: 2026-12-20 14:17
Agent: T3 Code, Orchestrator (Neon Pro), DC2 Takeover Watcher
Touches: CrunchDAO
ScheduledTaskId: scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6

## Goal and why
Monitor the two active DataCrunch #2 `Ultra3` threads every 5 minutes (`freshSession=true` for low tokens). If `Ultra3` hits quota, automatically pause this watcher and take over as a single coordinator using `opencode_api` (`opencode-go/deepseek-v4.1-flash`, `variant: "max"`) so all 4 Round 50 bots ship before `2026-12-20 19:00 +07:00` (`12:00 UTC`).

## Current state (2026-12-20 14:17 WIB)
- All 3 `MetaculusBot` `Ultra3` threads paused (`603b9847`, `b066946f`, `152a9b0c`) to protect `Ultra3` quota; `MetaculusBot` `Astra` (`7379bfa5`) untouched (`completed`).
- Watched DC2 threads (both active, no quota hit yet):
  1. `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa` — `DataCrunch #2 Top-1% Delusional Sprint` (`explore/top1-datacrunch2`, `C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3`). Pushed `2c723e1` (`portfolio_v4` + deploy guards, `26/26`), `daf70f4` (`gbdt_v6`, `15/15`), `d276f1e` (`meta_v6`, `7/7`), plus `neural-v6-r2` done. Running: `submission_v3`, `exp_breakthrough_v7`, `train_g4_wave3`.
  2. `mcp:launch:1161d1b016256de767c79f274089b86a8732c6f2edf0e55da0f210a5d1d77415` — `DC2 4-Bot Cloud Ops & Deploy Readiness Audit` (`explore/dc2-4bot-cloud-ops`, `C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-4bot-cloud--07b4daa88e9ccc35`). Pushed `88415d9` & `0ddb6ac` (`docs/dc2-4bot-deploy-readiness.md`); `4/4` whitelist, `torch=False`, `0.0` drift, `0.075-0.232s`, dual Spearman `0.7321`; `3/4` CrunchDAO slots free, `14:37:40` compute left, `10/10` daily pushes left.
- Live Colab (`horalixscripts11`, `1,919.23 CU`, `10.11 CU/hr`, `3/3` active):
  - `dc2_top1_gpu1` (`id=15`): DONE (`09:18 WIB`, `top1_outputs.zip` `837.17 MB`, `$28.32/wk`, `18.56%` Top-1%).
  - `dc2_top1_gpu2` (`id=16`, `A100 40GB`): running (`tabm_direct_ic_v5_exp` `0.03863`, `tabm_hurdle_ic_v5_exp` `0.03673`, `set_transformer_ic_v5_exp` `split 4/4`).
  - `dc2_top1_cpu2a` (`PID 13692`, WMI-safe): on `split 4`. `dc2_top1_cpu2b` (`PID 38172`, WMI-safe): on `split 2`.
- `xscripts5`: `538.37 CU`, `0.00 CU/hr`, `0` active.
- Last check: `2026-12-20 14:17 WIB — both DC2 threads active, no quota hit.`

## Next steps (on Ultra3 quota hit ONLY)
1. Set `Status: takeover_in_progress` here and call `schedule_task(scheduledTaskId="scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6", enabled=false)`.
2. Gather all commits, CV metrics, and live Colab outputs (`dc2_top1_gpu1`, `gpu2`, `cpu2a`, `cpu2b`). NEVER read archived threads.
3. Keep only verified big gains and deploy blockers; park unfinished speculative R&D below. Leave `MetaculusBot` paused.
4. Delegate heavy coding/merging/testing to `delegate_task` on `providerInstanceId: "opencode_api"`, `model: "opencode-go/deepseek-v4.1-flash"`, `options: {"variant": "max"}` (`DeepSeek V4.1 Flash 1214` max).
5. Merge `explore/dc2-4bot-cloud-ops` (`88415d9`) + verified DC2 winners, merge Colab outputs when done, build 4 diverse zero-torch bots (`Spearman < 0.90`), create the 3 extra CrunchDAO projects, push, verify cloud runs, and select all 4 before `19:00 WIB`.

## Open problems
- None yet.

## Decisions and lessons
- `freshSession: true` keeps each 5-minute check tiny so the main Pro budget lasts until `19:00 WIB`.
- Never write secrets/tokens here. Update only `Last check` when no takeover is needed.
- On Windows, launch long-running Colab drivers via WMI `Win32_Process.Create` so T3 restarts never kill them.

## Where to look
- `C:\Users\child\PROJECTS\ColabGPU\logs\job_dc2_top1_gpu2.log`, `job_dc2_top1_cpu2a.log`, `job_dc2_top1_cpu2b.log`
- `C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-4bot-cloud--07b4daa88e9ccc35\docs\dc2-4bot-deploy-readiness.md`
