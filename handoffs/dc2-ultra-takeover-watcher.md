Status: opus_active
Needs user: no
Updated: 2026-12-20 14:35
Agent: T3 Code, Orchestrator (Neon Pro), DC2 Takeover Watcher
Touches: CrunchDAO
ScheduledTaskId: scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6

## Goal and why
Monitor DataCrunch #2 on `Ultra3` every 5 minutes (`freshSession=true` for low tokens). Use a 2-tier failover cascade so all 4 Round 50 bots ship before `2026-12-20 19:00 +07:00` (`12:00 UTC`):
- **Tier 1 (`active` -> `opus_active`):** When `Ultra3` Gemini hits 5hr quota/capacity, switch `95dce637...` to `Ultra3` Claude Opus 5.5 High (`claude-opus-5-5`, `thought_level: "high"`) and keep this watcher enabled.
- **Tier 2 (`opus_active` -> `takeover_in_progress`):** Only if `Ultra3` Claude Opus 5.5 also hits quota/capacity, pause this watcher and take over as a single coordinator delegating to `opencode_api` (`opencode-go/deepseek-v4.1-flash`, `variant: "max"`).

## Current state (2026-12-20 14:35 WIB)
- All 3 `MetaculusBot` `Ultra3` threads paused (`603b9847`, `b066946f`, `152a9b0c`) to protect `Ultra3` quota; `MetaculusBot` `Astra` (`7379bfa5`) untouched (`completed`).
- Watched DC2 threads (Tier 1 active on `Ultra3` Claude Opus 5.5 High):
  1. `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa` — `DataCrunch #2 Top-1% Delusional Sprint` (`explore/top1-datacrunch2`, `C:\Users\child\.t3\worktrees\CrunchDAO\explore-top1-datacrunch-2aaf51d81067cff3`). Tier 1 switched to `claude-opus-5-5` (`thought_level: "high"`) and resumed (run 61) after `Ultra3` Gemini 5hr quota hit `0%` (`~3h22m` reset); pushed `111f709` + `afdb763` (Wave 3 dispatched); `dc2-merge-cloud-ops-speedups` and `dc2-breakthrough-dedup-fulltail-v7-exec` failed on Gemini quota.
  2. `mcp:launch:1161d1b016256de767c79f274089b86a8732c6f2edf0e55da0f210a5d1d77415` — `DC2 4-Bot Cloud Ops & Deploy Readiness Audit` (`explore/dc2-4bot-cloud-ops`, `C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-4bot-cloud--07b4daa88e9ccc35`). Completed (`88415d9`, `0ddb6ac`, `docs/dc2-4bot-deploy-readiness.md`); `4/4` whitelist, `torch=False`, `0.0` drift, `0.075-0.232s`, dual Spearman `0.7321`; `3/4` slots free, `14:37:40` compute left, `10/10` pushes left.
- Live Colab (`horalixscripts11`, `1,919.23 CU`, `10.11 CU/hr`):
  - `dc2_top1_gpu1` (`id=15`): DONE (`09:18 WIB`, `top1_outputs.zip` `837.17 MB`, `$28.32/wk`, `18.56%` Top-1%).
  - `dc2_top1_cpu2a` (`PID 13692`): DONE & downloaded (`0.04061` 637m OOF IC, stopped).
  - `dc2_top1_gpu2` (`id=16`, `A100 40GB`): on `deepfm_ic_v5_exp` split 3/4 done (`res_gated` done `0.02026`).
  - `dc2_top1_cpu2b` (`PID 38172`): on `641-769` (`54.5m` elapsed).
- `xscripts5`: `538.37 CU`, `0.00 CU/hr`, `0` active.
- Last check: `2026-12-20 14:35 WIB — TIER 1 triggered (Ultra3 Gemini 5hr quota 0%, ~3h22m reset); 95dce637 switched to claude-opus-5-5 (thought_level=high) and resumed (run 61); failed on Gemini quota: dc2-merge-cloud-ops-speedups, dc2-breakthrough-dedup-fulltail-v7-exec (dc2-breakthrough-dedup-fulltail-v7 still running on Gemini, instructed to park); gpu2 deepfm split 3/4 done (res_gated 0.02026), cpu2b on 641-769 (54.5m). Watcher stays ENABLED for Tier 2.`

## Next steps (2-tier failover cascade)
### Tier 1 — On `Ultra3` Gemini 5hr quota/capacity hit (`Status: active` -> `Status: opus_active`)
1. Check `95dce637...` and active non-archived DC2 child subagents for quota/capacity/429/rate-limit/exhausted errors.
2. Call `t3_thread_configure` on `mcp:launch:95dce637884dead5002101de8fd028960cb914338ecec91c9958b464b38b9dfa` with `modelSelection: {"instanceId": "antigravity_antigravity_ultra", "model": "claude-opus-5-5", "options": {"thought_level": "high"}}`.
3. Call `t3_thread_send` on `95dce637...`: state Gemini 5hr quota ran out, list finished vs quota-failed subagents, instruct it to finish high-priority work (`merge-cloud-ops-speedups`, V6 Neural commit, Wave 2/3 merge, 4-bot deploy before `19:00 WIB`), DO NOT spawn Gemini on `Ultra3` (use `claude-opus-5-5` or `claude-sonnet-5-5` with `thought_level: "high"` or execute directly), park non-winning V7, keep `MetaculusBot` paused.
4. Set `Status: opus_active`, update `Last check:`, commit & push this file. **KEEP** `scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6` **ENABLED**.

### Tier 2 — ONLY if `Ultra3` Claude Opus 5.5 also hits quota/capacity (`Status: opus_active` -> `Status: takeover_in_progress`)
1. Set `Status: takeover_in_progress` here, call `schedule_task(scheduledTaskId="scheduled-task:d93bf547-670b-46bc-b0f8-363ebcf119a6", enabled=false)`, commit & push this file.
2. Gather all commits, CV metrics, and live Colab outputs (`dc2_top1_gpu1`, `gpu2`, `cpu2a`, `cpu2b`). NEVER read archived threads.
3. Keep only verified wins and deploy blockers; park unfinished speculative R&D; leave `MetaculusBot` paused.
4. Delegate heavy coding/merging/testing to `delegate_task` on `providerInstanceId: "opencode_api"`, `model: "opencode-go/deepseek-v4.1-flash"`, `options: {"variant": "max"}` (`DeepSeek V4.1 Flash 1214` max).
5. Build 4 diverse zero-torch bots (`Spearman < 0.90`), create the 3 extra CrunchDAO projects, push, verify cloud runs, and select all 4 before `19:00 WIB`.

### Auto-stop (any tier)
- Once all 4 CrunchDAO bots are verified deployed and selected, set `Status: completed` and disable this watcher. After `2026-12-20 19:05 +07:00`, disable this watcher.

## Open problems
- None yet.

## Decisions and lessons
- `freshSession: true` keeps each 5-minute check tiny so the main Pro budget lasts until `19:00 WIB`.
- On `antigravity_antigravity_ultra`, `claude-opus-5-5` uses option `{"thought_level": "high"}` (NOT `effort`).
- Never write secrets/tokens here. Update only `Last check` when no failover is needed.
- On Windows, launch long-running Colab drivers via WMI `Win32_Process.Create` so T3 restarts never kill them.

## Where to look
- `C:\Users\child\PROJECTS\ColabGPU\logs\job_dc2_top1_gpu2.log`, `job_dc2_top1_cpu2a.log`, `job_dc2_top1_cpu2b.log`
- `C:\Users\child\.t3\worktrees\CrunchDAO\explore-dc2-4bot-cloud--07b4daa88e9ccc35\docs\dc2-4bot-deploy-readiness.md`
