Status: active
Needs user: no
Updated: 2026-12-26 03:23
Agent: T3 Code, Gemini 4 Neon (High), thread b90c0d34 (Colab manager)
Touches: CrunchDAO

## Goal and why
Manage and verify Round 51 DataCrunch and domain base-model jobs across `anwar` and `xscripts5` Colab accounts cleanly.

## Current state
All queues are idle (`0` active assignments, `0.00 CU/hr`; balances `xscripts5` `477.03 CU`, `anwar` `152.06 CU`).

- **`dc2_r51_w4_n_calendar_v2` (first priority) — DONE, VERIFIED, SENT (`03:23`):** `RESULT N_calendar: PASS` (`exit code 0`, `31.25 min`, `~1.89 CU`) on `anwar` L4 (`12` usable cores, `cpu.max = max 100000`, `51.43 GiB` free RAM, `CUDA_VISIBLE_DEVICES=""`, `torch 2.7.1+cu126 cuda_available=False`). `parallel fits 30, serial fits 0` (avg `41.0 s`/fit, `1.2 s`/forecast; `5/5` cases PASS: `whitelist`, `install`, `submission_run`, `cloud_run` 354 moons 791–1144, `next_week` 1145). Verified `outputs/dc2_r51_w4_n_calendar_v2/n_calendar_v2_result.zip` (`66,718 B`, SHA-256 `4700e1b8...`, `398` entries) and sent to TOP 1 PERCENTT. Nothing sent to Dot. `anwar_l4` stopped cleanly (`03:22`). Note: `train.log` grew to 139 MB from pip resolver output, which stalled `run_x5_overnight_queue.py`'s 64 KB log streamer after `rc=0`; downloaded the verified outputs directly, stopped `anwar_l4`, and marked the queue `done`.
- **`xscripts5` idle:** `477.03 CU`, `0` active assignments. `N-REFIT13` is closed; TPU search stopped.
- **Job A (`dc2_r51_w4_l_ordtarget_f01_v2`) — DONE, VERIFIED, SENT (`21:04`):** `rc=0`, `28.46 min`, peak `1.37 GiB` on `anwar_cpu2`. Verified `raw_outputs.zip` (`0e72c91c...`, 522,382 rows) and `run_complete.json` (`cbb6207d...`); sent to TOP 1 PERCENTT.
- **Job 1 optional (`dc2_r51_w4_lambdamart_f01`) — DONE, VERIFIED, SENT (`21:50`):** reused warm `anwar_cpu2`, `rc=0`, `7.39 min`, peak `0.65 GiB`, `fit_count=4`. Verified `raw_outputs.zip` (`ab91c542...`) and `run_complete.json` (`c7adbd20...`); sent to TOP 1 PERCENTT. `UTIL-TOP6-01` left out (missed `22:00 WIB` cutoff).
- **Job B (`dc2_r51_w4_l_leafmonth_f01_v2`) — DONE, VERIFIED, SENT & CLOSED (`22:49`):** `rc=0`, `18.79 min`, peak `1.48 GiB` on `xscripts5`. Verified `raw_outputs.zip` (`f6220c47...`) and `run_complete.json` (`681447e2...`); received, verified, and scored by TOP 1 PERCENTT before `24:00 WIB`. VM stopped cleanly (`23:52`, `477.03 CU`).
- **Account rule & balances (2026-12-25 19:35):** spend CU on **`xscripts5` (`477.03 CU`) first** over `anwar` (`153.95 CU`); use `anwar` only when `xscripts5` cannot allocate the tier, a single run exceeds `xscripts5`'s ~4 h cap, or a warm `anwar` VM already holds `/content/dc2_dev_only`. `L4` stays default for GPU jobs.

- **Slot N real-data CPU check (`dc2_r51_w4_n_cpu_job`) — DONE, VERIFIED, SENT (`14:42`):** ran on `ColabGPU-X5-CPU2` (`xscripts5` Standard CPU after `--high-mem` 503: 2 vCPUs, 12.67 GiB RAM, `~0.14 CU` total). Package `n_cpu_job_v1.zip` (`191c3287...`), `rc=0`, `53.47 min` (`train=3084.1 s`, `infer133..145=3.7–5.2 s`, `compare=3.5 s`). Exact match: `rows=31755`, `keys_equal=true`, `max_difference=0.0`, all 13 monthly correlations `1.0`, all 5 seed weight files `max_difference=0.0`. Verified `outputs/dc2_r51_w4_n_cpu_job/n_cpu_job_result.zip` (`213,638 B`, SHA-256 `0190bb7d...`) and sent with `compare.json` to TOP 1 PERCENTT. `ColabGPU-X5-CPU2` is in `scripts/resume_workers.py`.

- **Live-bot Slot X (`dc2_r51_w4_x_cpu_live`) — DONE, VERIFIED, SENT (`10:02`):** `rc=0`, `51.3 min` (`2026-12-24 23:48:00`–`2026-12-25 00:39:07 UTC`), 12 vCPUs / 8 threads, `CUDA_VISIBLE_DEVICES=""`. F0 `fit_s=443.666`, peak `1689.2 MB`, `compare.json` `go=true` (`monthly_corr_mean=0.9729`, `min=0.9634`); F1 `819.584 s`, `2939.1 MB`; F2 `1172.697 s`, `4214.5 MB`. Local folder `outputs/dc2_r51_w4_x_cpu_live/partial/`: `oof_x_cpu_job_result.zip` (`9,744,400 B`, SHA-256 `9bfe7769...`, 783/783 entries verified vs `oof_SHA256SUMS.json`), 14/14 standalone files and 3x19 model files verified. No score computed; nothing sent to Dot.
- **Six L4 F01 research models — ALL DONE, VERIFIED, SENT (`10:02`):** `a4_feature_tokens01` (1.03 min), `xport01` (1.69 min), `pcond01` (1.36 min), `wkexp01` (1.22 min), `baglaw01` (0.85 min), `episode01` (0.99 min). All `rc=0` on `anwar` L4, 522,382 finite rows in `raw_outputs.zip`, `prefit.json` extracted and hash-verified alongside `benchmark_report.json` and `checkpoint/checkpoints.tar` (all tar members verified). Detached start/finish UTCs, stage index SHAs, and return hashes sent to TOP 1 PERCENTT (`mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf`).
- **News model (`domain_news_l4`) — DONE, DEPLOYABLE ARTIFACTS ASSEMBLED & VERIFIED:** trained `rc=0` (`02:44`, 421 min, all release gates passed; black swan recall 97%, rate/tariff recall 79%, macro F1 0.564, FAR 1.3%, vol/direction weak so `domain_forecast_l4` stays `on_hold`). When the `anwar_l4` queue emptied at `07:42:53`, the worker auto-stopped the VM at `07:43:01` while `ColabGPU-Anwar-News` was at `54/75` parts. Assembled and SHA-256 verified in `outputs/domain_news_l4/assembled/`: full `raw_outputs.zip` (`59,481,508 B`, SHA-256 `b5bfe78a...`, all 17 files including INT8/FP32 ONNX, `rust_vocab.json`, student ckpt, calibration, OOFs, Qwen heads) and `qwen3_8b_lora_adapter_model.safetensors` (`61,378,704 B`, SHA-256 `79d8c749...`). Missing: 21 of 69 parts of the 1.74 GB DeBERTa teacher `model.safetensors`.
- **Finished side tasks cleaned up:** removed `ColabGPU-Anwar-News` and `ColabGPU-Anwar-CPU2Side` Scheduled Tasks and cleared `HELPERS = {}` in `scripts/resume_workers.py`.
- **Automatic start after sign-in (`ColabGPU-Resume`):** runs `scripts/resume_workers.py` 1 min after logon (`logs/resume_workers.log`), mutex-protected, starts only queues with `pending`/`running` jobs, never retries jobs at max attempts (`resume_only`), enforces `--gpu-tier l4`. Disable with `Disable-ScheduledTask ColabGPU-Resume`.
- **Closed / kept from earlier rounds:** `dc2_r51_x_heads_f01_t4` (`run2` + `resume`) closed for good; keep saved files (`outputs/dc2_r51_x_heads_f01_t4_run2/result/run` and `outputs/dc2_r51_x_heads_f01_t4_resume/partial_result/run`). Keep `outputs/dc2_r51_w4_trial10_cpu/checkpoint`, C4 pilot checkpoint, `dc2_r51_w4e_gpu_eb_leaf_cb_xgb`, and `dc2_r51_w6_neural_native_pilot_tf32fix` untouched. Wave 5 scores after moon 513 and `fair_resgated` scores must never be sent where Dot can read them. All Wave 4 CPU jobs (`ex_lgb`, `ex_xgb`, `l_original`, `fixed_x_f0_cpu`, `trial10_restore`, `trial10_parity364`, `q_scale_synthetic`, `q_f1_cont`, `fixed_x_f0_cpu_import`) and slot N acceptance test are done and sent.

## Next steps
1. Wait for new packages from TOP 1 PERCENTT or instructions from Queen Hora / DOT THINGS (`domain_forecast_l4` stays `on_hold`).
2. Before running a background part-copy beside a queue worker, hold the VM until the copy finishes (e.g., sentinel file or queue hold job) so auto-shutdown does not cut off remaining parts.

## Open problems
- 21 of 69 parts of `domain_news_l4` DeBERTa teacher raw weights (`model.safetensors`, 1.74 GB) were lost on VM auto-shutdown; all deployable ONNX/student/OOF/Qwen-LoRA artifacts are intact and SHA-256 verified.

## Decisions and lessons
- **Copy priority + VM hold:** always copy small/deployable files first, and prevent queue-empty VM teardown while a side copy task still downloads parts.
- **Never request another GPU on an account while a GPU job runs there.** On `xscripts5` T4, run only jobs that finish in ~3 h after upload (4 h session cap).
- **Home uplink is slow (`~0.12–0.35 MB/s`):** send `data/dc2_dev_panel_v1.zip` (`419 MB`) in 3–4 MiB parts (and side ZIPs in 2 MiB parts). Wrapper always exits 0: always check `rc` in `job_status.json`.
- **No scores / no Dot leaks:** never compute or print target scores on blind F01/F2 packages and never send restricted files/scores to Dot.

## Where to look
- `outputs/dc2_r51_w4_x_cpu_live/partial/` — verified Slot X live-bot artifacts
- `outputs/domain_news_l4/assembled/` — verified deployable news model (`raw_outputs.zip` + Qwen LoRA adapter)
- `scripts/resume_workers.py`, `scripts/run_x5_overnight_queue.py`, `queue/anwar_l4_queue.json`
