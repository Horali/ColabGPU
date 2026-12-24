Status: active
Needs user: no
Updated: 2026-12-24 09:18
Agent: T3 Code, Claude Opus 5.6, thread b90c0d34 (Colab manager)
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
On Dec 23 Queen Hora moved all current jobs to the `anwar` account (`anwarsahuleka`, Colab Pro, `251` CU) because `xscripts5` got no `L4` (Colab: "No backend with GPU available"). `L4` stays the default; use `G4` only when a job needs it.

- **`ColabGPU-Anwar-L4` task:** runs `queue/anwar_l4_queue.json` on the `L4` (`2.73 CU/hr`, `cu_cap=200`), log `logs/anwar_l4.log`. Done, verified and sent to the lead: `dc2_r51_w4d_gpu_wf13_416_nn_bce`, `dc2_r51_w6_neural_native_pilot_tf32fix`, `dc2_r51_w4c_gpu_wf8_416_trees` (`05:07`), `dc2_r51_fair_resgated` (`05:17`; its scores must not go to Dot). `dc2_r51_w4b_gpu_wf13_trees` (`09:07` on Dec 24). Running since `09:07`: `dc2_r51_w4d_l4_wf52_416_lgbm_dro`, the last job there; its GPU is free for a side job.
- **`ColabGPU-Anwar-CPU1` task:** launched `r50_fixed5_early` at `19:26`, Standard CPU, `queue/anwar_cpu1_queue.json`: `dc2_r51_w6_r50_fixed5_early` and `..._confirm` (both done and sent; checkpoint import works), `dc2_r51_w6_xgb_c4_s42_pilot` (done and sent; 34 min for 1 of 160 units, so the lead stopped the C4 grid on CPU; keep its checkpoint, a T4 lane may come later), `dc2_r51_w4d_cpu_wf13_260_lgbm` (in setup `20:25`), `dc2_r51_w4d_cpu_fixed_260_lgbm`.
- **`ColabGPU-Anwar-CPU2` task:** started `19:27`, Standard CPU, `queue/anwar_cpu2_queue.json`: `dc2_r51_w4d_cpu_wf52_416_lgbm`, `..._wf52_260_lgbm`. The worker stops at 24 h (about `19:30` on Dec 24), so move the second job to another worker before then if the first one still runs. Start a new CPU worker only after the other uploads end, because they share the slow uplink.
- **CPU2 time limit:** `dc2_r51_w4d_cpu_wf52_416_lgbm` finished `lgbm_fulltail_fast_v7` (OOF pair copied to its local `partial` folder), but `lgbm_fulltail_dro_v7` needs about 18 h with 2 threads, until about `23:30` on Dec 24, and the worker stops the VM at `19:27`. Backup: `dc2_r51_w4d_l4_wf52_416_lgbm_dro` (same settings, 8 threads) is queued on the `anwar` L4 after `dc2_r51_w4b_gpu_wf13_trees`. When it is done, stop CPU2 and send the two parts to the lead.
- **`ColabGPU-X5-GPU` task:** since `05:38` on Dec 24 it runs on an `L4` on `xscripts5` that Queen Hora got by hand. No GPU job waited, so the two last LightGBM jobs moved there for its 12 CPU cores (8 threads): `dc2_r51_w4d_cpu_wf52_260_lgbm`, then `dc2_r51_w4d_cpu_fixed_260_lgbm`. The CPU1 and CPU2 queues have only their running job left. Earlier, `xscripts5` lost its T4 two times after almost exactly 4 h (`19:43` to `23:43`, `23:50` to `03:52`), and the W4 script saves only complete families (`--resume`). It is not known if the L4 has the same limit; if it does, expect a loss at about `09:30`, and the worker then starts the active job again. While this task runs, the L4 probe skips.
- **`ColabGPU-X5-Side` task:** `scripts/run_side_job.py`, log `logs/x5_side.log`. It runs a GPU job on the `xscripts5` L4 beside the LightGBM jobs. `dc2_r51_oldnn_wf13` (lead's ZIP `1fc1c3d1...`): `res_gated_hurdle_v2` and `set_transformer_v2` done, verified and sent (`outputs/dc2_r51_oldnn_wf13/partial`). `tabm_plr_v2` failed because the VM had no `rtdl_num_embeddings`; it runs alone since `07:49` as `dc2_r51_oldnn_wf13_tabm`, with `tabm` 0.0.3 and `rtdl_num_embeddings` 0.0.12 installed by its `custom_cmd`. This job is also last in the worker queue, so the worker re-attaches, downloads the final files and stops the VM. Scores must not go to Dot. When it is done, delete this Scheduled Task.
- **New jobs from the lead (`09:12`):** `dc2_r51_w104_trees_wf13` runs on the `anwar` L4 beside the LightGBM backup, by the task `ColabGPU-Anwar-Side` (log `logs/anwar_side.log`, limit 4 h). `dc2_r51_oldnn_wf13_w104` is last in the `xscripts5` queue; when `dc2_r51_oldnn_wf13_tabm` ends (about `11:00`), start it with `ColabGPU-X5-Side` (change `--job`; limit 2 h). Scores must not go to Dot. The lead needs nothing else, so let each machine stop when its queue is empty. Queen Hora wants everything finished by about `15:15` on Dec 24.
- **`ColabGPU-X5-L4-Probe` task:** tries one `L4` on `xscripts5` each hour (`scripts/x5_l4_hourly_probe.py`, log `logs/x5_l4_probe.log`). On success it moves the later half of the waiting jobs there and starts `ColabGPU-X5-GPU`.
- **Wave 5 benchmark is done** and in `outputs/dc2_r51_w5_gpu_neural_eb`; results sent at `19:24` to the lead thread `mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf`. **Do not send or write Wave 5 scores for moons after 513 where Dot can read them** (lead's rule: a registered comparison is still open and may use early months only). Report parity apart from the benchmark, because a parity failure does not fail the job.
- **Wave 6** uses `dc2_r51_w6_portable.zip` (`28309bc8...`), only the three pilots, not the grid. The worker copies `checkpoints.tar` and its hash to `outputs/<job>/checkpoint/` and keeps the old pair until the new one verifies. Return report, ZIP, `train.log`, tar hash, minutes, peak RAM (`[peak]` in `train.log`) and CU. If RAM nears 10 GiB, stop before the next unit and tell the lead.
- `dc2_r51_w4e_gpu_eb_leaf_cb_xgb` has verified local outputs and is left untouched.
- **Neural pilot is done:** `dc2_r51_w6_neural_native_pilot_tf32fix` passed CUDA parity on the L4 (max `1.15e-6`, tol `2e-5`, TF32 off for eval). ZIP `dc2_r51_w6_l4_provenance_candidate.zip` (`ff4afb23...`), study ID `6cfb0b23...`, 1 of 13 units, 2.0 min, tar `c06b6c9f...`. The lead verified it and decided: do NOT run the other 12 units (this ZIP allows one unit only, and some units cover moons after 513). Keep the results folder and the tar unchanged. More neural units need a new ZIP from the lead. Since `22:58` the worker does not count an error before launch as an attempt (`setup_errors`, max 5); workers started earlier still run the old code. Wave 5 parity failed on the L4: CUDA differs from NumPy by `1.1e-3` to `1.6e-3` (tol `2e-5`), CPU torch by `~1e-6`. Cause confirmed by `dc2_r51_tf32_parity_probe`: TF32 stays on after `train()`. With the same weights and TF32 off, all four models differ by less than `1.5e-6`. The JSON was sent to the lead at `19:27`. Record Wave 5 as "parity failed, TF32 cause found"; the fix is verified by the pilot. Tolerance stays `2e-5`. The CPU jobs stay on ZIP `28309bc8`. The lead accepts TF32 in `w4d_gpu_wf13_416_nn_bce` as research scores, not release evidence.

## Next steps
1. Let each queue finish; the worker then stops its VM. The lead said not to keep a VM alive for Dot. Dot is paused by its usage limit until about 2026-12-24 15:15 WIB, so expect no new Wave 4 packages before then.
2. Verify each finished job and reply to its `reply_thread` with the results.
3. The background watch (`scripts/watch_colab_logs.sh`) reached its 2 h limit at `02:40` on Dec 24 and is off. When active, read the worker logs by hand. The CPU workers stop at 24 h: CPU1 at about `18:51`, CPU2 at about `19:30`.

## Open problems
The lost VM's checkpoints have no verified local copy. The Wave 4E parity script called `train()` without `loop_moon` and `embargo`. The saved Wave 4E CatBoost and XGBoost benchmark files are complete.

## Decisions and lessons
**Never request another GPU on an account while a GPU job runs there.** On Dec 23 Colab refused it on both accounts. The T4 loss at `23:43` was first blamed on those tries, but the second T4 was also lost after 4 h without any request, so a 4 h limit is the more likely cause. **On an `xscripts5` T4, run only jobs that finish in about 3 h after the upload,** or that export checkpoints.

Keep the existing queue deadline and deduct prior compute use from its cap. The legacy session name `x5_l4_overnight` identifies the worker and does not select a GPU.

The runner writes job status by list index. Add a job after the active one, or restart the worker between two allocation tries. `exp_r51_neural_eb_637m.py` needs an empty `--out-dir`, but the runner writes `run.sh` and `train.log` in `remote_out_dir`; give the benchmark its own folder and copy the results.

The home uplink is slow (`~0.35 MB/s` on the new Wi-Fi). The worker sends `data/dc2_dev_panel_v1.zip` (`419 MB`, lossless DEV-only pack from `scripts/dev_panel_pack.py`, SHA-256 checked on the VM) in 4 MiB parts, not the 1.9 GB bundle in 16 MiB parts, which timed out. Stop the worker process, not the VM, to keep a GPU between restarts.

## Where to look
- `scripts/run_x5_overnight_queue.py`
- `queue/x5_overnight_l4_queue.json`
- `logs/x5_overnight_l4.log`
- `outputs/dc2_r51_w4e_gpu_eb_leaf_cb_xgb/train.log`
