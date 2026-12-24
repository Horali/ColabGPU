Status: active
Needs user: no
Updated: 2026-12-24 18:46
Agent: T3 Code, Claude Opus 5.6, thread b90c0d34 (Colab manager)
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
On Dec 23 Queen Hora moved all current jobs to the `anwar` account (`anwarsahuleka`, Colab Pro, `251` CU) because `xscripts5` got no `L4` (Colab: "No backend with GPU available"). `L4` stays the default; use `G4` only when a job needs it.

- **`ColabGPU-Anwar-L4` task:** runs `queue/anwar_l4_queue.json` on the `L4` (`2.73 CU/hr`, `cu_cap=200`), log `logs/anwar_l4.log`. Done, verified and sent to the lead: `dc2_r51_w4d_gpu_wf13_416_nn_bce`, `dc2_r51_w6_neural_native_pilot_tf32fix`, `dc2_r51_w4c_gpu_wf8_416_trees` (`05:07`), `dc2_r51_fair_resgated` (`05:17`; its scores must not go to Dot). `dc2_r51_w4b_gpu_wf13_trees` (`09:07` on Dec 24), `dc2_r51_w104_trees_wf13` (`11:55`), `dc2_r51_w4d_l4_wf52_416_lgbm_dro` (`11:54`), `dc2_r51_oldnn_wf13_tabm` (`15:27`), `dc2_r51_oldnn_wf13_w104`, `dc2_r51_w4d_l4_wf52_260_lgbm` (`15:57`). The old VM stopped at `16:04`. Since `16:07` the worker asks for a new L4 for `domain_news_l4` (`no_panel`: no DEV data upload).
- **`ColabGPU-Anwar-CPU1` task: stopped** at `17:55`. Old jobs and `dc2_r51_w4_d06_f01` done and sent. **`dc2_r51_w4_trial10_cpu` failed** (`rc=1`: int64 not JSON serializable in the package's restart check, after all 5 seeds trained). Lead's decision: do not resume it or run the old ZIP again; a new ZIP with a new job name follows, on CPU2 if it is free. Keep the saved folder `outputs/dc2_r51_w4_trial10_cpu/checkpoint`. Keep the C4 pilot checkpoint.
- **Wave 4 jobs (lead, `16:00` on Dec 24; `scripts/w4_cpu/enqueue.py`, wrapper `scripts/w4_cpu/pack.py`):** CPU2: `ex_lgb_2tick` (done, sent), `ex_xgb_2tick` (`rc=0`, its tar downloads in 4 MiB parts, then verify and send), `l_original_2tick` (`rc=0`, files still on the VM, then verify and send). Batch 2 (`16:45`): CPU2 `q_f1_cont` (waits), `fixed_x_f0_cpu` (runs since `18:43` as a side job, task `ColabGPU-Anwar-CPU2Side`); `fixed_x_f0_t4` done and sent; `anwar` L4 after the news model: `a4_feature_tokens01`, `xport01`, `pcond01`; `xscripts5` L4: `wkexp01`, `baglaw01`, `episode01` (names `dc2_r51_w4_<name>_f01`). `attempts: 3` means no automatic retry, because the start time and budget must not restart. D06 and L use a Python 3.12 `uv` environment, because Colab has 3.13. **The wrapper always ends with 0: read `rc` in `job_status.json` before you call a job good.** All result files are in `outputs/<job>/checkpoint/checkpoints.tar`. If a job stops on a check, do not change its code; send the error text to the lead. `ex_lgb` ended (rc 0); its 240 MB tar downloads in 12 MiB parts. `ex_xgb` runs beside it (`ColabGPU-Anwar-CPU2Side`).
- **`ColabGPU-X5-GPU` task (`xscripts5`):** asks for an L4 since `17:43` for three research models. **`xscripts5` machines stop after 4 h**, so give it only jobs that end in about 3 h after the upload. It had no free L4 from `09:25` to `14:46` (104 requests). The hourly probe `ColabGPU-X5-L4-Probe` is **disabled**, because it could move a job that already runs as a side job.
- **Side tasks** (`scripts/run_side_job.py`, one Scheduled Task per job; delete each task when its job is done): only `ColabGPU-Anwar-News` now (it copies the parts of the news export). Each job is also in the worker queue; the worker re-attaches and downloads the final files. The helper sends its ZIP in 2 MiB parts, because one upload request must end in about 60 s.
- **Old jobs taken up again (Queen Hora, `09:25`: keep both L4s busy for 6 h, report at about `15:30`):** bundles of MLCompetitions `feat/domain-base-models`, wrapper `scripts/domain_l4/run_domain_l4.py`, packages in `outputs/_domain_l4`. `domain_forecast_l4` started correctly on the L4 (8.4 GB peak, float32 DeBERTa, Qwen3-8B skipped), but it needs about 13,200 steps (4 expanding folds plus the full fit) at 7.5 s per step beside `tabm`: about 27 h, or roughly 15 h alone. Stopped at `13:10` and `on_hold`; it needs a save after each fold or a smaller plan first. Queen Hora left the choice to the manager: keep it on hold until the news model result shows if such a model helps, then add saves (also inside a fold, because fold 4 is longer than one `xscripts5` session). `domain_news_l4` took 1 h 48 min on a G4, so expect 5 to 9 h on an L4: it waits for a fresh `anwar` L4, not `xscripts5`. Its export was lost on Dec 20 because of the 10 min download limit; now it comes in 24 MB parts.
- **`ColabGPU-X5-L4-Probe` task:** tries one `L4` on `xscripts5` each hour (`scripts/x5_l4_hourly_probe.py`, log `logs/x5_l4_probe.log`). On success it moves the later half of the waiting jobs there and starts `ColabGPU-X5-GPU`.
- **Wave 5 benchmark is done** and in `outputs/dc2_r51_w5_gpu_neural_eb`; results sent at `19:24` to the lead thread `mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf`. **Do not send or write Wave 5 scores for moons after 513 where Dot can read them** (lead's rule: a registered comparison is still open and may use early months only). Report parity apart from the benchmark, because a parity failure does not fail the job.
- **Wave 6** uses `dc2_r51_w6_portable.zip` (`28309bc8...`), only the three pilots, not the grid. The worker copies `checkpoints.tar` and its hash to `outputs/<job>/checkpoint/` and keeps the old pair until the new one verifies. Return report, ZIP, `train.log`, tar hash, minutes, peak RAM (`[peak]` in `train.log`) and CU. If RAM nears 10 GiB, stop before the next unit and tell the lead.
- `dc2_r51_w4e_gpu_eb_leaf_cb_xgb` has verified local outputs and is left untouched.
- **Neural pilot is done:** `dc2_r51_w6_neural_native_pilot_tf32fix` passed CUDA parity on the L4 (max `1.15e-6`, tol `2e-5`, TF32 off for eval). ZIP `dc2_r51_w6_l4_provenance_candidate.zip` (`ff4afb23...`), study ID `6cfb0b23...`, 1 of 13 units, 2.0 min, tar `c06b6c9f...`. The lead verified it and decided: do NOT run the other 12 units (this ZIP allows one unit only, and some units cover moons after 513). Keep the results folder and the tar unchanged. More neural units need a new ZIP from the lead. Since `22:58` the worker does not count an error before launch as an attempt (`setup_errors`, max 5); workers started earlier still run the old code. Wave 5 parity failed on the L4: CUDA differs from NumPy by `1.1e-3` to `1.6e-3` (tol `2e-5`), CPU torch by `~1e-6`. Cause confirmed by `dc2_r51_tf32_parity_probe`: TF32 stays on after `train()`. With the same weights and TF32 off, all four models differ by less than `1.5e-6`. The JSON was sent to the lead at `19:27`. Record Wave 5 as "parity failed, TF32 cause found"; the fix is verified by the pilot. Tolerance stays `2e-5`. The CPU jobs stay on ZIP `28309bc8`. The lead accepts TF32 in `w4d_gpu_wf13_416_nn_bce` as research scores, not release evidence.

## Next steps
1. Let each queue finish; the worker then stops its VM. The lead said not to keep a VM alive for Dot. Dot is paused by its usage limit until about 2026-12-24 15:15 WIB, so expect no new Wave 4 packages before then.
2. Verify each finished job and reply to its `reply_thread` with the results.
3. When the news job starts, check its real speed (`[l4]` lines in `logs/anwar_news.log`) and its GPU memory.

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
