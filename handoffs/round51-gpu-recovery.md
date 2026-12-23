Status: active
Needs user: no
Updated: 2026-12-23 18:16
Agent: T3 Code, Claude Opus 5.6, thread b90c0d34 (Colab manager)
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
On Dec 23 Queen Hora moved all current jobs to the `anwar` account (`anwarsahuleka`, Colab Pro, `251` CU) because `xscripts5` got no `L4` (Colab: "No backend with GPU available"). `L4` stays the default; use `G4` only when a job needs it.

- **`ColabGPU-Anwar-L4` task:** runs `queue/anwar_l4_queue.json` on the adopted `L4` (`2.73 CU/hr`, `cu_cap=200`), log `logs/anwar_l4.log`. Order: `dc2_r51_w5_gpu_neural_eb`, `dc2_r51_w4d_gpu_wf13_416_nn_bce`, `dc2_r51_w4b_gpu_wf13_trees`, `dc2_r51_w4c_gpu_wf8_416_trees`. At `18:08` it uploaded the data.
- **`ColabGPU-X5-L4-Probe` task:** tries one `L4` on `xscripts5` each hour (`scripts/x5_l4_hourly_probe.py`, log `logs/x5_l4_probe.log`). On success it moves the later half of the waiting jobs there and starts `ColabGPU-X5-GPU`. Without a success, `ColabGPU-X5-GPU` stays stopped.
- **CPU queues** (`cpu1`: `2`, `cpu2`: `2` jobs) are paused until the `L4` upload finishes. Then run them on `anwar`.
- Wave 5 came from the DataCrunch lead thread `mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf`. Send the result there. Report parity (`gpu_parity_report.json` `all_pass`, `[parity] rc=` in `train.log`) separately from the benchmark, because a parity failure does not fail the job.
- **Wave 6 pilots** (`r50_fixed5` CPU, `r51_neural_native` L4 directly after Wave 5, `xgb_fulltail_c4_s42` CPU) are NOT queued. The package needs a mount that survives the VM, and Drive mounts are forbidden. I asked the lead for a checkpoint export/import mode; wait for the new ZIP. Never fake the mount. Agreed order: do not hold the L4 (start `w4d_gpu_wf13_416_nn_bce` if the ZIP is late); `r50_fixed5` goes before the four `w4d_cpu_*` jobs, but start a `w4d_cpu_*` job if a CPU runtime is free first; Standard CPU only.
- `dc2_r51_w4e_gpu_eb_leaf_cb_xgb` has verified local outputs and is left untouched.

## Next steps
1. Verify `JOB LAUNCHED` for Wave 5 in `logs/anwar_l4.log`.
2. Start the CPU queues on `anwar`.
3. Verify the Wave 5 outputs and reply to the lead. Then verify the neural job and the two tree jobs.

## Open problems
The lost VM's checkpoints have no verified local copy. The Wave 4E parity script called `train()` without `loop_moon` and `embargo`. The saved Wave 4E CatBoost and XGBoost benchmark files are complete.

## Decisions and lessons
Keep the existing queue deadline and deduct prior compute use from its cap. The legacy session name `x5_l4_overnight` identifies the worker and does not select a GPU.

The runner writes job status by list index. Add a job after the active one, or restart the worker between two allocation tries. `exp_r51_neural_eb_637m.py` needs an empty `--out-dir`, but the runner writes `run.sh` and `train.log` in `remote_out_dir`; give the benchmark its own folder and copy the results.

The home uplink is slow (`~0.35 MB/s` on the new Wi-Fi). The worker sends `data/dc2_dev_panel_v1.zip` (`419 MB`, lossless DEV-only pack from `scripts/dev_panel_pack.py`, SHA-256 checked on the VM) in 4 MiB parts, not the 1.9 GB bundle in 16 MiB parts, which timed out. Stop the worker process, not the VM, to keep a GPU between restarts.

## Where to look
- `scripts/run_x5_overnight_queue.py`
- `queue/x5_overnight_l4_queue.json`
- `logs/x5_overnight_l4.log`
- `outputs/dc2_r51_w4e_gpu_eb_leaf_cb_xgb/train.log`
