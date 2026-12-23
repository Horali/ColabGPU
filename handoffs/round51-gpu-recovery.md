Status: active
Needs user: no
Updated: 2026-12-23 17:40
Agent: T3 Code, Claude Opus 5.6, thread b90c0d34 (Colab manager)
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
The old VM disappeared after ISAB-FiLM split 41/48. Eight requests for a replacement L4 timed out on Dec 21. On Dec 23, Queen Hora asked to use `L4` to save CU and use `G4` only when a job needs it. `scripts/run_x5_overnight_queue.py` now supports `--gpu-tier l4|g4` and per-job `gpu_tier` overrides (`L4 >= 20,000 MiB`, never `T4`/CPU).

On Dec 23, `G4` timed out, `A100 --high-mem` returned HTTP 50x, `A100` timed out, and `H100` is ineligible on `xscripts5`. No GPU job had started, so `ColabGPU-X5-GPU` was restarted with `--gpu-tier l4` (`attempts` kept at `2`).

The primary GPU queue retains the finished and pending jobs (`4` remaining, in this order: `dc2_r51_w5_gpu_neural_eb`, `dc2_r51_w4d_gpu_wf13_416_nn_bce`, `dc2_r51_w4b_gpu_wf13_trees`, `dc2_r51_w4c_gpu_wf8_416_trees`). `dc2_r51_w4e_gpu_eb_leaf_cb_xgb` has verified local outputs (`raw_outputs.zip` CRC OK, `27` entries, valid `benchmark_report.json`) and is left untouched.

Both CPU queues (`cpu1`: `2` remaining, `cpu2`: `2` remaining) are paused (`0` CPU sessions running, `0.00 CU/hr`, `508.17 CU` left) so `L4` gets clean upload bandwidth first. Their failed upload attempts were reset (`cpu1` `attempts: 1`, `cpu2` `attempts: 2`) and the stale `logs/.upload_slot.lock` was removed.

Only the `ColabGPU-X5-GPU` task (`--gpu-tier l4`) runs. It restarted at `17:38` with Wave 5 first and retries `L4` with 30-60 s waits. Every `L4` request since `16:48` failed (timeout or HTTP 503). The Colab web page on the same account also said "No backend with GPU available" at `17:38`, so this is a Colab shortage, not a CLI fault.

Wave 5 (`dc2_r51_w5_gpu_neural_eb`, no holdout data) came from the DataCrunch lead thread `mcp:launch:6bd415728f8c510377c83361ddf3d10d33d0f2f5ad99e30217f47446840c94bf`. Send the result there. Report parity (`gpu_parity_report.json` `all_pass`, `[parity] rc=` in `train.log`) separately from the benchmark, because a parity failure does not fail the job.

## Next steps
1. Confirm an approved GPU in `logs/x5_overnight_l4.log` and verify `JOB LAUNCHED` for `dc2_r51_w5_gpu_neural_eb`.
2. After the uploads finish, start `ColabGPU-X5-CPU1` and `ColabGPU-X5-CPU2` again.
3. Verify the Wave 5 outputs and reply to the lead. Then verify the neural job and the two tree jobs, in that order.

## Open problems
The lost VM's checkpoints have no verified local copy. The Wave 4E parity script called `train()` without `loop_moon` and `embargo`. The saved Wave 4E CatBoost and XGBoost benchmark files are complete.

## Decisions and lessons
Keep the existing queue deadline and deduct prior compute use from its cap. The legacy session name `x5_l4_overnight` identifies the worker and does not select a GPU.

The runner writes job status by list index. Add a job after the active one, or restart the worker between two allocation tries. `exp_r51_neural_eb_637m.py` needs an empty `--out-dir`, but the runner writes `run.sh` and `train.log` in `remote_out_dir`; give the benchmark its own folder and copy the results.

## Where to look
- `scripts/run_x5_overnight_queue.py`
- `queue/x5_overnight_l4_queue.json`
- `logs/x5_overnight_l4.log`
- `outputs/dc2_r51_w4e_gpu_eb_leaf_cb_xgb/train.log`
