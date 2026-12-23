Status: active
Needs user: no
Updated: 2026-12-23 16:52
Agent: T3 Code, Gemini Helium (High), ColabGPU thread
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
The old VM disappeared after ISAB-FiLM split 41/48. Eight requests for a replacement L4 timed out on Dec 21. On Dec 23, Queen Hora asked to use `L4` to save CU and use `G4` only when a job needs it. `scripts/run_x5_overnight_queue.py` now supports `--gpu-tier l4|g4` and per-job `gpu_tier` overrides (`L4 >= 20,000 MiB`, never `T4`/CPU).

On Dec 23, `G4` timed out, `A100 --high-mem` returned HTTP 50x, `A100` timed out, and `H100` is ineligible on `xscripts5`. No GPU job had started, so `ColabGPU-X5-GPU` was restarted with `--gpu-tier l4` (`attempts` kept at `2`).

The primary GPU queue retains the finished and pending jobs (`3` remaining: `dc2_r51_w4d_gpu_wf13_416_nn_bce`, `dc2_r51_w4b_gpu_wf13_trees`, `dc2_r51_w4c_gpu_wf8_416_trees`). `dc2_r51_w4e_gpu_eb_leaf_cb_xgb` has verified local outputs (`raw_outputs.zip` CRC OK, `27` entries, valid `benchmark_report.json`) and is left untouched.

Both CPU queues (`cpu1`: `2` remaining, `cpu2`: `2` remaining) are paused (`0` CPU sessions running, `0.00 CU/hr`, `508.17 CU` left) so `L4` gets clean upload bandwidth first. Their failed upload attempts were reset (`cpu1` `attempts: 1`, `cpu2` `attempts: 2`) and the stale `logs/.upload_slot.lock` was removed.

Only `ColabGPU-X5-GPU` (`PID 23812`, `--gpu-tier l4`) is running right now, retrying `L4` (`alloc #1` timed out at `16:50`, `alloc #2` started at `16:51`).

## Next steps
1. Confirm an approved GPU in `logs/x5_overnight_l4.log` and verify `JOB LAUNCHED` for `dc2_r51_w4d_gpu_wf13_416_nn_bce`.
2. Verify the local benchmark report and ZIP after the neural job. Keep the two tree jobs in their original order.
3. Run the standalone parity verifier against the final release overlay when it is ready.

## Open problems
The lost VM's checkpoints have no verified local copy. The Wave 4E parity script called `train()` without `loop_moon` and `embargo`. The saved Wave 4E CatBoost and XGBoost benchmark files are complete.

## Decisions and lessons
Keep the existing queue deadline and deduct prior compute use from its cap. The legacy session name `x5_l4_overnight` identifies the worker and does not select a GPU.

## Where to look
- `scripts/run_x5_overnight_queue.py`
- `queue/x5_overnight_l4_queue.json`
- `logs/x5_overnight_l4.log`
- `outputs/dc2_r51_w4e_gpu_eb_leaf_cb_xgb/train.log`
