Status: active
Needs user: no
Updated: 2026-12-23 16:25
Agent: T3 Code, Gemini Helium (High), ColabGPU thread
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
The old VM disappeared after ISAB-FiLM split 41/48. Eight requests for a replacement L4 timed out. The corrected runner requests `G4`, `A100` High-RAM, `A100`, then `H100`. A stubbed allocation test passed the earlier three branches.

The primary GPU queue retains the finished and pending jobs (`3` remaining: `dc2_r51_w4d_gpu_wf13_416_nn_bce`, `dc2_r51_w4b_gpu_wf13_trees`, `dc2_r51_w4c_gpu_wf8_416_trees`). `dc2_r51_w4e_gpu_eb_leaf_cb_xgb` has verified local outputs (`raw_outputs.zip` CRC OK, `27` entries, valid `benchmark_report.json`) and is left untouched.

Both CPU queues (`cpu1`: `2` remaining, `cpu2`: `2` remaining) stopped earlier at `cu_cap=15.00` because the GPU worker spent `~16.9 CU` on the shared `xscripts5` balance (`508.22 CU` left). All three queue JSONs now use `max_hours=24.0` and `cu_cap=400.0` (keeps `~108 CU` reserve).

Three detached Windows Scheduled Tasks started at `16:24 WIB`: `ColabGPU-X5-GPU` (PID `39272`), `ColabGPU-X5-CPU1` (PID `33200`), and `ColabGPU-X5-CPU2` (PID `37376`).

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
