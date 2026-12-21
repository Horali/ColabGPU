Status: blocked
Needs user: no
Updated: 2026-12-21 13:13
Agent: T3 Code, Codex, MetaculusBot thread
Touches: CrunchDAO

## Goal and why
Resume the Round 51 GPU jobs on xscripts5 after Google Colab lost the original VM.

## Current state
The old VM disappeared after ISAB-FiLM split 41/48. Eight requests for a replacement L4 timed out. The corrected runner requests G4, A100 High-RAM, then H100. A stubbed allocation test passed all three branches.

The primary GPU queue retains the finished and pending jobs. The interrupted neural job has one recorded training attempt. An allocation failure before training does not count as a training attempt during this recovery.

Worker PID 37448 started at 13:08 WIB. Colab timed out on G4, returned a server error on A100, and rejected H100. The worker retries within the original deadline, about 19:04 WIB.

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
