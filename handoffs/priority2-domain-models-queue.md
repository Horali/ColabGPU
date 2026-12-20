Status: active
Needs user: no
Updated: 2026-12-20 18:56
Agent: T3 Code, Gemini Neon (xhigh), ColabGPU Operator
Touches: MLCompetitions, CrunchDAO

## Goal and why
Keep `horalixscripts11` `3/3` busy (`1` Big GPU `G4` Blackwell + `2` High-RAM CPUs). Round 51 Wave 4 (`r51_w4a.zip`) is HELD until verified `datacrunch2_top1_r51_w4b.zip` arrives after Codex P0 fixes.

## Current state
- **`horalixscripts11` (`main`, `3/3` active, `12.87 CU/hr`, `1,884.5 CU` remaining):**
  - **Big GPU (`Worker 1`, `PID 47400`, `--prefer-h100`):** Live `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, `gpu-g4-s-euw4a3-3ddh5uwust3av`).
    - `id=18`: `domain_fin_news_shock_base_v1` (`priority=80`, `~90 CU`, `f3ac75d`) — **`running`** (untouched).
    - `id=20`: `dc2_r51_w4a_gpu_fixed` (`priority=60`) — **`cancelled` (HELD: P0 bugs in `r51_w4a.zip`, awaiting `r51_w4b.zip`)**.
    - `id=21`: `dc2_r51_w4b_gpu_wf13` (`priority=65`) — **`cancelled` (HELD: awaiting `r51_w4b.zip`)**.
    - `id=19`: `domain_forecasting_base_v1` (`priority=85`, `~150 CU`, `bb96088`) — **`pending`**.
  - **High-RAM CPU #1 (`dc2_exact_a`, `PID 26712`, silent `pythonw.exe`):** Untouched (`slot0`, `slot4`, `slot3`).
  - **High-RAM CPU #2 (`dc2_exact_b`, `PID 39504`, silent `pythonw.exe`):** Untouched (`slot2_neural_tabm_v5`).
  - **Staged Job 3 (`dc2_r51_w4c_cpu_lgbm_wf8`, `scripts/run_dc2_r51_w4_cpu.py`):** HELD (not launched; will swap to `r51_w4b.zip` + SHA-256 before launching).
- **`xscripts5` & `anwar`:** Both stopped (`0/3`, `0.00 CU/hr`) per user rule.

## Next steps
1. Wait until `ClipMaker` (`id=14`) finishes and `DataCrunch #2` Round 50 (`dc2_top1_gpu1`, `id=15`, plus follow-ups) completes.
2. Ensure `Worker 1` is restarted onto `c7ed267+` (`--prefer-h100` active).
3. Enqueue `domain_fin_news_shock_base_v1`:
   - `priority=80`, `gpu=G4`, `max_hours=8.0`, `cu_estimate=90.0`
   - `script_path`: `C:/Users/child/.t3/worktrees/MLCompetitions/feat-domain-base-models-57ee0a97868b7fd2/domain_models/fin_news_shock_base/02_train_fin_news_shock_base.ipynb`
   - `upload_paths`: `["C:/Users/child/.t3/worktrees/MLCompetitions/feat-domain-base-models-57ee0a97868b7fd2/artifacts/colab_bundles/domain_fin_news_shock_base_v1_bundle_20261219_230244_f3ac75d.zip"]`
   - `download_map`: `{"/content/drive/MyDrive/MLCompetitions_ML/domain_fin_news_shock_base_v1/exports/*": "C:/Users/child/PROJECTS/ColabGPU/outputs/domain_fin_news_shock_base_v1"}`
   - `env_vars`: `{"COLAB_DRIVE_ROOT_REL": "MLCompetitions_ML/domain_fin_news_shock_base_v1", "COLAB_GPU": "1", "COLAB_PACK_GROUP": "domain_fin_news_exclusive", "COLAB_VRAM_EST_GB": "50"}` (keep `COLAB_MIN_VRAM_GB` unset -> `H100 -> G4`).
4. Enqueue `domain_forecasting_base_v1`:
   - `priority=85`, `gpu=G4`, `max_hours=12.0`, `cu_estimate=150.0`
   - `script_path`: `C:/Users/child/.t3/worktrees/MLCompetitions/feat-domain-base-models-57ee0a97868b7fd2/domain_models/forecasting_base/01_train_forecasting_base.ipynb`
   - `upload_paths`: `["C:/Users/child/.t3/worktrees/MLCompetitions/feat-domain-base-models-57ee0a97868b7fd2/artifacts/colab_bundles/domain_forecasting_base_v1_bundle_20261220_002312_bb96088.zip"]`
   - `download_map`: `{"/content/drive/MyDrive/MLCompetitions_ML/domain_forecasting_base_v1/exports/*": "C:/Users/child/PROJECTS/ColabGPU/outputs/domain_forecasting_base_v1"}`
   - `env_vars`: `{"COLAB_DRIVE_ROOT_REL": "MLCompetitions_ML/domain_forecasting_base_v1", "COLAB_GPU": "1", "COLAB_PACK_GROUP": "domain_forecasting_exclusive", "COLAB_VRAM_EST_GB": "55"}` (keep `COLAB_MIN_VRAM_GB` unset -> `H100 -> G4`).

## Open problems
None.

## Decisions and lessons
- `factory/queue_db.py` lacks a `paused` state; staging in this handoff guarantees zero accidental launch ahead of Round 50.

## Where to look
- `C:\Users\child\.t3\worktrees\MLCompetitions\feat-domain-base-models-57ee0a97868b7fd2\artifacts\colab_bundles\`
