Status: active
Needs user: no
Updated: 2026-12-20 18:47
Agent: T3 Code, Gemini Neon (xhigh), ColabGPU Operator
Touches: MLCompetitions

## Goal and why
Train Priority-2 reusable domain base models (`domain_fin_news_shock_base_v1` and `domain_forecasting_base_v1`) on `horalixscripts11` `Worker 1` (`--prefer-h100`, `H100 -> G4`) now that `ClipMaker` (`id=14`) and `DataCrunch #2` Round 50 are complete.

## Current state
- **`horalixscripts11` (`main`, `3/3` active, `12.87 CU/hr`, `1,885.5 CU` remaining):**
  - **Big GPU (`Worker 1`, `PID 47400`, `--prefer-h100`):** Adopted live `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`, `gpu-g4-s-euw4a3-3ddh5uwust3av`) after `H100` returned `HTTP 400`.
    - `id=18`: `domain_fin_news_shock_base_v1` (`priority=80`, `~90 CU`, `f3ac75d`) — **`running`**.
    - `id=19`: `domain_forecasting_base_v1` (`priority=85`, `~150 CU`, `bb96088`) — **`pending`** (next up automatically).
  - **High-RAM CPU #1 (`dc2_exact_a`, `PID 3704`, silent `pythonw.exe`):** `114/114` chunks uploaded (`SHA-256` verified), starting exact 637m validation (`slot0`, `slot4`, `slot3`).
  - **High-RAM CPU #2 (`dc2_exact_b`, `PID 39504`, silent `pythonw.exe`):** Uploading bundle for `slot2_neural_tabm_v5`.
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
