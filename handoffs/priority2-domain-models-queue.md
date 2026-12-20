Status: active
Needs user: Sign back in to horalixscripts11@gmail.com in Chrome if headless H100/G4 keeps hitting HTTP 503
Updated: 2026-12-20 18:15
Agent: T3 Code, Gemini Neon (xhigh), ColabGPU Operator
Touches: MLCompetitions

## Goal and why
Train Priority-2 reusable domain base models (`domain_fin_news_shock_base_v1` and `domain_forecasting_base_v1`) on `horalixscripts11` `Worker 1` (`--prefer-h100`, `H100 -> G4`) now that `ClipMaker` (`id=14`) and `DataCrunch #2` Round 50 are complete.

## Current state
- **Enqueued on `Worker 1` (`PID 48108`, `--prefer-h100`):**
  - `id=18`: `domain_fin_news_shock_base_v1` (`priority=80`, `H100 -> G4`, `~90 CU`, `f3ac75d`).
  - `id=19`: `domain_forecasting_base_v1` (`priority=85`, `H100 -> G4`, `~150 CU`, `bb96088`).
- `Worker 1` hit headless `HTTP 503` backoff (`300s`, Issue `#273`). `horalixscripts11@gmail.com` is currently signed out in Chrome; signing back in lets us adopt an `H100` or `G4` tab immediately.
- Both `horalixscripts11` High-RAM CPU slots (`2/2`) are live via WMI (`dc2_exact_a` for `slot0,slot4,slot3`; `dc2_exact_b` for `slot2`). `xscripts5` and `anwar` are stopped (`0/3`, `0.00 CU/hr`).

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
