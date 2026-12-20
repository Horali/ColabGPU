Status: waiting
Needs user: no
Updated: 2026-12-20 07:25
Agent: T3 Code, Orchestrator (Neon), ColabGPU Operator
Touches: MLCompetitions

## Goal and why
Hold Priority-2 reusable domain base models (`domain_fin_news_shock_base_v1` and `domain_forecasting_base_v1`) strictly until `ClipMaker` (`id=14`) and `DataCrunch #2` Round 50 (`19:00 WIB` cutoff) finish, then enqueue them on `Worker 1` (`--prefer-h100`, `< 75 GB` -> `H100 -> G4`).

## Current state
- **`domain_fin_news_shock_base_v1` READY & VERIFIED** (`MLCompetitions` branch `feat/domain-base-models` @ `f3ac75d`, bundle `45,649,838` bytes, `24` entries, `testzip()=None`, SHA-256 `d0639bc37db87c7fe4a4a416b03d12aa6fbb9f055a2af8e0a341de63bc26a99c`). Held off `g4_factory.sqlite3` until DataCrunch #2 Round 50 finishes.
- **`domain_forecasting_base_v1` READY & VERIFIED** (`MLCompetitions` branch `feat/domain-base-models` @ `bb96088`, bundle `15,307,623` bytes, `24` entries, `testzip()=None`, SHA-256 `c61ae059629b6de75f93a646041a50facfbe6e27fe2e02d29b78f4173c2ca15e`). Held off `g4_factory.sqlite3` until DataCrunch #2 Round 50 finishes.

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
