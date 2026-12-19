Status: waiting
Needs user: no
Updated: 2026-12-20 06:15
Agent: T3 Code, Orchestrator (Neon), ColabGPU Operator
Touches: MLCompetitions

## Goal and why
Hold Priority-2 reusable domain base models (`domain_fin_news_shock_base_v1` and upcoming `domain_forecasting_base_v1`) strictly until `ClipMaker` (`id=14`) and `DataCrunch #2` Round 50 (`19:00 WIB` cutoff) finish, then enqueue them on `Worker 1` (`--prefer-h100`, `< 75 GB` -> `H100 -> G4`).

## Current state
- **`domain_fin_news_shock_base_v1` READY & VERIFIED** (`MLCompetitions` branch `feat/domain-base-models` @ `f3ac75d`, bundle `45,649,838` bytes, `24` entries, `testzip()=None`, SHA-256 `d0639bc37db87c7fe4a4a416b03d12aa6fbb9f055a2af8e0a341de63bc26a99c`). Held off `g4_factory.sqlite3` until DataCrunch #2 Round 50 finishes.
- **`domain_forecasting_base_v1`:** harvest/packaging still in progress in thread `mcp:launch:118395fe762e5173adf7cf9a89b58cc2aed28c39794b948217871ea020dd8b29`.

## Next steps
1. Wait until `ClipMaker` (`id=14`) finishes and `DataCrunch #2` Round 50 GPU training/submission completes.
2. Ensure `Worker 1` is restarted onto `c7ed267+` (`--prefer-h100` active).
3. Enqueue `domain_fin_news_shock_base_v1` with:
   - `priority=80`, `gpu=G4`, `max_hours=8.0`, `cu_estimate=90.0`
   - `script_path`: `C:/Users/child/.t3/worktrees/MLCompetitions/feat-domain-base-models-57ee0a97868b7fd2/domain_models/fin_news_shock_base/02_train_fin_news_shock_base.ipynb`
   - `upload_paths`: `["C:/Users/child/.t3/worktrees/MLCompetitions/feat-domain-base-models-57ee0a97868b7fd2/artifacts/colab_bundles/domain_fin_news_shock_base_v1_bundle_20261219_230244_f3ac75d.zip"]`
   - `download_map`: `{"/content/drive/MyDrive/MLCompetitions_ML/domain_fin_news_shock_base_v1/exports/*": "C:/Users/child/PROJECTS/ColabGPU/outputs/domain_fin_news_shock_base_v1"}`
   - `env_vars`: `{"COLAB_DRIVE_ROOT_REL": "MLCompetitions_ML/domain_fin_news_shock_base_v1", "COLAB_GPU": "1", "COLAB_PACK_GROUP": "domain_fin_news_exclusive", "COLAB_VRAM_EST_GB": "50"}` (keep `COLAB_MIN_VRAM_GB` unset so `< 75 GB` uses `H100 -> G4`).
4. Add and enqueue `domain_forecasting_base_v1` right behind it once its bundle arrives.

## Open problems
None.

## Decisions and lessons
- `factory/queue_db.py` lacks a `paused` state; staging in this handoff guarantees zero accidental launch ahead of Round 50.

## Where to look
- `C:\Users\child\.t3\worktrees\MLCompetitions\feat-domain-base-models-57ee0a97868b7fd2\artifacts\colab_bundles\domain_fin_news_shock_base_v1_bundle_20261219_230244_f3ac75d.zip`
