# MTL-RC Materials MLOps

End-to-end MLOps pipeline for **Multi-Task Learning with Regressor Chains (MTL-RC)** on sparse materials science and clinical biomarker datasets, featuring **MAPIE conformal prediction intervals**, **TreeSHAP interpretability**, **DVC data versioning**, and a containerized **FastAPI + Redis** serving stack.

## Architecture

1. **Stage-1 (STL):** Single-task XGBoost regressors trained per target property to generate auxiliary predictions.
2. **Stage-2 (MTL-RC):** Regressor chain trained on original features + Stage-1 auxiliary predictions, wrapped in `MAPIE CrossConformalRegressor` for 95% prediction intervals.
3. **Interpretability:** TreeSHAP attribution quantifying how much Stage-2 relies on Stage-1 auxiliary predictions.
4. **Serving & Caching:** FastAPI inference API backed by Redis to cache Stage-1 STL predictions (`stage1_cache_hit: false` → `true`), containerized with Docker Compose.

## Datasets Tracked with DVC

- `guo_1000` (steel mechanical properties)
- `yin_900`
- `xiong_43`
- `clinical_biomarkers`

Data snapshots (`data/raw.dvc`, `data/processed.dvc`) are organized into 10 outer 80/20 cross-validation folds across `full`, `sparse-all`, and `sparse-task` regimes.

## Current Results Snapshot (Fold 0, Sparse-Task 25% Retention)

- **guo_1000 (`yield-strength` 25%):** MTL-RC outperformed STL across all 3 targets (`Rel RMSE = 1.017–1.049`), with **41.7%–48.7% auxiliary SHAP share** and **93.5%–98.0%** empirical 95% conformal coverage.
- **Serving Verified:** Dockerized `mtl-rc-api` + `mtl-rc-redis` verified via `/health` (`redis_connected: true`) and live `/predict/mtl-chain` Redis cache hit.

## Visualizations

Generated via `src/monitoring/plot_progress.py` strictly from saved model artifacts, test folds, and result CSVs (`artifacts/plots/`):

![Executive Summary Dashboard](artifacts/plots/07_dashboard_summary.png)
![Conformal Prediction Bands](artifacts/plots/04_conformal_prediction_bands.png)
![TreeSHAP Beeswarm](artifacts/plots/05_shap_beeswarm_yield_strength.png)

## Quick Start

```bash
# Start FastAPI + Redis stack
docker compose up --build

# Health check
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

# Interactive API docs
# [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

# Regenerate all 11 evaluation & diagnostic plots
python src/monitoring/plot_progress.py
