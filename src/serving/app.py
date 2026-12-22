import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import os

try:
    import redis
    REDIS_CLIENT = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=6379,
        db=0,
        decode_responses=True,
        socket_connect_timeout=1,
    )
    REDIS_CLIENT.ping()
    REDIS_AVAILABLE = True
except Exception:
    REDIS_CLIENT = None
    REDIS_AVAILABLE = False

app = FastAPI(
    title="MTL-RC Sparse Materials & Clinical Prediction API",
    version="1.0.0",
    description="Two-stage Multi-Task Learning Regressor Chain with MAPIE Conformal Prediction intervals.",
)

ARTIFACTS_DIR = Path("artifacts/models")
MANIFEST_PATH = Path("data/processed/dataset_manifest.json")

with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    DATASET_MANIFEST = json.load(f)


class PredictRequest(BaseModel):
    dataset: str = "guo_1000"
    fold_id: int = 0
    scenario: str = "sparse-task__yield-strength__25"
    features: Dict[str, float]
    material_id: Optional[str] = "sample_001"


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "redis_connected": REDIS_AVAILABLE,
        "available_datasets": list(DATASET_MANIFEST.keys()),
    }


@app.get("/datasets/{dataset_name}/schema")
def get_schema(dataset_name: str):
    if dataset_name not in DATASET_MANIFEST:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_name}' not found.")
    return DATASET_MANIFEST[dataset_name]


@app.post("/predict/mtl-chain")
def predict_mtl_chain(req: PredictRequest):
    if req.dataset not in DATASET_MANIFEST:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {req.dataset}")

    meta = DATASET_MANIFEST[req.dataset]
    feature_cols: List[str] = meta["features"]
    targets: List[str] = meta["targets"]

    # Validate required features
    missing_feats = [c for c in feature_cols if c not in req.features]
    if missing_feats:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required features ({len(missing_feats)}): {missing_feats[:5]}",
        )

    X_row = pd.DataFrame([[req.features[c] for c in feature_cols]], columns=feature_cols)
    run_dir = ARTIFACTS_DIR / req.dataset / f"fold_{req.fold_id}" / req.scenario
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Trained artifacts not found at {run_dir}")

    # Step 1: Check Redis cache for Stage-1 STL predictions
    cache_key = "stl:" + hashlib.sha256(
        json.dumps({"d": req.dataset, "f": req.fold_id, "s": req.scenario, "x": req.features}, sort_keys=True).encode()
    ).hexdigest()

    stl_preds: Dict[str, float] = {}
    cache_hit = False
    if REDIS_AVAILABLE and REDIS_CLIENT is not None:
        cached = REDIS_CLIENT.get(cache_key)
        if cached:
            stl_preds = json.loads(cached)
            cache_hit = True

    if not cache_hit:
        for t in targets:
            stl_model = joblib.load(run_dir / f"stl_{t}.joblib")
            stl_preds[t] = float(stl_model.predict(X_row)[0])
        if REDIS_AVAILABLE and REDIS_CLIENT is not None:
            REDIS_CLIENT.setex(cache_key, 300, json.dumps(stl_preds))

    # Step 2: Run Stage-2 MTL-RC + MAPIE Conformal Prediction
    mtl_outputs = {}
    for t in targets:
        aux_cols = [c for c in targets if c != t]
        aux_df = pd.DataFrame(
            [[stl_preds[c] for c in aux_cols]],
            columns=[f"stl_pred_{c}" for c in aux_cols],
        )
        X_aug = pd.concat([X_row.reset_index(drop=True), aux_df], axis=1)

        mapie_model = joblib.load(run_dir / f"mtl_{t}_conformal.joblib")
        y_pred, y_pis = mapie_model.predict_interval(X_aug)
        mtl_outputs[t] = {
            "point_estimate": round(float(y_pred[0]), 4),
            "ci_95_lower": round(float(y_pis[0, 0, 0]), 4),
            "ci_95_upper": round(float(y_pis[0, 1, 0]), 4),
            "stl_baseline": round(stl_preds[t], 4),
        }

    return {
        "material_id": req.material_id,
        "dataset": req.dataset,
        "scenario": req.scenario,
        "stage1_cache_hit": cache_hit,
        "predictions": mtl_outputs,
    }