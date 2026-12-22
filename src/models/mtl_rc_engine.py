import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import mlflow
import shap
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from mapie.regression import CrossConformalRegressor

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts/models")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path("artifacts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_base_model(model_name: str, seed: int = 42):
    """Factory for Stage-1 STL and Stage-2 MTL-RC base learners."""
    if model_name == "xgboost":
        return xgb.XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "tabpfn":
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(device="cuda" if _cuda_available() else "cpu", random_state=seed)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def generate_stage1_oof(
    X_train: pd.DataFrame,
    Y_train_sparse: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str = "xgboost",
    n_inner_splits: int = 5,
    seed: int = 42,
):
    """
    Trains independent Stage-1 STL models per target using only non-NaN rows.
    Produces leak-free Out-of-Fold (OOF) predictions for X_train and full-fit
    predictions for X_test.
    """
    targets = list(Y_train_sparse.columns)
    oof_preds = pd.DataFrame(index=X_train.index, columns=targets, dtype=float)
    test_preds = pd.DataFrame(index=X_test.index, columns=targets, dtype=float)
    stl_models = {}

    for t in targets:
        valid_mask = Y_train_sparse[t].notna()
        X_valid = X_train.loc[valid_mask].reset_index(drop=True)
        y_valid = Y_train_sparse.loc[valid_mask, t].reset_index(drop=True)
        valid_indices = X_train.index[valid_mask].to_numpy()

        # Inner CV for leak-free OOF predictions on labeled training rows
        inner_splits = min(n_inner_splits, len(X_valid))
        kf = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        valid_oof = np.zeros(len(X_valid))

        for tr_idx, val_idx in kf.split(X_valid):
            m = get_base_model(model_name, seed=seed)
            m.fit(X_valid.iloc[tr_idx], y_valid.iloc[tr_idx])
            valid_oof[val_idx] = m.predict(X_valid.iloc[val_idx])

        oof_preds.loc[valid_indices, t] = valid_oof

        # Fit final Stage-1 STL model on all available labeled rows for target t
        final_stl = get_base_model(model_name, seed=seed)
        final_stl.fit(X_valid, y_valid)
        stl_models[t] = final_stl

        # Predict missing training rows (if any) + test set
        missing_mask = ~valid_mask
        if missing_mask.any():
            oof_preds.loc[missing_mask, t] = final_stl.predict(X_train.loc[missing_mask])
        test_preds[t] = final_stl.predict(X_test)

    return stl_models, oof_preds, test_preds


def train_and_evaluate_chain(
    dataset_name: str,
    fold_id: int = 0,
    scenario: str = "full",
    model_name: str = "xgboost",
    chain_mode: str = "pred-other",
    alpha: float = 0.05,
):
    """
    Runs one complete Stage-1 STL -> Stage-2 MTL-RC -> MAPIE Conformal -> SHAP pipeline
    and logs all metrics and artifacts to MLflow.
    """
    fold_dir = PROCESSED_DIR / dataset_name / f"fold_{fold_id}"
    X_train = pd.read_csv(fold_dir / "X_train.csv")
    X_test = pd.read_csv(fold_dir / "X_test.csv")
    Y_train_sparse = pd.read_csv(fold_dir / f"Y_train__{scenario}.csv")
    Y_test = pd.read_csv(fold_dir / "Y_test.csv")

    targets = list(Y_train_sparse.columns)
    print(f"\n=== Running {dataset_name} | fold={fold_id} | scenario={scenario} | model={model_name} | chain={chain_mode} ===")

    mlflow.set_experiment(f"MTL-RC_{dataset_name}")
    with mlflow.start_run(run_name=f"{dataset_name}_f{fold_id}_{scenario}_{model_name}_{chain_mode}"):
        mlflow.log_params({
            "dataset": dataset_name,
            "fold_id": fold_id,
            "scenario": scenario,
            "model_name": model_name,
            "chain_mode": chain_mode,
            "conformal_alpha": alpha,
        })

        # Stage 1: STL + OOF Predictions
        stl_models, oof_preds, test_stl_preds = generate_stage1_oof(
            X_train, Y_train_sparse, X_test, model_name=model_name
        )

        # Save Stage-1 artifacts
        run_art_dir = ARTIFACTS_DIR / dataset_name / f"fold_{fold_id}" / scenario
        run_art_dir.mkdir(parents=True, exist_ok=True)
        for t, m in stl_models.items():
            joblib.dump(m, run_art_dir / f"stl_{t}.joblib")

        results = []

        # Stage 2: MTL-RC Regressor Chain + MAPIE Conformal Prediction + TreeSHAP
        for t in targets:
            # Stage-1 STL baseline metrics
            y_true = Y_test[t].values
            y_stl = test_stl_preds[t].values
            rmse_stl = float(np.sqrt(mean_squared_error(y_true, y_stl)))
            mae_stl = float(mean_absolute_error(y_true, y_stl))
            prop_range = float(y_true.max() - y_true.min()) if y_true.max() > y_true.min() else 1.0

            # Build augmented feature matrix for Stage 2
            aux_cols = [c for c in targets if c != t] if chain_mode == "pred-other" else targets
            X_tr_aug = pd.concat(
                [X_train.reset_index(drop=True), oof_preds[aux_cols].add_prefix("stl_pred_").reset_index(drop=True)],
                axis=1,
            )
            X_te_aug = pd.concat(
                [X_test.reset_index(drop=True), test_stl_preds[aux_cols].add_prefix("stl_pred_").reset_index(drop=True)],
                axis=1,
            )

            valid_mask = Y_train_sparse[t].notna()
            X_tr_valid = X_tr_aug.loc[valid_mask].reset_index(drop=True)
            y_tr_valid = Y_train_sparse.loc[valid_mask, t].reset_index(drop=True)

            # Train Stage-2 base model
            mtl_base = get_base_model(model_name, seed=42)
            mtl_base.fit(X_tr_valid, y_tr_valid)

            # Wrap in Cross Conformal Prediction (MAPIE v1.x) for calibrated 95% intervals
            mapie = CrossConformalRegressor(
                estimator=get_base_model(model_name, seed=42),
                confidence_level=1.0 - alpha,
                method="plus",
                cv=min(5, len(X_tr_valid)),
            )
            mapie.fit_conformalize(X_tr_valid, y_tr_valid)
            y_mtl, y_pis = mapie.predict_interval(X_te_aug)
            lower_ci = y_pis[:, 0, 0]
            upper_ci = y_pis[:, 1, 0]
            coverage = float(np.mean((y_true >= lower_ci) & (y_true <= upper_ci)))

            # Stage-2 MTL-RC metrics
            rmse_mtl = float(np.sqrt(mean_squared_error(y_true, y_mtl)))
            mae_mtl = float(mean_absolute_error(y_true, y_mtl))
            rmse_rel_stl = rmse_stl / rmse_mtl if rmse_mtl > 0 else 1.0  # >1.0 means MTL beats STL

            # TreeSHAP attribution (for tree-based models like XGBoost)
            top_aux_share = None
            if model_name == "xgboost":
                explainer = shap.TreeExplainer(mtl_base)
                shap_vals = np.abs(explainer.shap_values(X_te_aug)).mean(axis=0)
                shap_series = pd.Series(shap_vals, index=X_te_aug.columns)
                aux_mask = shap_series.index.str.startswith("stl_pred_")
                total_shap = shap_series.sum()
                if total_shap > 0:
                    top_aux_share = float(shap_series[aux_mask].sum() / total_shap)

            # Save Stage-2 artifact
            joblib.dump(mapie, run_art_dir / f"mtl_{t}_conformal.joblib")

            # Log metrics to MLflow
            mlflow.log_metrics({
                f"{t}_rmse_stl": rmse_stl,
                f"{t}_rmse_mtl": rmse_mtl,
                f"{t}_rmse_rel_stl": rmse_rel_stl,
                f"{t}_scaled_mae_mtl": mae_mtl / prop_range,
                f"{t}_conformal_coverage": coverage,
            })
            if top_aux_share is not None:
                mlflow.log_metric(f"{t}_aux_shap_share", top_aux_share)

            row = {
                "dataset": dataset_name,
                "fold": fold_id,
                "scenario": scenario,
                "target": t,
                "model": model_name,
                "chain_mode": chain_mode,
                "rmse_stl": round(rmse_stl, 4),
                "rmse_mtl": round(rmse_mtl, 4),
                "rmse_rel_stl": round(rmse_rel_stl, 4),
                "ci95_coverage": round(coverage, 3),
                "aux_shap_share": round(top_aux_share, 3) if top_aux_share is not None else None,
            }
            results.append(row)
            print(
                f"  [{t}] STL RMSE={rmse_stl:.3f} | MTL RMSE={rmse_mtl:.3f} | "
                f"Rel={rmse_rel_stl:.3f} | 95% CI Cov={coverage:.2%} | Aux SHAP={row['aux_shap_share']}"
            )

        res_df = pd.DataFrame(results)
        out_csv = RESULTS_DIR / f"results_{dataset_name}_f{fold_id}_{scenario}_{chain_mode}.csv"
        res_df.to_csv(out_csv, index=False)
        mlflow.log_artifact(str(out_csv))
        return res_df


if __name__ == "__main__":
    # Quick end-to-end smoke test on Guo-1000 (sparse-task: yield-strength at 25% retention)
    # and your Clinical Biomarkers dataset (sparse-task: AST at 25% retention)
    df1 = train_and_evaluate_chain(
        dataset_name="guo_1000",
        fold_id=0,
        scenario="sparse-task__yield-strength__25",
        model_name="xgboost",
        chain_mode="pred-other",
    )
    df2 = train_and_evaluate_chain(
        dataset_name="clinical_biomarkers",
        fold_id=0,
        scenario="sparse-task__AST__25",
        model_name="xgboost",
        chain_mode="pred-other",
    )
    print("\n[+] Smoke test complete! Saved models in artifacts/models/ and logged runs to MLflow.")