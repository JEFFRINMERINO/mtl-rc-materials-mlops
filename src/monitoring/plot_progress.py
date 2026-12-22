from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts/models")
RESULTS_DIR = Path("artifacts/results")
PLOTS_DIR = Path("artifacts/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8F9FB",
    "axes.edgecolor": "#CCCCCC",
    "grid.color": "#E2E6EC",
    "font.size": 10,
})


def load_results() -> pd.DataFrame:
    csv_files = sorted(RESULTS_DIR.glob("results_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No result CSVs found in {RESULTS_DIR}")
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["label_nl"] = df["dataset"] + "\n" + df["target"]
    df["label"] = df["dataset"] + " | " + df["target"]
    return df


# --- Plots 01 to 03: Metric Overview Bars ---
def plot_01_to_03(df: pd.DataFrame):
    # 01. Relative RMSE (STL / MTL) — > 1.0 means MTL-RC wins
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2CA02C" if v >= 1.0 else "#D62728" for v in df["rmse_rel_stl"]]
    bars = ax.bar(df["label_nl"], df["rmse_rel_stl"], color=colors, edgecolor="black", alpha=0.88)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="STL Baseline (Rel = 1.0)")
    ax.set_ylabel("Relative RMSE (STL / MTL)", fontsize=11)
    ax.set_title("Stage-2 MTL-RC vs Stage-1 STL (Sparse-Task 25% Retention, Fold 0)", fontsize=12, fontweight="bold")
    ax.set_ylim(0.90, max(1.12, df["rmse_rel_stl"].max() + 0.04))
    for bar, val in zip(bars, df["rmse_rel_stl"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.legend()
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_stl_vs_mtl_rmse_rel.png", dpi=240)
    plt.close(fig)

    # 02. MAPIE 95% Conformal Prediction Coverage
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(df["label_nl"], df["ci95_coverage"] * 100, color="#1F77B4", edgecolor="black", alpha=0.88)
    ax.axhline(95.0, color="#D62728", linestyle="--", linewidth=1.3, label="Target 95% Coverage")
    ax.set_ylabel("Empirical Coverage (%)", fontsize=11)
    ax.set_title("MAPIE Cross-Conformal 95% Interval Coverage per Target", fontsize=12, fontweight="bold")
    ax.set_ylim(80, 105)
    for bar, val in zip(bars, df["ci95_coverage"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.legend()
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_conformal_coverage.png", dpi=240)
    plt.close(fig)

    # 03. Auxiliary Prediction TreeSHAP Share
    shap_df = df.dropna(subset=["aux_shap_share"])
    if not shap_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(shap_df["label_nl"], shap_df["aux_shap_share"] * 100, color="#9467BD", edgecolor="black", alpha=0.88)
        ax.set_ylabel("Auxiliary Prediction SHAP Share (%)", fontsize=11)
        ax.set_title("How Much Stage-2 Relies on Stage-1 Auxiliary Predictions (TreeSHAP)", fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(60, shap_df["aux_shap_share"].max() * 100 + 12))
        for bar, val in zip(bars, shap_df["aux_shap_share"] * 100):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        plt.xticks(rotation=15)
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / "03_aux_shap_share.png", dpi=240)
        plt.close(fig)


# --- Plot 04: Shaded 95% Conformal Prediction Bands ---
def plot_04_conformal_bands(
    dataset="guo_1000",
    fold_id=0,
    scenario="sparse-task__yield-strength__25",
    target="yield-strength",
):
    fold_dir = PROCESSED_DIR / dataset / f"fold_{fold_id}"
    run_dir = ARTIFACTS_DIR / dataset / f"fold_{fold_id}" / scenario
    X_test = pd.read_csv(fold_dir / "X_test.csv")
    Y_test = pd.read_csv(fold_dir / "Y_test.csv")
    targets = list(Y_test.columns)

    stl_preds = {t: joblib.load(run_dir / f"stl_{t}.joblib").predict(X_test) for t in targets}
    aux_cols = [c for c in targets if c != target]
    aux_df = pd.DataFrame({f"stl_pred_{c}": stl_preds[c] for c in aux_cols}, index=X_test.index)
    X_aug = pd.concat([X_test.reset_index(drop=True), aux_df.reset_index(drop=True)], axis=1)

    mapie_model = joblib.load(run_dir / f"mtl_{target}_conformal.joblib")
    y_pred, y_pis = mapie_model.predict_interval(X_aug)
    y_true = Y_test[target].values
    low = y_pis[:, 0, 0]
    high = y_pis[:, 1, 0]
    covered = (y_true >= low) & (y_true <= high)

    order = np.argsort(y_true)
    sub = order[:60]
    x_idx = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(x_idx, low[sub], high[sub], color="#4C78A8", alpha=0.22, label="95% MAPIE Conformal Band")
    ax.plot(x_idx, y_pred[sub], color="#1F4E79", linewidth=1.8, label="MTL-RC Prediction")
    y_sub = y_true[sub]
    cov_sub = covered[sub]
    ax.scatter(x_idx[cov_sub], y_sub[cov_sub], color="#2CA02C", s=26, zorder=4, label=f"True Value (Covered: {covered.mean():.1%})")
    ax.scatter(x_idx[~cov_sub], y_sub[~cov_sub], color="#D62728", marker="x", s=45, zorder=5, label="Outside 95% Band")
    ax.set_title(f"Uncertainty-Aware Predictions: {dataset} — {target} (25% Label Retention, Fold {fold_id})", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Test Samples (Sorted by Actual Strength)")
    ax.set_ylabel(f"{target} (MPa)")
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_conformal_prediction_bands.png", dpi=240)
    plt.close(fig)
    return y_true, y_pred, stl_preds[target]


# --- Plot 05: TreeSHAP Beeswarm ---
def plot_05_shap_beeswarm(
    dataset="guo_1000",
    fold_id=0,
    scenario="sparse-task__yield-strength__25",
    target="yield-strength",
):
    fold_dir = PROCESSED_DIR / dataset / f"fold_{fold_id}"
    run_dir = ARTIFACTS_DIR / dataset / f"fold_{fold_id}" / scenario
    X_test = pd.read_csv(fold_dir / "X_test.csv")
    Y_test = pd.read_csv(fold_dir / "Y_test.csv")
    targets = list(Y_test.columns)

    stl_preds = {t: joblib.load(run_dir / f"stl_{t}.joblib").predict(X_test) for t in targets}
    aux_cols = [c for c in targets if c != target]
    aux_df = pd.DataFrame({f"stl_pred_{c}": stl_preds[c] for c in aux_cols})
    X_aug = pd.concat([X_test.reset_index(drop=True), aux_df.reset_index(drop=True)], axis=1)

    mapie_model = joblib.load(run_dir / f"mtl_{target}_conformal.joblib")
    if hasattr(mapie_model, "estimators_"):
        est = mapie_model.estimators_[0]
    elif hasattr(mapie_model, "_mapie_regressor") and hasattr(mapie_model._mapie_regressor, "estimator_"):
        est = mapie_model._mapie_regressor.estimator_.estimators_[0]
    elif hasattr(mapie_model, "_estimator"):
        est = mapie_model._estimator
    else:
        raise AttributeError(f"Could not extract XGBoost estimator from {type(mapie_model)}. Attrs: {dir(mapie_model)}")

    explainer = shap.TreeExplainer(est)
    shap_values = explainer(X_aug)

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=12, show=False)
    plt.title(f"TreeSHAP Feature Impact — {dataset} ({target})", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_shap_beeswarm_yield_strength.png", dpi=240, bbox_inches="tight")
    plt.close()


# --- Plot 06: Dumbbell Slope Chart (STL vs MTL RMSE) ---
def plot_06_dumbbell_stl_vs_mtl(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y_pos = np.arange(len(df))

    for i, row in df.iterrows():
        stl_v, mtl_v = row["rmse_stl"], row["rmse_mtl"]
        color = "#2CA02C" if mtl_v < stl_v else "#D62728"
        ax.plot([stl_v, mtl_v], [i, i], color=color, linewidth=2.6, zorder=2)
        pct = (stl_v - mtl_v) / stl_v * 100
        mid = (stl_v + mtl_v) / 2
        sign = f"-{pct:.1f}%" if pct > 0 else f"+{abs(pct):.1f}%"
        ax.text(mid, i + 0.2, sign, ha="center", va="bottom", fontsize=8.5, color=color, fontweight="bold")

    ax.scatter(df["rmse_stl"], y_pos, color="#7F7F7F", s=85, zorder=3, label="Stage-1 STL RMSE")
    ax.scatter(df["rmse_mtl"], y_pos, color="#1F77B4", s=95, zorder=4, label="Stage-2 MTL-RC RMSE")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["label"], fontsize=9.5)
    ax.set_xlabel("RMSE (Lower is Better)")
    ax.set_title("Stage-1 STL vs Stage-2 MTL-RC Error Shift (Fold 0, Sparse-Task 25%)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", loc="lower right")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "06_dumbbell_stl_vs_mtl.png", dpi=240)
    plt.close(fig)


# --- Plot 07: 2x2 Executive Summary Dashboard ---
def plot_07_executive_dashboard(df: pd.DataFrame, y_true, y_mtl, y_stl):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("MTL-RC MLOps Pipeline — Progress Snapshot (Fold 0, Sparse-Task 25%)", fontsize=14, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    colors = ["#2CA02C" if v >= 1.0 else "#D62728" for v in df["rmse_rel_stl"]]
    ax.barh(df["label"], df["rmse_rel_stl"], color=colors, edgecolor="black", alpha=0.88)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("1. Relative RMSE (STL / MTL > 1.0 Wins)", fontweight="bold")
    ax.set_xlim(0.92, max(1.10, df["rmse_rel_stl"].max() + 0.03))

    ax = axes[0, 1]
    ax.barh(df["label"], df["ci95_coverage"] * 100, color="#1F77B4", edgecolor="black", alpha=0.88)
    ax.axvline(95.0, color="#D62728", linestyle="--", linewidth=1.3, label="Target 95%")
    ax.set_title("2. MAPIE 95% Conformal Coverage (%)", fontweight="bold")
    ax.set_xlim(80, 105)
    ax.legend(loc="lower right")

    ax = axes[1, 0]
    shap_df = df.dropna(subset=["aux_shap_share"])
    ax.barh(shap_df["label"], shap_df["aux_shap_share"] * 100, color="#9467BD", edgecolor="black", alpha=0.88)
    ax.set_title("3. Stage-1 Auxiliary Prediction SHAP Share (%)", fontweight="bold")
    ax.set_xlim(0, 60)

    ax = axes[1, 1]
    err_stl = y_true - y_stl
    err_mtl = y_true - y_mtl
    ax.hist(err_stl, bins=22, alpha=0.45, color="#7F7F7F", label=f"STL (σ={err_stl.std():.1f})")
    ax.hist(err_mtl, bins=22, alpha=0.65, color="#2CA02C", label=f"MTL-RC (σ={err_mtl.std():.1f})")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("4. Residual Error Tightening (guo_1000 yield-strength)", fontweight="bold")
    ax.set_xlabel("Prediction Error (True − Predicted)")
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOTS_DIR / "07_dashboard_summary.png", dpi=240)
    plt.close(fig)


# --- Plot 08: Actual vs. Predicted Parity Scatter ---
def plot_08_parity_scatter(fold_id=0):
    configs = [
        ("guo_1000", "sparse-task__yield-strength__25", "yield-strength", "MPa"),
        ("clinical_biomarkers", "sparse-task__AST__25", "BIL", "µmol/L"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))

    for ax, (dataset, scenario, target, unit) in zip(axes, configs):
        fold_dir = PROCESSED_DIR / dataset / f"fold_{fold_id}"
        run_dir = ARTIFACTS_DIR / dataset / f"fold_{fold_id}" / scenario
        X_test = pd.read_csv(fold_dir / "X_test.csv")
        Y_test = pd.read_csv(fold_dir / "Y_test.csv")
        targets = list(Y_test.columns)

        stl_preds = {t: joblib.load(run_dir / f"stl_{t}.joblib").predict(X_test) for t in targets}
        aux_cols = [c for c in targets if c != target]
        aux_df = pd.DataFrame({f"stl_pred_{c}": stl_preds[c] for c in aux_cols})
        X_aug = pd.concat([X_test.reset_index(drop=True), aux_df.reset_index(drop=True)], axis=1)

        mapie_model = joblib.load(run_dir / f"mtl_{target}_conformal.joblib")
        y_mtl, _ = mapie_model.predict_interval(X_aug)
        y_stl = stl_preds[target]
        y_true = Y_test[target].values

        lo = min(y_true.min(), y_stl.min(), y_mtl.min())
        hi = max(y_true.max(), y_stl.max(), y_mtl.max())

        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Ideal (y = x)")
        ax.scatter(y_true, y_stl, color="#7F7F7F", alpha=0.5, s=26, label="Stage-1 STL")
        ax.scatter(y_true, y_mtl, color="#1F77B4", alpha=0.7, s=28, label="Stage-2 MTL-RC")
        ax.set_title(f"{dataset} — {target}\nActual vs. Predicted (Fold {fold_id})", fontweight="bold")
        ax.set_xlabel(f"Actual {target} ({unit})")
        ax.set_ylabel(f"Predicted {target} ({unit})")
        ax.legend(frameon=True, facecolor="white")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "08_parity_scatter_stl_vs_mtl.png", dpi=240)
    plt.close(fig)


# --- Plot 09: Target Correlation Heatmaps ---
def plot_09_target_correlations(fold_id=0):
    datasets = ["guo_1000", "clinical_biomarkers"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    for ax, ds in zip(axes, datasets):
        y_full = pd.read_csv(PROCESSED_DIR / ds / f"fold_{fold_id}" / "Y_train__full.csv")
        corr = y_full.corr()
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(corr.columns)))
        ax.set_yticks(np.arange(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=20, ha="right", fontsize=9)
        ax.set_yticklabels(corr.columns, fontsize=9)
        ax.set_title(f"{ds} — Target Correlations\n(Real Y_train__full, Fold {fold_id})", fontweight="bold")

        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                val = corr.values[i, j]
                txt_color = "white" if abs(val) > 0.65 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "09_target_correlation_heatmaps.png", dpi=240)
    plt.close(fig)


# --- Plot 10: Conformal Interval Width vs. Absolute Error ---
def plot_10_interval_width_vs_error(
    dataset="guo_1000",
    fold_id=0,
    scenario="sparse-task__yield-strength__25",
    target="yield-strength",
):
    fold_dir = PROCESSED_DIR / dataset / f"fold_{fold_id}"
    run_dir = ARTIFACTS_DIR / dataset / f"fold_{fold_id}" / scenario
    X_test = pd.read_csv(fold_dir / "X_test.csv")
    Y_test = pd.read_csv(fold_dir / "Y_test.csv")
    targets = list(Y_test.columns)

    stl_preds = {t: joblib.load(run_dir / f"stl_{t}.joblib").predict(X_test) for t in targets}
    aux_cols = [c for c in targets if c != target]
    aux_df = pd.DataFrame({f"stl_pred_{c}": stl_preds[c] for c in aux_cols})
    X_aug = pd.concat([X_test.reset_index(drop=True), aux_df.reset_index(drop=True)], axis=1)

    mapie_model = joblib.load(run_dir / f"mtl_{target}_conformal.joblib")
    y_pred, y_pis = mapie_model.predict_interval(X_aug)
    y_true = Y_test[target].values

    width = y_pis[:, 1, 0] - y_pis[:, 0, 0]
    abs_err = np.abs(y_true - y_pred)
    covered = (y_true >= y_pis[:, 0, 0]) & (y_true <= y_pis[:, 1, 0])

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.scatter(width[covered], abs_err[covered], color="#2CA02C", alpha=0.68, s=36, label="Inside 95% CI")
    ax.scatter(width[~covered], abs_err[~covered], color="#D62728", marker="x", s=55, label="Outside 95% CI")
    ax.plot([width.min(), width.max()], [width.min() / 2, width.max() / 2], "k--", linewidth=1.2, label="Half-Width Boundary")
    ax.set_title(f"Conformal Calibration: Interval Width vs. Absolute Error\n{dataset} — {target} (Fold {fold_id})", fontweight="bold")
    ax.set_xlabel("95% MAPIE Interval Width (MPa)")
    ax.set_ylabel("Absolute Prediction Error |True − Predicted| (MPa)")
    ax.legend(frameon=True, facecolor="white")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "10_interval_width_vs_error.png", dpi=240)
    plt.close(fig)


# --- Plot 11: Real Sparsity Mask Heatmap ---
def plot_11_sparsity_mask_heatmap(dataset="guo_1000", fold_id=0, scenario="sparse-task__yield-strength__25"):
    y_sparse = pd.read_csv(PROCESSED_DIR / dataset / f"fold_{fold_id}" / f"Y_train__{scenario}.csv")
    present_matrix = y_sparse.iloc[:80].notna().astype(int).T

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.imshow(present_matrix.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(present_matrix.index)))
    ax.set_yticklabels(present_matrix.index, fontsize=10, fontweight="bold")
    ax.set_xlabel("Training Sample Index (First 80 of 800 Rows in Fold 0)")
    ax.set_title(
        f"Real Sparsity Mask Used for Training — {dataset} ({scenario})\nGreen = Labeled | Red = Masked (Missing Lab Test)",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "11_sparsity_mask_heatmap.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    df = load_results()
    plot_01_to_03(df)
    y_true, y_mtl, y_stl = plot_04_conformal_bands()
    plot_05_shap_beeswarm()
    plot_06_dumbbell_stl_vs_mtl(df)
    plot_07_executive_dashboard(df, y_true, y_mtl, y_stl)
    plot_08_parity_scatter()
    plot_09_target_correlations()
    plot_10_interval_width_vs_error()
    plot_11_sparsity_mask_heatmap()
    print(f"[+] Saved all 11 plots to {PLOTS_DIR.resolve()}")