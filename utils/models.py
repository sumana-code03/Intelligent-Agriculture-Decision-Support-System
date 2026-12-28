"""Cached ML model loaders, inference helpers, and evaluation bundles."""

from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from utils.data import (
    CROP_CLASS_MAP,
    CROP_DIR,
    CROP_FEATURES,
    YIELD_FEATURES,
    YIELD_TARGET,
    load_crop_data,
    load_yield_data,
)

RANDOM_STATE = 42


@st.cache_resource
def load_crop_bundle() -> dict[str, Any]:
    """Load the saved Random Forest crop model and a valid StandardScaler.

    Note: The legacy minmaxscaler.pkl in crop/ was fitted on a single row and
    standscaler.pkl holds identity parameters, so we fit a clean StandardScaler
    on Crop_recommendation.csv to preserve model.pkl's 99.8% accuracy across all
    22 crop classes without modifying the user's original pickle files.
    """
    df = load_crop_data()
    X = df[CROP_FEATURES].values
    y = df["label"].values

    scaler = StandardScaler().fit(X)
    with open(CROP_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)

    X_scaled = scaler.transform(X)
    preds = [CROP_CLASS_MAP[int(c)] for c in model.predict(X_scaled)]
    dataset_accuracy = float(np.mean(np.array(preds) == y))

    feature_importance = pd.DataFrame(
        {
            "feature": CROP_FEATURES,
            "importance": model.feature_importances_ * 100.0,
        }
    ).sort_values("importance", ascending=False)

    return {
        "model": model,
        "scaler": scaler,
        "accuracy": dataset_accuracy,
        "feature_importance": feature_importance,
    }


def predict_crop(values: dict[str, float]) -> dict[str, Any]:
    """Predict the best crop and ranked top-5 class probabilities."""
    bundle = load_crop_bundle()
    model = bundle["model"]
    scaler = bundle["scaler"]

    row = np.array([[values[feat] for feat in CROP_FEATURES]], dtype=float)
    row_scaled = scaler.transform(row)

    probs = model.predict_proba(row_scaled)[0]
    classes = [CROP_CLASS_MAP[int(c)] for c in model.classes_]

    prob_df = (
        pd.DataFrame({"crop": classes, "probability": probs * 100.0})
        .sort_values("probability", ascending=False)
        .reset_index(drop=True)
    )
    best_crop = str(prob_df.iloc[0]["crop"])
    confidence = float(prob_df.iloc[0]["probability"])

    return {
        "crop": best_crop,
        "confidence": confidence,
        "top5": prob_df.head(5),
        "all_probs": prob_df,
    }


def _compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_features: int
) -> dict[str, float]:
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2),
        "Adj_R2": float(adj_r2),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
        "MAPE_%": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "Explained_Var": float(explained_variance_score(y_true, y_pred)),
        "Max_Error": float(max_error(y_true, y_pred)),
    }


@st.cache_resource
def load_yield_bundle() -> dict[str, Any]:
    """Train and cache the three yield regression models from yield_dataclean.ipynb."""
    df = load_yield_data()
    X = df[YIELD_FEATURES].copy()
    y = df[YIELD_TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Raw-scale Linear Regression solely for directly interpretable kg/ha contributions
    lr_raw = LinearRegression().fit(X_train, y_train)

    specs = {
        "Linear Regression": (LinearRegression(), X_train_scaled, X_test_scaled),
        "XGBoost": (
            XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            ),
            X_train,
            X_test,
        ),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            X_train,
            X_test,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fitted_models: dict[str, Any] = {}
    metrics_rows: list[dict[str, Any]] = []
    test_preds: dict[str, np.ndarray] = {}

    for name, (model, X_tr, X_te) in specs.items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_train)
        train_time = time.perf_counter() - t0

        y_pred_tr = model.predict(X_tr)
        y_pred_te = model.predict(X_te)

        tr_m = _compute_regression_metrics(y_train.values, y_pred_tr, X.shape[1])
        te_m = _compute_regression_metrics(y_test.values, y_pred_te, X.shape[1])

        cv_out = cross_validate(
            model,
            X_tr,
            y_train,
            cv=cv,
            scoring=("r2", "neg_root_mean_squared_error"),
            n_jobs=1,
        )

        fitted_models[name] = model
        test_preds[name] = y_pred_te
        metrics_rows.append(
            {
                "Model": name,
                "Test R²": te_m["R2"],
                "Adj. R²": te_m["Adj_R2"],
                "CV R²": float(cv_out["test_r2"].mean()),
                "Train R²": tr_m["R2"],
                "R² Gap": tr_m["R2"] - te_m["R2"],
                "RMSE (kg/ha)": te_m["RMSE"],
                "MAE (kg/ha)": te_m["MAE"],
                "MAPE (%)": te_m["MAPE_%"],
                "Train time (s)": float(train_time),
            }
        )

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values("Test R²", ascending=False)
        .reset_index(drop=True)
    )

    # Normalized feature importances (%) for fair side-by-side comparison
    lr_abs = np.abs(fitted_models["Linear Regression"].coef_)
    xgb_imp = fitted_models["XGBoost"].feature_importances_
    rf_imp = fitted_models["Random Forest"].feature_importances_

    imp_rows = []
    for i, feat in enumerate(YIELD_FEATURES):
        imp_rows.append(
            {"Feature": feat, "Model": "Linear Regression", "Importance": float(lr_abs[i] / lr_abs.sum() * 100)}
        )
        imp_rows.append(
            {"Feature": feat, "Model": "XGBoost", "Importance": float(xgb_imp[i] / xgb_imp.sum() * 100)}
        )
        imp_rows.append(
            {"Feature": feat, "Model": "Random Forest", "Importance": float(rf_imp[i] / rf_imp.sum() * 100)}
        )

    # Subsample test predictions for fast, crisp Altair scatter plots
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(y_test), size=min(800, len(y_test)), replace=False)
    sample_actual = y_test.values[sample_idx]
    diag_df = pd.DataFrame(
        {
            "Actual": np.tile(sample_actual, 3),
            "Predicted": np.concatenate(
                [
                    test_preds["Linear Regression"][sample_idx],
                    test_preds["XGBoost"][sample_idx],
                    test_preds["Random Forest"][sample_idx],
                ]
            ),
            "Model": (
                ["Linear Regression"] * len(sample_idx)
                + ["XGBoost"] * len(sample_idx)
                + ["Random Forest"] * len(sample_idx)
            ),
        }
    )

    feature_means = X_train.mean().to_dict()
    baseline_yield = float(lr_raw.predict(pd.DataFrame([feature_means]))[0])

    return {
        "models": fitted_models,
        "scaler": scaler,
        "lr_raw": lr_raw,
        "metrics_df": metrics_df,
        "importance_df": pd.DataFrame(imp_rows),
        "diag_df": diag_df,
        "feature_means": feature_means,
        "baseline_yield": baseline_yield,
        "dataset_mean_yield": float(y.mean()),
        "dataset_yield_values": np.sort(y.values),
    }


def predict_yield_all(values: dict[str, float | int]) -> dict[str, float]:
    """Predict crop yield (kg/ha) from all three trained regression models."""
    bundle = load_yield_bundle()
    row_df = pd.DataFrame([{feat: values[feat] for feat in YIELD_FEATURES}])
    row_scaled = bundle["scaler"].transform(row_df)

    return {
        "Linear Regression": float(bundle["models"]["Linear Regression"].predict(row_scaled)[0]),
        "XGBoost": float(bundle["models"]["XGBoost"].predict(row_df)[0]),
        "Random Forest": float(bundle["models"]["Random Forest"].predict(row_df)[0]),
    }


def compute_yield_contributions(values: dict[str, float | int]) -> pd.DataFrame:
    """Compute each feature's kg/ha contribution relative to the training mean."""
    bundle = load_yield_bundle()
    lr_raw = bundle["lr_raw"]
    means = bundle["feature_means"]

    rows = []
    for coef, feat in zip(lr_raw.coef_, YIELD_FEATURES):
        delta = float(values[feat]) - float(means[feat])
        contrib = float(coef * delta)
        rows.append(
            {
                "Feature": feat,
                "Contribution": contrib,
                "Direction": "Positive" if contrib >= 0 else "Negative",
            }
        )
    return pd.DataFrame(rows).sort_values("Contribution", ascending=False)


def build_sensitivity_curve(
    values: dict[str, float | int], sweep_feature: str, model_name: str
) -> pd.DataFrame:
    """Sweep one yield feature across its range for both Standard and Improved seeds."""
    df = load_yield_data()
    bundle = load_yield_bundle()
    model = bundle["models"][model_name]
    scaler = bundle["scaler"]

    f_min = float(df[sweep_feature].min())
    f_max = float(df[sweep_feature].max())
    if sweep_feature == "Irrigation_Schedule":
        grid = np.arange(int(f_min), int(f_max) + 1)
    else:
        grid = np.linspace(f_min, f_max, 45)

    rows = []
    for seed_val, seed_label in [(0, "Standard seed"), (1, "Improved seed")]:
        batch = pd.DataFrame([{feat: values[feat] for feat in YIELD_FEATURES}] * len(grid))
        batch["Seed_Variety"] = seed_val
        batch[sweep_feature] = grid
        X_in = scaler.transform(batch) if model_name == "Linear Regression" else batch
        preds = model.predict(X_in)
        for x_val, y_val in zip(grid, preds):
            rows.append(
                {
                    "FeatureValue": float(x_val),
                    "PredictedYield": float(y_val),
                    "Seed": seed_label,
                }
            )
    return pd.DataFrame(rows)
