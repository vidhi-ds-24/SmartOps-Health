
"""Global residual LightGBM forecasting for SmartOps-Health.

Predicts changes in occupancy rather than absolute occupancy.

Final forecast:
    prediction = beds_lag1 + predicted_residual

where:
    residual = y - beds_lag1
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from smartops.features import FEATURES


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    mask = np.isfinite(actual) & np.isfinite(predicted)

    if not mask.any():
        return None

    return float(mean_absolute_error(actual[mask], predicted[mask]))


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare only the approved forecasting features."""

    X = df[list(FEATURES)].copy()

    categorical_cols = ["state"]

    for col in categorical_cols:
        X[col] = (
            X[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype("category")
        )

    numeric_cols = [
        col for col in FEATURES
        if col not in categorical_cols
    ]

    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X[numeric_cols] = X[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    return X


def score_lightgbm(
    features_path: Path,
    predictions_path: Path,
    metrics_path: Path,
    model_path: Path,
    random_state: int = 42,
) -> dict:
    """Train and evaluate a global residual LightGBM model."""

    features_path = Path(features_path)
    predictions_path = Path(predictions_path)
    metrics_path = Path(metrics_path)
    model_path = Path(model_path)

    if not features_path.exists():
        raise FileNotFoundError(
            f"{features_path} not found. Run `uv run smartops data` first."
        )

    df = pd.read_parquet(features_path)

    required = {
        "hospital_pk",
        "origin_week",
        "target_week",
        "period",
        "hospital_split",
        "y",
        "beds_lag1",
        *FEATURES,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"features.parquet is missing columns: {sorted(missing)}"
        )

    df["target_week"] = pd.to_datetime(
        df["target_week"], errors="coerce"
    )

    df["origin_week"] = pd.to_datetime(
        df["origin_week"], errors="coerce"
    )

    df["y"] = pd.to_numeric(
        df["y"], errors="coerce"
    )

    df["beds_lag1"] = pd.to_numeric(
        df["beds_lag1"], errors="coerce"
    )

    # Restrict to the same hospital population as the ARIMA experiment.
    df = df.loc[
        (df["hospital_split"].astype(str) == "train")
        & df["period"].isin(["train", "val", "test"])
    ].copy()

    if df.empty:
        raise ValueError("No eligible rows found.")

    df = df.sort_values(
        ["hospital_pk", "target_week"]
    ).reset_index(drop=True)

    # Residual target: next week's occupancy minus current occupancy.
    df["residual"] = df["y"] - df["beds_lag1"]

    # Only rows with both a target and persistence forecast are usable.
    valid_target = (
        df["y"].notna()
        & df["beds_lag1"].notna()
        & np.isfinite(df["residual"])
    )

    train_mask = (
        (df["period"] == "train") & valid_target
    )

    val_mask = (
        (df["period"] == "val") & valid_target
    )

    test_mask = (
        (df["period"] == "test") & valid_target
    )

    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError(
            "Train, validation and test must all contain valid "
            "targets and beds_lag1 values."
        )

    X = _prepare_features(df)

    y_residual = df["residual"]

    X_train = X.loc[train_mask]
    y_train = y_residual.loc[train_mask]

    X_val = X.loc[val_mask]
    y_val = y_residual.loc[val_mask]

    print("\nGLOBAL RESIDUAL LIGHTGBM")
    print("=" * 65)
    print(f"Features: {len(FEATURES)}")
    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_val):,}")
    print(f"Test rows: {int(test_mask.sum()):,}")
    print(f"Training hospitals: {df['hospital_pk'].nunique():,}")
    print("\nFeatures used:")

    for feature in FEATURES:
        print(f"  - {feature}")

    print("\nResidual target statistics:")
    print(f"Mean: {y_train.mean():.4f}")
    print(f"Std: {y_train.std():.4f}")
    print(f"Median: {y_train.median():.4f}")

    params = dict(
        objective="regression_l1",
        n_estimators=5000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )

    categorical_cols = ["state"]

    # ---------------------------------------------------------
    # Stage 1: train on train data and select iterations on val.
    # ---------------------------------------------------------

    print("\nFitting residual model...")

    selector = lgb.LGBMRegressor(**params)

    selector.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="l1",
        categorical_feature=categorical_cols,
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=150,
                verbose=True,
            ),
            lgb.log_evaluation(period=250),
        ],
    )

    best_iteration = int(
        selector.best_iteration_ or params["n_estimators"]
    )

    print(f"\nSelected iterations: {best_iteration}")

    # Validation forecast = persistence + predicted residual.
    val_residual_predictions = selector.predict(
        X_val,
        num_iteration=best_iteration,
    )

    val_predictions = (
        df.loc[val_mask, "beds_lag1"].to_numpy(dtype=float)
        + val_residual_predictions
    )

    # Occupancy cannot be negative.
    val_predictions = np.maximum(val_predictions, 0.0)

    # ---------------------------------------------------------
    # Stage 2: refit on train + validation.
    # ---------------------------------------------------------

    train_val_mask = (
        df["period"].isin(["train", "val"])
        & valid_target
    )

    final_params = params.copy()
    final_params["n_estimators"] = best_iteration

    final_model = lgb.LGBMRegressor(**final_params)

    final_model.fit(
        X.loc[train_val_mask],
        y_residual.loc[train_val_mask],
        categorical_feature=categorical_cols,
    )

    # Test forecast = persistence + predicted residual.
    test_residual_predictions = final_model.predict(
        X.loc[test_mask]
    )

    test_predictions = (
        df.loc[test_mask, "beds_lag1"].to_numpy(dtype=float)
        + test_residual_predictions
    )

    test_predictions = np.maximum(test_predictions, 0.0)

    # ---------------------------------------------------------
    # Save predictions.
    # ---------------------------------------------------------

    pred_df = df.loc[
        val_mask | test_mask,
        [
            "hospital_pk",
            "origin_week",
            "target_week",
            "period",
            "y",
            "beds_lag1",
            "residual",
        ],
    ].copy()

    pred_df["prediction"] = np.nan
    pred_df["predicted_residual"] = np.nan
    pred_df["persistence"] = pred_df["beds_lag1"]

    pred_df.loc[
        val_mask, "prediction"
    ] = val_predictions

    pred_df.loc[
        test_mask, "prediction"
    ] = test_predictions

    pred_df.loc[
        val_mask, "predicted_residual"
    ] = val_residual_predictions

    pred_df.loc[
        test_mask, "predicted_residual"
    ] = test_residual_predictions

    predictions_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    pred_df.to_parquet(
        predictions_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Save final model.
    # ---------------------------------------------------------

    model_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    final_model.booster_.save_model(str(model_path))

    # ---------------------------------------------------------
    # Feature importance.
    # ---------------------------------------------------------

    importance = dict(
        zip(
            FEATURES,
            final_model.booster_.feature_importance(
                importance_type="gain"
            ).tolist(),
        )
    )

    # ---------------------------------------------------------
    # Evaluation.
    # ---------------------------------------------------------

    metrics = {
        "model": "Global Residual LightGBM",
        "target": "y - beds_lag1",
        "forecast_formula": (
            "prediction = max(0, beds_lag1 + predicted_residual)"
        ),
        "best_iteration": best_iteration,
        "features": list(FEATURES),
        "n_features": len(FEATURES),
        "hospital_scope": "hospital_split=train only",
        "evaluation": (
            "Validation: fit on train; test: refit on train+validation "
            "using validation-selected iteration count"
        ),
        "training_hospitals": int(
            df["hospital_pk"].nunique()
        ),
        "feature_importance_gain": importance,
        "groups": {},
    }

    for period in ("val", "test"):

        part = pred_df.loc[
            pred_df["period"] == period
        ]

        actual = part["y"].to_numpy(dtype=float)
        prediction = part["prediction"].to_numpy(dtype=float)
        persistence = part["persistence"].to_numpy(dtype=float)

        common = (
            np.isfinite(actual)
            & np.isfinite(prediction)
            & np.isfinite(persistence)
        )

        metrics["groups"][period] = {
            "residual_lightgbm_mae": _mae(
                actual[common], prediction[common]
            ),
            "persistence_mae": _mae(
                actual[common], persistence[common]
            ),
            "improvement_vs_persistence": (
                _mae(actual[common], persistence[common])
                - _mae(actual[common], prediction[common])
            ),
            "common_rows": int(common.sum()),
        }

    metrics_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Print results.
    # ---------------------------------------------------------

    print("\nFINAL EVALUATION")
    print("=" * 65)

    for period, values in metrics["groups"].items():

        print(f"\n{period.upper()}")

        print(
            f"Residual LightGBM MAE: "
            f"{values['residual_lightgbm_mae']:.5f}"
        )

        print(
            f"Persistence MAE: "
            f"{values['persistence_mae']:.5f}"
        )

        print(
            f"Improvement: "
            f"{values['improvement_vs_persistence']:.5f}"
        )

        print(
            f"Common rows: {values['common_rows']:,}"
        )

    print("\nFEATURE IMPORTANCE (GAIN)")

    for feature, value in sorted(
        importance.items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"{feature}: {value:.2f}")

    print(f"\nSaved predictions: {predictions_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved model: {model_path}")

    return metrics


