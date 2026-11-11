
"""Per-hospital ARIMA rolling one-step-ahead forecasting."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    mask = np.isfinite(actual) & np.isfinite(predicted)

    if not mask.any():
        return None

    return float(np.mean(np.abs(actual[mask] - predicted[mask])))


def score_arima(
    features_path: Path,
    predictions_path: Path,
    metrics_path: Path,
    order: tuple[int, int, int] = (1, 1, 1),
    min_train_points: int = 30,
) -> dict:
    """
    Fit one ARIMA model per training hospital.

    Fit on training observations only.
    Forecast validation and test one week ahead.
    Append each actual observation only AFTER forecasting it.
    Keep missing observations as NaN to preserve weekly spacing.
    """

    # Load the required columns.
    con = duckdb.connect()

    try:
        df = con.execute(
            """
            SELECT
                hospital_pk,
                target_week,
                period,
                hospital_split,
                y,
                beds_lag1
            FROM read_parquet(?)
            WHERE hospital_split = 'train'
              AND period IN ('train', 'val', 'test')
            ORDER BY hospital_pk, target_week
            """,
            [str(features_path)],
        ).df()
    finally:
        con.close()

    if df.empty:
        raise FileNotFoundError(
            f"No training-hospital data found in {features_path}. "
            "Run `uv run smartops data` first."
        )

    df["target_week"] = pd.to_datetime(df["target_week"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["beds_lag1"] = pd.to_numeric(df["beds_lag1"], errors="coerce")

    all_predictions = []

    fitted = 0
    skipped_short = 0
    failed = 0

    hospitals = list(df.groupby("hospital_pk", sort=False))
    total = len(hospitals)

    print(f"Starting ARIMA{order} for {total:,} hospitals")

    for i, (hospital, group) in enumerate(hospitals, start=1):

        group = group.sort_values("target_week").reset_index(drop=True)

        # --------------------------------------------------
        # 1. Fit using TRAIN observations only
        # --------------------------------------------------

        train = group[group["period"] == "train"]

        y_train = train["y"].to_numpy(dtype=float)

        if np.isfinite(y_train).sum() < min_train_points:
            skipped_short += 1
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model = ARIMA(
                    y_train,
                    order=order,
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                    missing="none",
                    trend='n'
                )

                result = model.fit()

            fitted += 1

        except Exception as exc:
            failed += 1

            if failed <= 5:
                print(
                    f"Fit failed for hospital {hospital}: "
                    f"{type(exc).__name__}: {exc}"
                )

            continue

        # --------------------------------------------------
        # 2. Rolling validation/test forecasts
        # --------------------------------------------------

        evaluation = group[
            group["period"].isin(["val", "test"])
        ]

        for row in evaluation.itertuples(index=False):

            actual = (
                float(row.y)
                if pd.notna(row.y)
                else np.nan
            )

            try:
                # Forecast BEFORE observing this week's actual.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    prediction = float(
                        np.asarray(
                            result.forecast(steps=1)
                        ).reshape(-1)[0]
                    )

                persistence = (
                    float(row.beds_lag1)
                    if pd.notna(row.beds_lag1)
                    else np.nan
                )

                all_predictions.append(
                    {
                        "hospital_pk": hospital,
                        "target_week": row.target_week,
                        "period": row.period,
                        "actual": actual,
                        "prediction": prediction,
                        "persistence": persistence,
                    }
                )

            except Exception as exc:
                failed += 1

                if failed <= 5:
                    print(
                        f"Forecast failed for hospital {hospital}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                break

            # --------------------------------------------------
            # 3. Update AFTER forecasting
            # --------------------------------------------------

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    result = result.extend(
                        np.array([actual], dtype=float)
                    )

            except Exception as exc:
                failed += 1

                if failed <= 5:
                    print(
                        f"Update failed for hospital {hospital}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                break

        # Progress reporting.
        if i % 500 == 0 or i == total:
            print(
                f"Processed {i:,}/{total:,} hospitals | "
                f"fitted={fitted:,} | "
                f"skipped={skipped_short:,} | "
                f"failures={failed:,}"
            )

    # --------------------------------------------------
    # 4. Save predictions
    # --------------------------------------------------

    pred_df = pd.DataFrame(all_predictions)

    predictions_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pred_df.to_parquet(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------
    # 5. Calculate metrics
    # --------------------------------------------------

    metrics = {
        "model": "ARIMA",
        "order": list(order),
        "evaluation": (
            "Rolling one-step-ahead; fitted on train only; "
            "actual appended after forecast; fixed parameters"
        ),
        "hospital_scope": "hospital_split=train only",
        "fitted_hospitals": fitted,
        "skipped_short_history": skipped_short,
        "fit_or_forecast_failures": failed,
        "groups": {},
    }

    for period in ("val", "test"):

        part = pred_df[
            pred_df["period"] == period
        ]

        actual = part["actual"].to_numpy(dtype=float)
        arima = part["prediction"].to_numpy(dtype=float)
        persistence = part["persistence"].to_numpy(dtype=float)

        common = (
            np.isfinite(actual)
            & np.isfinite(arima)
            & np.isfinite(persistence)
        )

        metrics["groups"][period] = {
            "n_arima": int(
                (np.isfinite(actual) & np.isfinite(arima)).sum()
            ),
            "arima_mae": _mae(actual, arima),
            "common_rows": int(common.sum()),
            "arima_mae_common": _mae(
                actual[common],
                arima[common],
            ),
            "persistence_mae_common": _mae(
                actual[common],
                persistence[common],
            ),
        }

    # --------------------------------------------------
    # 6. Save metrics
    # --------------------------------------------------

    metrics_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nARIMA evaluation complete.")
    print(f"Fitted hospitals: {fitted}")
    print(f"Skipped hospitals: {skipped_short}")
    print(f"Failures: {failed}")

    for period, values in metrics["groups"].items():

        print(f"\n{period.upper()}")

        print(
            f"ARIMA MAE: "
            f"{values['arima_mae_common']}"
        )

        print(
            f"Persistence MAE: "
            f"{values['persistence_mae_common']}"
        )

        print(
            f"Common evaluation rows: "
            f"{values['common_rows']:,}"
        )

    print(f"\nSaved predictions: {predictions_path}")
    print(f"Saved metrics: {metrics_path}")

    return metrics
