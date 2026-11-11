"""Stage 1 and 2 models for the escalation ladder.

All fitting and model selection use training and validation periods only. The
test period is intentionally excluded here; it is reserved for the final run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from smartops.config import PATHS, RANDOM_SEED
from smartops.features import FEATURES


QUANTILES = (0.10, 0.50, 0.90)
NUMERIC_FEATURES = tuple(name for name in FEATURES if name != "state")
INPUT_FEATURES = (*NUMERIC_FEATURES, "state")
STAGE_NUMERIC_FEATURES = (
    "momentum", "slope_4w", "mean_reversion_distance_8w", "occupancy_rate_lag1",
    "holiday_week", "week_sin", "week_cos",
)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year + 1, 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _holiday_dates(year: int) -> set[date]:
    # Federal holidays; observed dates are included when the holiday lands on a weekend.
    fixed = [date(year, month, day) for month, day in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))]
    holidays = set(fixed)
    holidays.update(
        {
            _nth_weekday(year, 1, 0, 3),
            _nth_weekday(year, 2, 0, 3),
            _last_weekday(year, 5, 0),
            _nth_weekday(year, 9, 0, 1),
            _nth_weekday(year, 10, 0, 2),
            _nth_weekday(year, 11, 3, 4),
        }
    )
    for day in fixed:
        if day.weekday() == 5:
            holidays.add(day - timedelta(days=1))
        elif day.weekday() == 6:
            holidays.add(day + timedelta(days=1))
    return holidays


def _load_rows(features_path: Path, history_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_parquet(features_path)
    required = {
        "hospital_pk", "period", "hospital_split", "y", "beds_lag1", "beds_lag2",
        *INPUT_FEATURES,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"features.parquet is missing columns: {missing}")

    df = df.loc[
        df["period"].isin(["train", "val"])
        & df["hospital_split"].isin(["train", "holdout"])
    ].copy()
    for col in ("y", "beds_lag1", "beds_lag2", *NUMERIC_FEATURES):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("origin_week", "target_week"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["change"] = df["y"] - df["beds_lag1"]
    df["momentum"] = df["beds_lag1"] - df["beds_lag2"]
    df["slope_4w"] = (
        3 * df["beds_lag1"] + df["beds_lag2"] - df["beds_lag3"] - 3 * df["beds_lag4"]
    ) / 10.0
    df["occupancy_rate_lag1"] = (
        df["beds_lag1"] / pd.to_numeric(df["capacity_lag1"], errors="coerce").replace(0, np.nan)
    )
    history_path = Path(history_path or (PATHS.clean / "beds_weekly.parquet"))
    if history_path.exists():
        history = pd.read_parquet(history_path, columns=["hospital_pk", "week", "beds_used"])
        history["week"] = pd.to_datetime(history["week"], errors="coerce")
        history["beds_used"] = pd.to_numeric(history["beds_used"], errors="coerce")
        history = history.sort_values(["hospital_pk", "week"])
        history["mean_8w"] = history.groupby("hospital_pk", sort=False)["beds_used"].transform(
            lambda values: values.rolling(8, min_periods=8).mean()
        )
        df = df.merge(
            history[["hospital_pk", "week", "mean_8w"]],
            left_on=["hospital_pk", "origin_week"], right_on=["hospital_pk", "week"],
            how="left", validate="many_to_one",
        ).drop(columns="week")
        df["mean_reversion_distance_8w"] = df["beds_lag1"] - df["mean_8w"]
        df = df.drop(columns="mean_8w")
    else:
        df["mean_reversion_distance_8w"] = np.nan
    dates_by_year = {year: _holiday_dates(year) for year in range(2019, 2032)}
    df["holiday_week"] = [
        int(any(day in dates_by_year.get(week.year, set()) for day in
                (week.date() + timedelta(days=offset) for offset in range(7))))
        if pd.notna(week) else 0
        for week in df["target_week"]
    ]
    df["week_sin"] = np.sin(2 * math.pi * (df["week_of_year"] - 1) / 52.0)
    df["week_cos"] = np.cos(2 * math.pi * (df["week_of_year"] - 1) / 52.0)
    return df


def _linear_features(df: pd.DataFrame) -> pd.DataFrame:
    # Stage 1 adds momentum to the shared lagged inputs. Missing values are
    # imputed from train rows only by the estimator pipeline.
    columns = [*STAGE_NUMERIC_FEATURES, "state"]
    return df[columns].copy()


def _skill(actual: np.ndarray, prediction: np.ndarray, persistence: np.ndarray) -> float | None:
    baseline = float(np.mean(np.abs(actual - persistence)))
    if not np.isfinite(baseline) or baseline == 0:
        return None
    return float(1.0 - np.mean(np.abs(actual - prediction)) / baseline)


def _score_group(part: pd.DataFrame, prediction: np.ndarray, p10=None, p50=None, p90=None) -> dict:
    actual = part["y"].to_numpy(dtype=float)
    persistence = part["beds_lag1"].to_numpy(dtype=float)
    mask = np.isfinite(actual) & np.isfinite(persistence) & np.isfinite(prediction)
    actual, persistence, prediction = actual[mask], persistence[mask], prediction[mask]
    result = {
        "rows": int(mask.sum()),
        "mae": float(np.mean(np.abs(actual - prediction))) if mask.any() else None,
        "persistence_mae": float(np.mean(np.abs(actual - persistence))) if mask.any() else None,
        "skill_vs_persistence": _skill(actual, prediction, persistence) if mask.any() else None,
        "hospital_win_share": None,
    }
    if mask.any():
        winners = []
        hospital_ids = part.loc[mask, "hospital_pk"].astype(str).to_numpy()
        for hospital in np.unique(hospital_ids):
            rows = hospital_ids == hospital
            model_mae = np.mean(np.abs(actual[rows] - prediction[rows]))
            persistence_mae = np.mean(np.abs(actual[rows] - persistence[rows]))
            winners.append(model_mae < persistence_mae)
        result["hospital_win_share"] = float(np.mean(winners)) if winners else None
    if p10 is not None and mask.any():
        lo, med, hi = p10[mask], p50[mask], p90[mask]
        errors = actual[:, None] - np.column_stack((lo, med, hi))
        result["pinball_loss"] = {
            f"p{int(q * 100)}": float(np.mean(np.maximum(q * errors[:, i], (q - 1) * errors[:, i])))
            for i, q in enumerate(QUANTILES)
        }
        result["interval_80_coverage"] = float(np.mean((actual >= lo) & (actual <= hi)))
        result["interval_80_width"] = float(np.mean(hi - lo))
        shortfall = np.maximum(actual - hi, 0.0)
        result["p90_staffing_shortfall_rate"] = float(np.mean(shortfall > 0))
        result["mean_p90_staffing_shortfall_beds"] = float(np.mean(shortfall))
    return result


def _quantile_metrics(
    part,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    persistence_error_p90: float | None = None,
) -> dict:
    actual = part["y"].to_numpy(dtype=float)
    quantile_predictions = np.column_stack((p10, p50, p90))
    errors = actual[:, None] - quantile_predictions
    pinball = {
        f"p{int(q * 100)}": float(
            np.mean(np.maximum(q * errors[:, i], (q - 1.0) * errors[:, i]))
        )
        for i, q in enumerate(QUANTILES)
    }
    shortfall = np.maximum(actual - p90, 0.0)
    result = {
        "pinball_loss": pinball,
        "interval_80_coverage": float(np.mean((actual >= p10) & (actual <= p90))),
        "interval_80_width": float(np.mean(p90 - p10)),
        "p90_staffing_shortfall_rate": float(np.mean(shortfall > 0.0)),
        "mean_p90_staffing_shortfall_beds": float(np.mean(shortfall)),
        "mean_p90_idle_beds": float(np.mean(np.maximum(p90 - actual, 0.0))),
    }
    if persistence_error_p90 is not None:
        persistence_upper = np.maximum(
            0.0,
            part["beds_lag1"].to_numpy(dtype=float) + persistence_error_p90,
        )
        baseline_shortfall = np.maximum(actual - persistence_upper, 0.0)
        result.update(
            {
                "persistence_p90_staffing_shortfall_rate": float(
                    np.mean(baseline_shortfall > 0.0)
                ),
                "persistence_mean_p90_staffing_shortfall_beds": float(
                    np.mean(baseline_shortfall)
                ),
                "persistence_mean_p90_idle_beds": float(
                    np.mean(np.maximum(persistence_upper - actual, 0.0))
                ),
            }
        )
    return result


class QuantileMLP(nn.Module):
    def __init__(self, n_numeric: int, n_states: int, embedding_size: int = 8):
        super().__init__()
        self.state_embedding = nn.Embedding(n_states, embedding_size)
        self.network = nn.Sequential(
            nn.Linear(n_numeric + embedding_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, numeric, state):
        raw = self.network(torch.cat((numeric, self.state_embedding(state)), dim=1))
        median = raw[:, 1]
        lower = median - torch.nn.functional.softplus(raw[:, 0])
        upper = median + torch.nn.functional.softplus(raw[:, 2])
        return torch.stack((lower, median, upper), dim=1)


def _predict_mlp_quantiles(model, preprocessor, state_map, frame):
    numeric = list(STAGE_NUMERIC_FEATURES)
    matrix = preprocessor.transform(frame[numeric])
    states = (
        frame["state"].fillna("__UNKNOWN__").astype(str).map(state_map).fillna(0).to_numpy(
            dtype=np.int64
        )
    )
    model.eval()
    with torch.no_grad():
        return model(
            torch.as_tensor(np.asarray(matrix), dtype=torch.float32),
        torch.as_tensor(states.copy(), dtype=torch.long),
        ).numpy()


def _pinball_loss(prediction, target):
    quantiles = prediction.new_tensor(QUANTILES).view(1, -1)
    error = target.unsqueeze(1) - prediction
    return torch.maximum(quantiles * error, (quantiles - 1) * error).mean()


def _fit_mlp(train, val, epochs=60, batch_size=1024, learning_rate=1e-3):
    train = train.loc[train["change"].notna() & train["beds_lag1"].notna()].copy()
    val = val.loc[val["change"].notna() & val["beds_lag1"].notna()].copy()
    numeric = list(STAGE_NUMERIC_FEATURES)
    prep = ColumnTransformer(
        [("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)],
        remainder="drop",
    )
    train_x = prep.fit_transform(train)
    val_x = prep.transform(val)
    state_names = sorted(train["state"].fillna("__UNKNOWN__").astype(str).unique())
    state_map = {value: idx for idx, value in enumerate(state_names)}

    def state_ids(frame):
        return frame["state"].fillna("__UNKNOWN__").astype(str).map(state_map).fillna(0).to_numpy(
            dtype=np.int64
        )

    train_state = state_ids(train)
    val_state = state_ids(val)
    train_ds = TensorDataset(
        torch.as_tensor(np.asarray(train_x), dtype=torch.float32),
        torch.as_tensor(train_state.copy(), dtype=torch.long),
        torch.as_tensor(train["change"].to_numpy(dtype=np.float32)),
    )
    val_numeric = torch.as_tensor(np.asarray(val_x), dtype=torch.float32)
    val_states = torch.as_tensor(val_state.copy(), dtype=torch.long)
    val_target = torch.as_tensor(val["change"].to_numpy(dtype=np.float32))
    torch.manual_seed(RANDOM_SEED)
    model = QuantileMLP(train_x.shape[1], len(state_names))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    best_state, best_loss, stale = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        for x, state, y in loader:
            loss = _pinball_loss(model(x, state), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(_pinball_loss(model(val_numeric, val_states), val_target))
        if val_loss < best_loss:
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_loss, stale = val_loss, 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        quantiles = model(val_numeric, val_states).numpy()
    return model, prep, state_map, quantiles, best_loss


def _run_ladder_models(
    features_path: Path,
    predictions_path: Path,
    metrics_path: Path,
    mlflow_tracking_uri: str | None = None,
) -> dict:
    """Fit Stage 1 and Stage 2 on train, select on validation, and score val only."""
    _seed_everything()
    df = _load_rows(Path(features_path))
    train = df.loc[
        df["period"].eq("train") & df["hospital_split"].eq("train")
        & df["y"].notna() & df["beds_lag1"].notna()
    ].copy()
    val_train = df.loc[df["period"].eq("val") & df["hospital_split"].eq("train")].copy()
    val_holdout = df.loc[df["period"].eq("val") & df["hospital_split"].eq("holdout")].copy()
    val_train = val_train.loc[val_train["y"].notna() & val_train["beds_lag1"].notna()].copy()
    val_holdout = val_holdout.loc[
        val_holdout["y"].notna() & val_holdout["beds_lag1"].notna()
    ].copy()
    persistence_error_p90 = float(train["change"].quantile(0.90))

    # Stage 1: the one-parameter momentum rule and a regularized linear change model.
    usable = train[["change", "momentum"]].dropna()
    denominator = float(np.dot(usable["momentum"], usable["momentum"]))
    phi = float(np.dot(usable["momentum"], usable["change"]) / denominator) if denominator else 0.0
    linear_preprocessor = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             list(STAGE_NUMERIC_FEATURES)),
            ("state", OneHotEncoder(handle_unknown="ignore"), ["state"]),
        ]
    )
    linear = make_pipeline(linear_preprocessor, LinearRegression())
    linear.fit(_linear_features(train), train["change"])

    # Stage 2 comparison: same change target and train/validation split.
    lgbm = lgb.LGBMRegressor(
        objective="quantile", alpha=0.5, n_estimators=3000, learning_rate=0.03,
        num_leaves=31, min_child_samples=100, random_state=RANDOM_SEED, n_jobs=-1,
        verbosity=-1,
    )
    lgbm_preprocessor = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median")),
             list(STAGE_NUMERIC_FEATURES)),
            ("state", OneHotEncoder(handle_unknown="ignore"), ["state"]),
        ]
    )
    train_lgb = lgbm_preprocessor.fit_transform(_linear_features(train))
    val_lgb = lgbm_preprocessor.transform(_linear_features(val_train))
    lgbm.fit(
        train_lgb,
        train["change"],
        eval_X=val_lgb,
        eval_y=val_train["change"],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    mlp, mlp_preprocessor, state_map, mlp_change_q, best_val_pinball = _fit_mlp(train, val_train)
    val_linear_change = linear.predict(_linear_features(val_train))
    val_momentum_change = phi * val_train["momentum"].fillna(0.0).to_numpy(dtype=float)
    val_tree_change = lgbm.predict(val_lgb, num_iteration=lgbm.best_iteration_)
    val_base = val_train["beds_lag1"].to_numpy(dtype=float)
    val_predictions = {
        "momentum": np.maximum(0.0, val_base + val_momentum_change),
        "linear": np.maximum(0.0, val_base + val_linear_change),
        "lightgbm": np.maximum(0.0, val_base + val_tree_change),
        "quantile_mlp": np.maximum(0.0, val_base + mlp_change_q[:, 1]),
    }

    # A single common validation mask makes persistence comparisons fair.
    common = val_train["y"].notna() & val_train["beds_lag1"].notna()
    val_scored = val_train.loc[common].copy()
    val_scores = {
        name: _score_group(val_scored, values[common.to_numpy()])
        for name, values in val_predictions.items()
    }
    val_scores["quantile_mlp"].update(
        _quantile_metrics(
            val_scored,
            np.maximum(0.0, val_base[common.to_numpy()] + mlp_change_q[common.to_numpy(), 0]),
            val_predictions["quantile_mlp"][common.to_numpy()],
            np.maximum(0.0, val_base[common.to_numpy()] + mlp_change_q[common.to_numpy(), 2]),
            persistence_error_p90,
        )
    )

    # Evaluate the same fitted models on unseen hospitals in validation.
    holdout_linear = np.maximum(
        0.0, val_holdout["beds_lag1"].to_numpy(dtype=float)
        + linear.predict(_linear_features(val_holdout))
    )
    holdout_momentum = np.maximum(
        0.0, val_holdout["beds_lag1"].to_numpy(dtype=float)
        + phi * val_holdout["momentum"].fillna(0.0).to_numpy(dtype=float)
    )
    holdout_tree_x = lgbm_preprocessor.transform(_linear_features(val_holdout))
    holdout_tree = np.maximum(
        0.0, val_holdout["beds_lag1"].to_numpy(dtype=float)
        + lgbm.predict(holdout_tree_x, num_iteration=lgbm.best_iteration_)
    )
    holdout_mlp_q = _predict_mlp_quantiles(
        mlp, mlp_preprocessor, state_map, val_holdout
    )
    holdout_base = val_holdout["beds_lag1"].to_numpy(dtype=float)
    holdout_scores = {
        "momentum": _score_group(val_holdout, holdout_momentum),
        "linear": _score_group(val_holdout, holdout_linear),
        "lightgbm": _score_group(val_holdout, holdout_tree),
        "quantile_mlp": _score_group(val_holdout, np.maximum(0.0, holdout_base + holdout_mlp_q[:, 1])),
    }
    holdout_scores["quantile_mlp"].update(
        _quantile_metrics(
            val_holdout,
            np.maximum(0.0, holdout_base + holdout_mlp_q[:, 0]),
            np.maximum(0.0, holdout_base + holdout_mlp_q[:, 1]),
            np.maximum(0.0, holdout_base + holdout_mlp_q[:, 2]),
            persistence_error_p90,
        )
    )

    predictions = val_scored[
        ["hospital_pk", "target_week", "period", "hospital_split", "y", "beds_lag1"]
    ].copy()
    for name, values in val_predictions.items():
        predictions[name] = values[common.to_numpy()]
    predictions["quantile_mlp_p10"] = np.maximum(
        0.0, val_base[common.to_numpy()] + mlp_change_q[common.to_numpy(), 0]
    )
    predictions["quantile_mlp_p50"] = predictions["quantile_mlp"]
    predictions["quantile_mlp_p90"] = np.maximum(
        0.0, val_base[common.to_numpy()] + mlp_change_q[common.to_numpy(), 2]
    )

    if not val_holdout.empty:
        holdout_predictions = val_holdout[
            ["hospital_pk", "target_week", "period", "hospital_split", "y", "beds_lag1"]
        ].copy()
        holdout_predictions["momentum"] = holdout_momentum
        holdout_predictions["linear"] = holdout_linear
        holdout_predictions["lightgbm"] = holdout_tree
        holdout_predictions["quantile_mlp"] = np.maximum(0.0, holdout_base + holdout_mlp_q[:, 1])
        holdout_predictions["quantile_mlp_p10"] = np.maximum(0.0, holdout_base + holdout_mlp_q[:, 0])
        holdout_predictions["quantile_mlp_p50"] = holdout_predictions["quantile_mlp"]
        holdout_predictions["quantile_mlp_p90"] = np.maximum(0.0, holdout_base + holdout_mlp_q[:, 2])
        predictions = pd.concat([predictions, holdout_predictions], ignore_index=True)
    predictions_path = Path(predictions_path)
    metrics_path = Path(metrics_path)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(predictions_path, index=False)

    metrics = {
        "protocol": "train-only fit; validation-only selection and scoring; test not opened",
        "target": "change = y - beds_lag1",
        "momentum_phi": phi,
        "persistence_p90_change_error": persistence_error_p90,
        "quantile_mlp_best_validation_pinball": best_val_pinball,
        "groups": {"val/train_hospitals": val_scores, "val/holdout_hospitals": holdout_scores},
    }
    metrics["checks"] = {
        name: {
            "point_skill_at_least_3_percent": bool(
                val_scores[name]["skill_vs_persistence"] is not None
                and val_scores[name]["skill_vs_persistence"] >= 0.03
            ),
            "positive_skill_on_unseen_hospitals": bool(
                holdout_scores[name]["skill_vs_persistence"] is not None
                and holdout_scores[name]["skill_vs_persistence"] > 0.0
            ),
            "beats_persistence_for_over_half_train_hospitals": bool(
                val_scores[name]["hospital_win_share"] is not None
                and val_scores[name]["hospital_win_share"] > 0.50
            ),
        }
        for name in val_scores
    }
    metrics["checks"]["quantile_mlp"]["80_percent_interval_calibrated"] = bool(
        val_scores["quantile_mlp"].get("interval_80_coverage") is not None
        and 0.77 <= val_scores["quantile_mlp"]["interval_80_coverage"] <= 0.83
    )
    metrics["checks"]["quantile_mlp"]["useful_for_staffing"] = bool(
        val_scores["quantile_mlp"].get("p90_staffing_shortfall_rate") is not None
        and val_scores["quantile_mlp"].get("persistence_p90_staffing_shortfall_rate") is not None
        and val_scores["quantile_mlp"]["p90_staffing_shortfall_rate"]
        < val_scores["quantile_mlp"]["persistence_p90_staffing_shortfall_rate"]
        and val_scores["quantile_mlp"]["mean_p90_idle_beds"]
        <= val_scores["quantile_mlp"]["persistence_mean_p90_idle_beds"]
    )
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    _log_mlflow(metrics, predictions_path, metrics_path, mlflow_tracking_uri)
    return metrics


def _seed_everything() -> None:
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def _log_mlflow(metrics: dict, predictions_path: Path, metrics_path: Path, tracking_uri: str | None):
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow logging is required; install the project MLflow dependency.") from exc
    mlflow.set_tracking_uri(tracking_uri or _default_tracking_uri())
    mlflow.set_experiment("smartops-model-ladder")
    for name, score in metrics["groups"]["val/train_hospitals"].items():
        with mlflow.start_run(run_name=name):
            mlflow.log_param("stage", 1 if name in {"momentum", "linear"} else 2)
            mlflow.log_param("validation_rows", score["rows"])
            for key, value in score.items():
                if isinstance(value, (int, float)) and value is not None:
                    mlflow.log_metric(key, value)
            if name == "momentum":
                mlflow.log_param("phi", metrics["momentum_phi"])
            if name == "quantile_mlp":
                mlflow.log_metric(
                    "best_validation_pinball", metrics["quantile_mlp_best_validation_pinball"]
                )
            mlflow.log_artifact(str(predictions_path))
            mlflow.log_artifact(str(metrics_path))


def _log_failed_attempt(error: Exception, tracking_uri: str | None) -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri or _default_tracking_uri())
    mlflow.set_experiment("smartops-model-ladder")
    with mlflow.start_run(run_name="ladder-failed-attempt"):
        mlflow.set_tag("status", "FAILED")
        mlflow.set_tag("error_type", type(error).__name__)
        mlflow.log_param("error", str(error)[:500])


def _default_tracking_uri() -> str:
    database = (PATHS.processed / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{database}"


def run_ladder_models(
    features_path: Path,
    predictions_path: Path,
    metrics_path: Path,
    mlflow_tracking_uri: str | None = None,
) -> dict:
    """Run the ladder and record failed attempts in MLflow before re-raising."""
    try:
        return _run_ladder_models(
            features_path, predictions_path, metrics_path, mlflow_tracking_uri
        )
    except Exception as error:
        try:
            _log_failed_attempt(error, mlflow_tracking_uri)
        except Exception:
            pass
        raise
