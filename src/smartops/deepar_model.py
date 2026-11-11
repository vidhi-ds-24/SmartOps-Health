"""Global autoregressive DeepAR-style continuous forecaster with a Gaussian head.

The model is trained across hospitals and predicts one week ahead. It uses
teacher-forced autoregressive inputs during training and rolling observed
history during evaluation. GluonTS is deliberately not required.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


FEATURES = (
    "beds_lag1",
    "beds_lag2",
    "beds_lag3",
    "beds_lag4",
    "beds_lag52",
    "capacity_lag1",
    "week_of_year",
    "state",
    "covid_lag1",
    "flu_lag1",
)
CONTEXT_LENGTH = 52
SEED = 42


def _seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _week_features(week: pd.Timestamp) -> tuple[float, float]:
    week_number = int(week.isocalendar().week)
    angle = 2.0 * math.pi * (week_number - 1) / 52.0
    return math.sin(angle), math.cos(angle)


def _as_continuous(values: pd.Series, label: str) -> np.ndarray:
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(x)
    if np.any(x[finite] < 0):
        raise ValueError(f"{label} contains negative occupancy values.")
    return x


def _prepare_frame(features_path: Path) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    df = pd.read_parquet(features_path)
    required = {
        "hospital_pk", "target_week", "origin_week", "period", "hospital_split",
        "y", "state", "hospital_subtype", "capacity_lag1", "covid_lag1", "flu_lag1",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"features.parquet is missing required columns: {missing}")

    # Only the designated hospital training split is used, matching the existing
    # SmartOps experiment protocol.
    df = df.loc[df["hospital_split"].eq("train")].copy()
    df["target_week"] = pd.to_datetime(df["target_week"], errors="coerce")
    df["origin_week"] = pd.to_datetime(df["origin_week"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["hospital_pk", "target_week", "origin_week", "period"])
    df = df.sort_values(["hospital_pk", "target_week"]).reset_index(drop=True)

    # Occupancy is continuous (fractional weekly averages are valid), so use
    # a Gaussian likelihood rather than rounding values into artificial counts.
    df["y"] = _as_continuous(df["y"], "y")

    maps: dict[str, dict[str, int]] = {}
    for col in ("hospital_pk", "state", "hospital_subtype"):
        values = df[col].fillna("__UNKNOWN__").astype(str)
        categories = sorted(values.unique().tolist())
        maps[col] = {value: i + 1 for i, value in enumerate(categories)}
        df[f"_{col}_id"] = values.map(maps[col]).astype(np.int64)

    # Covariates are taken from the feature row for the week being predicted.
    # They are origin-time values, not target-derived metadata.
    for col in ("capacity_lag1", "covid_lag1", "flu_lag1"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["week_of_year"] = pd.to_numeric(
        df.get("week_of_year", df["target_week"].dt.isocalendar().week),
        errors="coerce",
    ).fillna(1).clip(1, 53)
    return df, maps


def _row_inputs(group: pd.DataFrame) -> np.ndarray:
    """Input at week t contains y(t-1) and covariates known at origin(t)."""
    y = group["y"].to_numpy(dtype=np.float32)
    prev_y = np.concatenate(([np.nan], y[:-1]))
    weeks = group["target_week"].tolist()
    sin_cos = np.asarray([_week_features(pd.Timestamp(w)) for w in weeks], dtype=np.float32)
    capacity = np.log1p(group["capacity_lag1"].to_numpy(dtype=np.float32))
    covid = np.log1p(group["covid_lag1"].to_numpy(dtype=np.float32))
    flu = np.log1p(group["flu_lag1"].to_numpy(dtype=np.float32))
    return np.column_stack(
        [np.log1p(np.maximum(prev_y, 0.0)), sin_cos[:, 0], sin_cos[:, 1], capacity, covid, flu]
    ).astype(np.float32)


@dataclass
class HospitalSeries:
    x: np.ndarray
    y: np.ndarray
    hospital_id: int
    state_id: int
    subtype_id: int
    periods: np.ndarray
    weeks: np.ndarray


class WindowDataset(Dataset):
    def __init__(self, series: list[HospitalSeries], allowed_periods: set[str], context: int):
        self.series = series
        self.context = context
        self.indices: list[tuple[int, int]] = []
        for s_idx, s in enumerate(series):
            for target_idx in range(context + 1, len(s.y)):
                if s.periods[target_idx] not in allowed_periods:
                    continue
                # Every input in the window and the target must be observed.
                start = target_idx - context
                if not np.isfinite(s.y[start - 1:target_idx]).all():
                    continue
                if not np.isfinite(s.x[start:target_idx + 1]).all():
                    continue
                if not np.isfinite(s.y[target_idx]):
                    continue
                # Require consecutive weekly observations.
                delta = np.diff(s.weeks[start - 1:target_idx + 1]).astype("timedelta64[D]").astype(int)
                if len(delta) and np.any(delta != 7):
                    continue
                self.indices.append((s_idx, target_idx))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        s_idx, t = self.indices[index]
        s = self.series[s_idx]
        start = t - self.context
        return (
            torch.from_numpy(s.x[start:t]),
            torch.from_numpy(s.x[t]),
            torch.tensor(s.hospital_id, dtype=torch.long),
            torch.tensor(s.state_id, dtype=torch.long),
            torch.tensor(s.subtype_id, dtype=torch.long),
            torch.tensor(float(s.y[t]), dtype=torch.float32),
        )


class DeepARGaussian(nn.Module):
    def __init__(
        self,
        n_hospitals: int,
        n_states: int,
        n_subtypes: int,
        input_size: int = 6,
        embedding_size: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hospital_embedding = nn.Embedding(n_hospitals + 1, embedding_size)
        self.state_embedding = nn.Embedding(n_states + 1, 4)
        self.subtype_embedding = nn.Embedding(n_subtypes + 1, 4)
        static_size = embedding_size + 8
        self.lstm = nn.LSTM(
            input_size=input_size + static_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size + input_size + static_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden_size, 1)
        self.scale_head = nn.Linear(hidden_size, 1)

    def _static(self, hospital, state, subtype):
        return torch.cat(
            [
                self.hospital_embedding(hospital),
                self.state_embedding(state),
                self.subtype_embedding(subtype),
            ],
            dim=-1,
        )

    def forward(self, context, decoder_input, hospital, state, subtype):
        static = self._static(hospital, state, subtype)
        repeated = static.unsqueeze(1).expand(-1, context.size(1), -1)
        recurrent_input = torch.cat([context, repeated], dim=-1)
        _, (hidden, _) = self.lstm(recurrent_input)
        decoded = self.decoder(
            torch.cat([hidden[-1], decoder_input, static], dim=-1)
        )
        mean = self.mean_head(decoded).squeeze(-1)
        scale = torch.nn.functional.softplus(self.scale_head(decoded).squeeze(-1)) + 1e-3
        return mean, scale


def _make_series(df: pd.DataFrame) -> list[HospitalSeries]:
    result = []
    for _, group in df.groupby("hospital_pk", sort=False):
        group = group.sort_values("target_week").reset_index(drop=True)
        if len(group) <= CONTEXT_LENGTH:
            continue
        first = group.iloc[0]
        result.append(
            HospitalSeries(
                x=_row_inputs(group),
                y=group["y"].to_numpy(dtype=np.float32),
                hospital_id=int(first["_hospital_pk_id"]),
                state_id=int(first["_state_id"]),
                subtype_id=int(first["_hospital_subtype_id"]),
                periods=group["period"].astype(str).to_numpy(),
                weeks=group["target_week"].to_numpy(dtype="datetime64[ns]"),
            )
        )
    return result


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _run_epoch(model, loader, optimizer, device, training: bool) -> float:
    model.train(training)
    losses = []
    for context, decoder_x, hospital, state, subtype, target in loader:
        context = context.to(device)
        decoder_x = decoder_x.to(device)
        hospital, state, subtype = hospital.to(device), state.to(device), subtype.to(device)
        target = target.to(device)
        with torch.set_grad_enabled(training):
            mean, scale = model(context, decoder_x, hospital, state, subtype)
            distribution = torch.distributions.Normal(mean, scale)
            loss = -distribution.log_prob(target).mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("inf")


def _fit(
    series: list[HospitalSeries],
    train_periods: set[str],
    val_periods: set[str],
    n_hospitals: int,
    n_states: int,
    n_subtypes: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
):
    train_ds = WindowDataset(series, train_periods, CONTEXT_LENGTH)
    val_ds = WindowDataset(series, val_periods, CONTEXT_LENGTH)
    if not len(train_ds):
        raise ValueError("No valid DeepAR training windows. Check missing targets and history length.")
    if not len(val_ds):
        raise ValueError("No valid DeepAR validation windows. Check period labels and history length.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = DeepARGaussian(n_hospitals, n_states, n_subtypes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    best_loss = float("inf")
    best_state = None
    best_epoch = 1
    patience, stale = 4, 0
    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, train_loader, optimizer, device, True)
        val_loss = _run_epoch(model, val_loader, optimizer, device, False)
        print(f"Epoch {epoch:02d}/{epochs} | train NLL={train_loss:.4f} | val NLL={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, best_loss


def _predict_rolling(
    model: DeepARGaussian,
    df: pd.DataFrame,
    series: list[HospitalSeries],
    periods: set[str],
    device: torch.device,
    samples: int = 500,
) -> pd.DataFrame:
    """One-step forecasts; each origin uses only observations before target_week."""
    model.eval()
    series_by_id = {}
    for s in series:
        # hospital IDs are encoded, but the source frame retains the original ID.
        series_by_id[s.hospital_id] = s

    # Build each hospital's ordered history and evaluate only requested target rows.
    output = []
    with torch.no_grad():
        for hospital_pk, group in df.groupby("hospital_pk", sort=False):
            group = group.sort_values("target_week").reset_index(drop=True)
            if len(group) <= CONTEXT_LENGTH:
                continue
            for t in range(CONTEXT_LENGTH + 1, len(group)):
                row = group.iloc[t]
                if str(row["period"]) not in periods or not np.isfinite(row["y"]):
                    continue
                hist_y = group.loc[t - CONTEXT_LENGTH:t - 1, "y"].to_numpy(dtype=np.float32)
                if not np.isfinite(hist_y).all():
                    continue
                weeks = group.loc[t - CONTEXT_LENGTH:t, "target_week"].to_numpy(dtype="datetime64[ns]")
                if np.any(np.diff(weeks).astype("timedelta64[D]").astype(int) != 7):
                    continue
                # Reconstruct the autoregressive input for each historical week.
                hist_group = group.iloc[t - CONTEXT_LENGTH:t + 1].copy().reset_index(drop=True)
                x_all = _row_inputs(hist_group)
                # The first context row needs its own preceding observation.
                previous = group.iloc[t - CONTEXT_LENGTH - 1]["y"]
                if not np.isfinite(previous):
                    continue
                x_all[0, 0] = np.log1p(max(float(previous), 0.0))
                context = torch.from_numpy(x_all[1:-0] if False else x_all[:CONTEXT_LENGTH])
                decoder_x = torch.from_numpy(x_all[CONTEXT_LENGTH])
                h_id = int(row["_hospital_pk_id"])
                s_id = int(row["_state_id"])
                st_id = int(row["_hospital_subtype_id"])
                args = [
                    context.unsqueeze(0).to(device),
                    decoder_x.unsqueeze(0).to(device),
                    torch.tensor([h_id], device=device),
                    torch.tensor([s_id], device=device),
                    torch.tensor([st_id], device=device),
                ]
                mean, scale = model(*args)
                dist = torch.distributions.Normal(mean, scale)
                draws = dist.sample((samples,)).squeeze(-1).cpu().numpy()
                draws = np.maximum(draws, 0.0)
                output.append(
                    {
                        "hospital_pk": hospital_pk,
                        "origin_week": row["origin_week"],
                        "target_week": row["target_week"],
                        "period": row["period"],
                        "y": float(row["y"]),
                        "prediction": float(max(0.0, mean.item())),
                        "p10": float(np.quantile(draws, 0.10)),
                        "p50": float(np.quantile(draws, 0.50)),
                        "p90": float(np.quantile(draws, 0.90)),
                        "persistence": float(hist_y[-1]),
                    }
                )
    return pd.DataFrame(output)


def _metrics(predictions: pd.DataFrame) -> dict:
    result = {}
    for period in ("val", "test"):
        part = predictions.loc[predictions["period"].astype(str).eq(period)]
        if part.empty:
            result[period] = {"rows": 0, "mae": None, "persistence_mae": None}
            continue
        result[period] = {
            "rows": int(len(part)),
            "mae": float(np.mean(np.abs(part["y"] - part["prediction"]))),
            "persistence_mae": float(np.mean(np.abs(part["y"] - part["persistence"]))),
            "mae_improvement_vs_persistence": float(
                np.mean(np.abs(part["y"] - part["persistence"]))
                - np.mean(np.abs(part["y"] - part["prediction"]))
            ),
            "mean_nll_not_reported": None,
        }
    return result


def score_deepar(
    features_path: Path,
    predictions_path: Path,
    metrics_path: Path,
    model_path: Path,
    epochs: int = 20,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
) -> None:
    _seed_everything()
    features_path = Path(features_path)
    predictions_path = Path(predictions_path)
    metrics_path = Path(metrics_path)
    model_path = Path(model_path)
    df, category_maps = _prepare_frame(features_path)
    series = _make_series(df)
    if not series:
        raise ValueError("No hospital series with sufficient history were found.")

    n_hospitals = len(category_maps["hospital_pk"])
    n_states = len(category_maps["state"])
    n_subtypes = len(category_maps["hospital_subtype"])
    device = _device()
    print(f"Device: {device}")
    print(f"Hospitals: {len(series):,} | context: {CONTEXT_LENGTH} weeks | horizon: 1 week")
    print("Likelihood: Gaussian")

    model, best_epoch, best_val_nll = _fit(
        series=series,
        train_periods={"train"},
        val_periods={"val"},
        n_hospitals=n_hospitals,
        n_states=n_states,
        n_subtypes=n_subtypes,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
    )

    # Validation predictions must come from the model fitted on train only.
    val_predictions = _predict_rolling(
        model, df, series, {"val"}, device=device
    )

    # Refit from scratch on train + validation for the selected epoch count.
    combined = WindowDataset(series, {"train", "val"}, CONTEXT_LENGTH)
    loader = DataLoader(combined, batch_size=batch_size, shuffle=True, num_workers=0)
    model = DeepARGaussian(n_hospitals, n_states, n_subtypes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    for epoch in range(1, best_epoch + 1):
        loss = _run_epoch(model, loader, optimizer, device, True)
        print(f"Refit epoch {epoch:02d}/{best_epoch} | train+val NLL={loss:.4f}")

    # Test predictions use the refitted model; actual prior test weeks are
    # allowed as rolling history, but never as fitting targets.
    test_predictions = _predict_rolling(
        model, df, series, {"test"}, device=device
    )
    predictions = pd.concat([val_predictions, test_predictions], ignore_index=True)
    metrics = _metrics(predictions)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(predictions_path, index=False)
    metrics_payload = {
        "model": "global_autoregressive_deepar_gaussian",
        "prediction_horizon_weeks": 1,
        "context_length_weeks": CONTEXT_LENGTH,
        "best_epoch": best_epoch,
        "best_validation_nll": best_val_nll,
        "device": str(device),
        "metrics": metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "category_maps": category_maps,
            "n_hospitals": n_hospitals,
            "n_states": n_states,
            "n_subtypes": n_subtypes,
            "context_length": CONTEXT_LENGTH,
            "best_epoch": best_epoch,
            "model_config": {"hidden_size": 64, "num_layers": 2, "embedding_size": 16},
        },
        model_path,
    )
    print("\nGaussian DeepAR results")
    print(json.dumps(metrics, indent=2))
    print(f"\nPredictions: {predictions_path}")
    print(f"Metrics:     {metrics_path}")
    print(f"Model:       {model_path}")
