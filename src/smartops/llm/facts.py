"""Step 1 of the LLM interface: build the verified "facts" for one hospital-week.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code). Original work for SmartOps-Health.

What this file does
-------------------
A coordinator sees "staff for 212 beds next week" and asks why. Before any LLM is involved,
this module computes every number an explanation may use and rounds it ONCE, here. The LLM
later receives only this dict, and a number check (Step 3) rejects any sentence containing a
number that is not in it. So this file is where the explanation's numbers come from.

Where each number comes from (nothing is re-implemented, every function is the team's own)
-----------------------------------------------------------------------------------------
- Forecast quantiles: the frozen, evaluated model bundle `models/658490bf.../`, loaded with
  `load_ladder_models()` and asked to `predict()` the VALIDATION rows. predict() never fits
  and never reads labels, so this is the same forecast the ladder saved, with no retraining.
  (If `data/processed/ladder_predictions.parquet` exists, it can be used instead.)
- Calibration/evaluation split: `validation_groups()` from staffing.py, exactly as
  `run_staffing()` does. Margins are learned on the calibration half only, and only rows in
  the evaluation groups may be explained, so no explained row was used to learn its own margin.
- Recommended plan: `calibrate_mlp_level()` + `margin_plan()` on the MLP quantile at the
  staffing level that the cost ratio implies (`critical_ratio()`).
- Simple-rule plan (for comparison): last week's beds + a square-root margin,
  `learn_margin(..., shape="sqrt")` + `margin_plan()`, the project's baseline.
- Dollars and nurses: `bed_week_cost_usd()` and `PATIENTS_PER_NURSE`.

Deviations from docs/llm-interface-spec.md (Vidhi's spec)
-------------------------------------------------------
1. `trend` can also be "unknown" (missing 4-week history; see trend_label()).
2. A fact whose input is missing (e.g. capacity, beds two or four weeks ago) is None (JSON
   null) instead of NaN. The spec does not say what to do with missing inputs.
3. Predictions come from the frozen bundle's predict() when ladder_predictions.parquet is
   absent, because `smartops ladder` would refit the models (Suhani's decision, 2026-11-16).
4. One extra key, `forecast_range_pct` = 80. The spec's own template says "80% range", and the
   number check only accepts numbers that are facts, so the 80 has to be a fact.

The one thing the LLM must never see
------------------------------------
`y`, the actual census next week. At decision time the coordinator cannot know it. It is
returned in a SEPARATE dict (`FactsResult.outcome`) that only the evaluation step reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Import the module (not the functions) so every call reads `staffing.<name>`. This keeps the
# link to Vidhi's code obvious in the source, and lets tests count calls to check the caching.
from smartops import staffing
from smartops.config import PATHS, PROJECT_ROOT
from smartops.llm.schema import FACT_KEYS  # noqa: F401  (re-exported)

# The one bundle the team evaluated and versioned in Git (team decision 2026-11-15).
EVALUATED_BUNDLE_ID = "658490bf033d4f8ba606a115240e5231"
DEFAULT_MODELS_PATH = PROJECT_ROOT / "models" / EVALUATED_BUNDLE_ID
DEFAULT_FEATURES_PATH = PATHS.processed / "features.parquet"

# `trend` is decided by code, not by the LLM. slope_4w is the least-squares slope of the last
# four weekly censuses, in beds per week (features.load_model_rows). Half a bed per week is the
# cut-off between a real trend and noise (the threshold the spec fixes).
TREND_THRESHOLD_BEDS_PER_WEEK = 0.5

# The forecast range shown to coordinators is the MLP's 10th to 90th percentile: an 80% range.
FORECAST_RANGE_PCT = 80

# Engineered inputs kept from the features table. `momentum` there is the FEATURE
# (beds_lag1 - beds_lag2). The predictions table has a column with the same name that is the
# momentum MODEL's forecast, so the feature is renamed to avoid mixing them up (spec pitfall).
FEATURE_COLUMNS = (
    "beds_lag2",
    "beds_lag3",
    "beds_lag4",
    "capacity_lag1",
    "occupancy_rate_lag1",
    "momentum",
    "slope_4w",
    "holiday_week",
    "state",
    "origin_week",
)
KEYS = ["hospital_pk", "target_week"]

# FACT_KEYS (the exact keys the LLM receives) lives in schema.py; imported above.


# ---------------------------------------------------------------------------------------
# Small helpers: rounding and labels. Missing inputs become None (JSON null), never NaN, so
# the facts are always valid JSON and the LLM is never shown "nan".
# ---------------------------------------------------------------------------------------


def _is_missing(value) -> bool:
    """True for None, NaN and pandas NA (all mean "not observed")."""
    return value is None or bool(pd.isna(value))


def _one_decimal(value) -> float | None:
    return None if _is_missing(value) else round(float(value), 1)


def _whole(value) -> int | None:
    return None if _is_missing(value) else int(round(float(value)))


def _nearest_ten(value) -> int | None:
    return None if _is_missing(value) else int(round(float(value) / 10.0) * 10)


def _iso_date(value) -> str:
    return pd.Timestamp(value).date().isoformat()


def trend_label(slope_4w) -> str:
    """'rising' / 'falling' / 'stable' from the 4-week slope (beds per week).

    DEVIATION FROM THE SPEC (documented, reviewed by Suhani): the spec lists only the three
    labels above. We add 'unknown' for rows whose slope cannot be computed because beds_lag3 or
    beds_lag4 is missing. Measured on the real data (2026-11-16): 946 of the 125,429 explainable
    validation rows (0.75%). Labelling them 'stable' would be a claim the data does not
    support, and the spec's thresholds cannot be applied to a missing slope.
    """
    if _is_missing(slope_4w):
        return "unknown"
    if slope_4w > TREND_THRESHOLD_BEDS_PER_WEEK:
        return "rising"
    if slope_4w < -TREND_THRESHOLD_BEDS_PER_WEEK:
        return "falling"
    return "stable"


def resolve_level(cost_ratio: float) -> float:
    """Turn a short:idle cost ratio into one of the model's own staffing levels.

    The newsvendor rule (critical_ratio) says: staff to the r = ratio / (ratio + 1) quantile.
    The MLP only predicts the levels in STAFFING_LEVELS (5%, 10%, ..., 95% plus 71.4% for the
    2.5x agency case). We accept a ratio only if its level matches one of them within 1e-9 and
    then return THAT entry exactly, so level_column() names a column that really exists.
    Examples: 1.0 -> 0.50, 1.5 -> 0.60, 2.5 -> 0.714..., 3.0 -> 0.75, 9.0 -> 0.90.
    A ratio like 2.0 (level 0.667) is refused instead of silently rounded to 65% or 70%.
    """
    raw = staffing.critical_ratio(cost_ratio)  # raises ValueError for ratio <= 0
    for level in staffing.STAFFING_LEVELS:
        if abs(level - raw) < 1e-9:
            return level
    supported = ", ".join(
        f"{staffing.cost_ratio_for_level(level):g}" for level in staffing.STAFFING_LEVELS
    )
    raise ValueError(
        f"cost ratio {cost_ratio:g} implies staffing level {raw:.4f}, which the model does not "
        f"predict. Supported ratios: {supported}"
    )


@dataclass(frozen=True)
class FactsResult:
    """What build() returns.

    facts:   the ONLY thing that may be shown to the LLM (keys = FACT_KEYS).
    outcome: evaluation-only data (the actual census `y`). Kept in a separate object so it
             cannot end up in a prompt by accident.
    """

    facts: dict
    outcome: dict = field(repr=False)


class FactsBuilder:
    """Loads predictions and features once, then builds facts for any explainable row.

    Construct it from data frames (what the tests do) or with `FactsBuilder.load()`, which reads
    the real validation data and the frozen model bundle.
    """

    def __init__(self, predictions: pd.DataFrame, features: pd.DataFrame) -> None:
        """
        Args:
            predictions: validation predictions, one row per (hospital_pk, target_week), with
                `period`, `hospital_split`, `y`, `beds_lag1` and the quantile_mlp_p* columns
                (the format of ladder_predictions.parquet / FittedLadderModels.predict()).
            features: engineered rows from features.load_model_rows(), holding FEATURE_COLUMNS.
        """
        # Guard: this layer works on validation only. Test was scored once and is frozen.
        if "period" in predictions and predictions["period"].eq("test").any():
            raise ValueError("Test-period rows passed to FactsBuilder; use validation only")

        # 1. Split the predictions exactly like run_staffing(): margins are learned on the
        #    calibration half of the training hospitals; the other half and the unseen
        #    hospitals are the rows we are allowed to explain.
        calibration, evaluation = staffing.validation_groups(predictions)
        self._calibration = calibration

        # 2. Join the engineered inputs (trend, history, capacity) onto the explainable rows.
        #    `momentum` in `features` is the feature; drop any `momentum` prediction column first
        #    so the two can never be confused.
        explainable = pd.concat(
            [group.assign(evaluation_group=name) for name, group in evaluation.items()],
            ignore_index=True,
        ).drop(columns=["momentum"], errors="ignore")
        inputs = features[[*KEYS, *FEATURE_COLUMNS]].rename(
            columns={"momentum": "momentum_feature"}
        )
        explainable = explainable.drop(
            columns=[c for c in inputs.columns if c in explainable and c not in KEYS]
        )
        merged = explainable.merge(inputs, on=KEYS, how="left", validate="one_to_one")
        # Normalise key types so build("010001", "2023-03-05") finds the row.
        merged["hospital_pk"] = merged["hospital_pk"].astype(str)
        merged["target_week"] = pd.to_datetime(merged["target_week"])
        # Index by (hospital, week) once, so each build() is a fast lookup.
        self._rows = merged.set_index(KEYS).sort_index()

        # 3. Margin cache: {level: (mlp_margin, simple_rule_margin)}. Learning a margin scans
        #    all calibration rows, so we do it once per level, not once per explanation.
        self._margins: dict[float, tuple[dict, dict]] = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def load(
        cls,
        features_path: Path = DEFAULT_FEATURES_PATH,
        models_path: Path = DEFAULT_MODELS_PATH,
        predictions_path: Path | None = None,
    ) -> FactsBuilder:
        """Build from the real data: validation rows only, frozen model, no fitting.

        If `predictions_path` points to an existing ladder_predictions.parquet it is used as-is;
        otherwise the frozen bundle predicts the validation rows. Either way, test rows are
        never read: load_model_rows() excludes them unless include_test=True, and we never
        pass that.
        """
        from smartops.features import load_model_rows

        rows = load_model_rows(Path(features_path))  # train + val periods only
        # Same eligibility as the ladder's validation scoring: validation period, with an
        # observed target and last week's census (ladder_models._run_ladder_models).
        val = rows.loc[rows["period"].eq("val") & rows["y"].notna() & rows["beds_lag1"].notna()]
        if predictions_path is not None and Path(predictions_path).exists():
            predictions = pd.read_parquet(predictions_path)
        else:
            # Imported here so the tests (toy data) do not need torch/LightGBM loaded.
            from smartops.ladder_models import load_ladder_models

            # load_ladder_models() verifies the bundle's checksums and feature schema.
            predictions = load_ladder_models(Path(models_path)).predict(val)
        return cls(predictions, val)

    # ------------------------------------------------------------------ queries
    def explainable_rows(self) -> pd.DataFrame:
        """The rows build() accepts, with their evaluation group (for case selection, Step 7)."""
        return self._rows.reset_index()

    def margins_for(self, level: float) -> tuple[dict, dict]:
        """(MLP calibration margin, simple-rule margin) at `level`, learned once and cached."""
        if level not in self._margins:
            cal = self._calibration
            # Recommended plan's correction: conformal, one correction per hospital-size band.
            mlp_margin = staffing.calibrate_mlp_level(cal, level)
            if mlp_margin is None:
                raise ValueError(f"predictions have no {staffing.level_column(level)} column")
            # Baseline: persistence (last week's beds) + k * sqrt(size), learned on the same
            # calibration rows: learn_margin(actual, point=beds_lag1, beds_lag1, level, "sqrt").
            simple_margin = staffing.learn_margin(
                cal["y"], cal["beds_lag1"], cal["beds_lag1"], level, "sqrt"
            )
            self._margins[level] = (mlp_margin, simple_margin)
        return self._margins[level]

    def build(
        self, hospital_pk: str, target_week, cost_ratio: float = staffing.AGENCY_MULTIPLE
    ) -> FactsResult:
        """Facts for one hospital-week at one cost ratio (default 2.5x, the agency case)."""
        level = resolve_level(cost_ratio)
        key = (str(hospital_pk), pd.Timestamp(target_week))
        if key not in self._rows.index:
            raise KeyError(
                f"No explainable validation row for hospital {hospital_pk} in week "
                f"{_iso_date(target_week)}. Only the evaluation hospitals can be explained; the "
                "calibration half is used to learn the margins."
            )
        row = self._rows.loc[key]
        mlp_margin, simple_margin = self.margins_for(level)

        # The two plans, using the team's functions on this single row. margin_plan() works
        # on arrays, so wrap the scalars and take element 0.
        beds_lag1 = float(row["beds_lag1"])
        recommended = staffing.margin_plan(
            [row[staffing.level_column(level)]], [beds_lag1], mlp_margin
        )[0]
        simple_rule = staffing.margin_plan([beds_lag1], [beds_lag1], simple_margin)[0]

        # Derived numbers (difference, nurses, dollars) are computed from the UNROUNDED plans
        # and each is rounded once, at the end, as the spec requires. Consequence: a displayed
        # difference can be 0.1 away from (displayed recommended - displayed simple rule).
        # That is why the LLM is told never to do arithmetic: it quotes the facts as given.
        difference = recommended - simple_rule

        occupancy = row["occupancy_rate_lag1"]
        facts = {
            "hospital_pk": key[0],
            "state": None if _is_missing(row["state"]) else str(row["state"]),
            "target_week": _iso_date(key[1]),
            "origin_week": _iso_date(row["origin_week"]),
            "last_week_beds": _one_decimal(beds_lag1),
            "beds_two_weeks_ago": _one_decimal(row["beds_lag2"]),
            "beds_four_weeks_ago": _one_decimal(row["beds_lag4"]),
            "change_last_week": _one_decimal(row["momentum_feature"]),  # lag1 - lag2
            "trend": trend_label(row["slope_4w"]),
            "capacity_beds": _whole(row["capacity_lag1"]),
            "occupancy_pct": None if _is_missing(occupancy) else _whole(100 * occupancy),
            "holiday_week": (
                None if _is_missing(row["holiday_week"]) else bool(row["holiday_week"])
            ),
            # The 80% range is the MLP's 10th to 90th percentile.
            "forecast_median_beds": _one_decimal(row["quantile_mlp_p50"]),
            "forecast_low_beds": _one_decimal(row["quantile_mlp_p10"]),
            "forecast_high_beds": _one_decimal(row["quantile_mlp_p90"]),
            # Width of that range (90 - 10). A fact so "80% range" passes the number check.
            "forecast_range_pct": FORECAST_RANGE_PCT,
            "cost_ratio": cost_ratio,
            "staffing_level_pct": _one_decimal(100 * level),  # 2.5x -> 71.4
            "recommended_beds": _one_decimal(recommended),
            "simple_rule_beds": _one_decimal(simple_rule),
            "difference_vs_simple_rule_beds": _one_decimal(difference),
            # 1 nurse per 5 patients (Ban & Rudin 2019), so beds / 5 = nurses on duty.
            "recommended_nurses_on_duty": _one_decimal(recommended / staffing.PATIENTS_PER_NURSE),
            # Regular-staff cost of |difference| beds for one week (bed_week_cost_usd(), about
            # $1,590 per bed-week), rounded to the nearest $10. A proxy for SCALE only: it is
            # not a saving, since a plan's real cost depends on the unknown actual demand.
            "weekly_cost_of_difference_usd": _nearest_ten(
                abs(difference) * staffing.bed_week_cost_usd()
            ),
        }
        # Evaluation-only. NEVER merged into `facts`.
        outcome = {"actual_beds": _one_decimal(row["y"])}
        return FactsResult(facts=facts, outcome=outcome)
