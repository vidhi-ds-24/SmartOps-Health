"""Staffing cost under uncertainty: the newsvendor view of a bed-occupancy forecast.

AI-assisted: drafted with Claude, reviewed by Vidhi Kothari.

Where this sits in the pipeline:
    ladder predictions (validation, later test)  ->  staffing plans  ->  cost per hospital-week

The question it answers: "if a hospital staffs next week to a forecast, what does each
kind of mistake cost, and which forecast makes the cheapest plan?"

Two mistakes are possible every hospital-week:
    short  - more patients arrive than were planned for (actual > plan); the gap is covered
             by calling in expensive agency nurses.
    idle   - fewer patients arrive than were planned for (actual < plan); regular nurses
             were paid for beds that stayed empty.

[domain: the newsvendor problem] When one unit short costs `b` and one unit idle costs `h`,
the cheapest plan is the b/(b+h) quantile of the demand forecast, the "critical ratio".
A more expensive shortage pushes the plan up toward a higher quantile.

Decisions implemented here (team decisions, 2026-11-14):
    - Staffing usefulness is judged by total cost, not by how often a plan falls short.
    - Cost formula: the published one from Ban & Rudin (2019). A short bed costs the full
      agency rate, an idle bed costs the regular rate, so b = AGENCY_MULTIPLE and h = 1.
    - Results are reported both in "bed-weeks" (unit-free) and in US dollars.
    - Comparators: "persistence + safety margin" and "LightGBM + safety margin".
    - The safety margin grows with the square root of hospital size (main comparator), with
      a separate margin per hospital-size band as a robustness check. A plain percentage of
      last week's beds was tried first and rejected: it badly over-staffs large hospitals.
    - Margins are learned on one half of the training hospitals' validation weeks and every
      model is scored on the other half (same weeks, different hospitals), plus on the
      unseen holdout hospitals. For the final test run, margins are learned on all of
      validation and every model is scored on test once.
    - The MLP is scored only at levels it actually predicts (no interpolation between its
      quantiles); other levels wait for the retrained full-ladder MLP.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from smartops.config import RANDOM_SEED

# ---------------------------------------------------------------------------------------
# Cost assumptions. Every number is a citable default, not a fitted value. Change them here
# and every result downstream follows.
# ---------------------------------------------------------------------------------------

# Ban & Rudin (2019), "The Big Data Newsvendor", Operations Research 67(1), Section 5:
# "we also assumed that the hourly wage of an agency nurse is 2.5 times that of a regular
# nurse ... our assumption is a modest estimate". This is the cost ratio short : idle.
AGENCY_MULTIPLE = 2.5

# Patients per nurse: Ban & Rudin (2019) assume 1 nurse to 5 patients. It turns beds into
# nurses.
PATIENTS_PER_NURSE = 5

# US registered nurse mean hourly wage, BLS Occupational Employment and Wage Statistics,
# May 2024, SOC 29-1141: about $47.32/hour (= $98,430/year / 2,080 hours), via secondary sites.
# Checked 2026-11-15: the BLS API's current release (May 2025) gives $48.76/hour. Kept at 47.32
# because results were frozen before the check; using 48.76 would raise dollar figures ~3%
# and change no percentage or ranking.
RN_HOURLY_WAGE_USD = 47.32

# An occupied bed needs nursing around the clock: 24 hours x 7 days.
HOURS_PER_WEEK = 168


def critical_ratio(short_to_idle: float) -> float:
    """Turn a cost ratio into the forecast quantile a cost-minimising planner should staff to.

    [domain: newsvendor critical ratio] r = b / (b + h). With h fixed at 1 (one idle bed-week
    is the unit of cost), r = short_to_idle / (short_to_idle + 1).

    Args:
        short_to_idle: how many times more one short bed costs than one idle bed (b / h).
            Must be positive. 1 means both mistakes cost the same; 2.5 is the agency case.
    Returns:
        A probability in (0, 1). Examples: 1 -> 0.50, 2.5 -> 0.714, 9 -> 0.90.
    """
    if short_to_idle <= 0:
        # A zero or negative shortage cost would mean "running short is free or profitable",
        # which makes the optimal plan zero nurses. Treat it as a caller error.
        raise ValueError("short_to_idle must be positive")
    return short_to_idle / (short_to_idle + 1.0)


def bed_week_cost_usd(
    hourly_wage: float = RN_HOURLY_WAGE_USD,
    patients_per_nurse: float = PATIENTS_PER_NURSE,
) -> float:
    """Regular-staff cost of covering ONE occupied bed for ONE week, in dollars.

    One bed needs 1/patients_per_nurse of a nurse, around the clock:
        168 hours / 5 patients per nurse = 33.6 nurse-hours per bed-week
        33.6 x $47.32 = about $1,590 per bed-week.

    This is a deliberately simple proxy: it ignores shift granularity (you cannot hire 0.2 of
    a nurse), skill mix and benefits. It only converts bed-week results into dollars;
    because it scales short and idle costs by the same factor, it never changes which plan
    is cheapest.
    """
    return HOURS_PER_WEEK / patients_per_nurse * hourly_wage


def staffing_cost(actual, plan, short_to_idle: float = AGENCY_MULTIPLE) -> dict:
    """Score a staffing plan against what actually happened, row by row.

    Args:
        actual: occupied beds that actually happened, one value per hospital-week
            (the weekly average census `y`). Array-like of floats.
        plan: beds the hospital staffed for in that same hospital-week. Same shape.
        short_to_idle: cost of one short bed-week relative to one idle bed-week (b / h).
    Returns:
        dict with, averaged over hospital-weeks:
            cost_bed_weeks     - mean cost in units of "one idle bed-week" (unit-free)
            cost_usd           - the same cost in dollars (x bed_week_cost_usd())
            mean_short_beds    - average unmet beds (0 when the plan was enough)
            mean_idle_beds     - average staffed-but-empty beds
            shortfall_rate     - share of hospital-weeks where the plan fell short
            rows               - how many hospital-weeks were scored
    """
    # np.asarray(float) so lists, pandas Series and arrays all behave the same.
    actual = np.asarray(actual, dtype=float)
    plan = np.asarray(plan, dtype=float)
    if actual.shape != plan.shape:
        raise ValueError("actual and plan must have the same shape")
    if not (np.isfinite(actual).all() and np.isfinite(plan).all()):
        # Pitfall: silently dropping NaN rows would let a model "skip" hard weeks and look
        # cheaper. The caller must choose the common rows before scoring (as evaluate.py does).
        raise ValueError("non-finite values; select common rows before scoring")

    # Exactly one of these is positive in each row (or both are zero for a perfect plan).
    short = np.maximum(actual - plan, 0.0)  # beds needed but not staffed -> agency cover
    idle = np.maximum(plan - actual, 0.0)  # beds staffed but not needed -> wasted pay

    # Cost in "idle bed-week" units: an idle bed costs 1, a short bed costs short_to_idle.
    cost = short_to_idle * short + 1.0 * idle

    return {
        "rows": int(actual.size),
        "cost_bed_weeks": float(cost.mean()),
        "cost_usd": float(cost.mean() * bed_week_cost_usd()),
        "mean_short_beds": float(short.mean()),
        "mean_idle_beds": float(idle.mean()),
        "shortfall_rate": float((short > 0).mean()),
    }


# =======================================================================================
# Stage 2: build staffing plans from each forecast and compare their cost.
# =======================================================================================

# Which half of the training hospitals learns the safety margins ("calibrate") and which
# half is scored ("evaluate"). A separate salt from the 20% holdout split in clean.py, so
# the two splits are unrelated to each other.
_HALF_SALT = "staffing-calibration"


def calibration_half(hospital_pk: pd.Series, seed: int = RANDOM_SEED) -> pd.Series:
    """Label every row 'calibrate' or 'evaluate' by hashing its hospital id.

    [course: deterministic split] Hashing (not random sampling) gives the same halves on
    every machine and every run, and every week of a hospital lands in the same half, so no
    hospital is ever both learned from and scored on.

    Args:
        hospital_pk: hospital id per row (any dtype; converted to text).
        seed: mixed into the hash so a different seed gives a different (but fixed) split.
    Returns:
        Series of 'calibrate' / 'evaluate', aligned with the input index.
    """

    def half(pk: str) -> str:
        # md5 of "id:seed:salt" -> a big integer; even -> calibrate, odd -> evaluate.
        # md5 is used as a fair coin here, not for security.
        digest = hashlib.md5(f"{pk}:{seed}:{_HALF_SALT}".encode()).hexdigest()
        return "calibrate" if int(digest, 16) % 2 == 0 else "evaluate"

    # Hash each distinct hospital once (about 4,000), then map back onto ~100,000 rows.
    ids = hospital_pk.astype(str)
    lookup = {pk: half(pk) for pk in ids.unique()}
    return ids.map(lookup)


# The two margin shapes (team decision 2026-11-14, revised after the first real-data run):
#   "sqrt"       - MAIN comparator. margin = k x sqrt(last week's beds).
#                  [domain: square-root staffing, Halfin & Whitt 1981] A census behaves
#                  roughly like a count, whose swings grow with the square root of its size.
#                  One number k per level, learned on the calibration hospitals.
#   "size_bands" - ROBUSTNESS check. Hospitals are cut into (up to) 10 size bands (deciles of
#                  last week's beds) and each band gets its own margin in beds. Assumes nothing
#                  about how swings grow with size; it lets the data say.
# Rejected after the first run: a single percentage of last week's beds. Small hospitals swing
# a lot in percentage terms, so one shared percentage (about 20% at the 90th percentile) made
# large hospitals hugely over-staffed: a weak baseline that inflated every model's saving.
MARGIN_SHAPES = ("sqrt", "size_bands")
N_SIZE_BANDS = 10


def size_scale(beds_lag1) -> np.ndarray:
    """sqrt(last week's beds): the yardstick for the main ("sqrt") margin.

    Floored at 1 bed so a hospital that reported 0 occupied beds last week still gets a
    margin of k beds instead of none.
    """
    return np.sqrt(np.maximum(np.asarray(beds_lag1, dtype=float), 1.0))


def _band_of(beds_lag1, edges: np.ndarray) -> np.ndarray:
    """Which size band (0 .. N_SIZE_BANDS-1) each row's hospital size falls in."""
    beds = np.maximum(np.asarray(beds_lag1, dtype=float), 1.0)
    # searchsorted finds the band whose [lower, upper) range contains each size; clip keeps
    # sizes outside the calibration range (a hospital bigger than any seen) in the end bands.
    return np.clip(np.searchsorted(edges, beds, side="right") - 1, 0, len(edges) - 2)


def learn_margin(actual, point, beds_lag1, level: float, shape: str = "sqrt") -> dict:
    """Learn how far above a point forecast to staff so demand is covered `level` of the time.

    [domain: safety stock] The margin is a quantile of past forecast errors, so it says
    "how wrong this forecast usually is, at this level", sized to each hospital.

    Must only ever be called on calibration rows. Learning the margin on the rows you then
    score would make the comparator look better calibrated than it really is.

    Args:
        actual, point, beds_lag1: per-row actual beds, point forecast, last week's beds.
        level: staffing level (quantile), e.g. 0.9.
        shape: "sqrt" or "size_bands" (see MARGIN_SHAPES).
    Returns:
        A dict describing the margin, consumed by margin_plan():
          sqrt       -> {"shape": "sqrt", "k": k}                    margin = k*sqrt(beds)
          size_bands -> {"shape": "size_bands", "edges": .., "beds": [one margin per band]}
    """
    actual = np.asarray(actual, dtype=float)
    point = np.asarray(point, dtype=float)
    error = actual - point  # positive = the forecast was too low (we would have run short)
    if shape == "sqrt":
        # Divide each error by sqrt(size) so big and small hospitals are on one scale, then
        # take the level quantile: k = "how many sqrt-beds of margin covers `level`".
        return {"shape": "sqrt", "k": float(np.quantile(error / size_scale(beds_lag1), level))}
    if shape == "size_bands":
        beds = np.maximum(np.asarray(beds_lag1, dtype=float), 1.0)
        # Band edges are deciles of hospital size in the calibration rows. np.unique merges
        # repeated edges (many hospitals of identical size), so no band is ever empty; then
        # the outer edges are opened up so every future size falls into some band.
        edges = np.unique(np.quantile(beds, np.linspace(0, 1, N_SIZE_BANDS + 1)))
        edges = np.concatenate([[0.0], edges[1:-1], [np.inf]])
        band = _band_of(beds, edges)
        per_band = [float(np.quantile(error[band == b], level)) for b in range(len(edges) - 1)]
        return {"shape": "size_bands", "edges": edges, "beds": per_band}
    raise ValueError(f"unknown margin shape {shape!r}; expected one of {MARGIN_SHAPES}")


def margin_plan(point, beds_lag1, margin: dict) -> np.ndarray:
    """Staffing plan = point forecast + the learned margin for each hospital's size, >= 0."""
    point = np.asarray(point, dtype=float)
    if margin["shape"] == "sqrt":
        extra = margin["k"] * size_scale(beds_lag1)
    else:
        extra = np.asarray(margin["beds"])[_band_of(beds_lag1, margin["edges"])]
    return np.maximum(0.0, point + extra)


def margin_beds_at(margin: dict, beds: float = 100.0) -> float:
    """The margin in beds for a hospital of a given size: a human-readable summary.

    Example: k = 1.5 under "sqrt" -> 1.5 x sqrt(100) = 15 extra beds for a 100-bed hospital.
    """
    return float(margin_plan(np.array([0.0]), np.array([beds]), margin)[0])


# ---------------------------------------------------------------------------------------
# Stage 3/4: the 20 staffing levels the MLP predicts (team decision 2026-11-14).
# Every 5th percentile from 5% to 95% (19 levels), plus the agency level 2.5/3.5 = 71.43%
# exactly, so the headline scenario is read off the model and never guessed between 70% and
# 75%. It is derived from AGENCY_MULTIPLE, so changing the cost ratio moves it automatically.
# ladder_models.py imports this tuple to size the MLP's output layer: one list, one truth.
# ---------------------------------------------------------------------------------------
STAFFING_LEVELS = tuple(
    sorted({round(0.05 * i, 2) for i in range(1, 20)} | {critical_ratio(AGENCY_MULTIPLE)})
)


def level_column(level: float) -> str:
    """Name of the MLP column holding the `level` quantile.

    Whole percentages keep Madhav's original names (0.9 -> 'quantile_mlp_p90'), so every
    existing metric (p10/p50/p90, the 80% interval) still finds its columns. A fractional
    level keeps one decimal (2.5/3.5 -> 'quantile_mlp_p71.4'), so it can never be confused
    with the 71st or 70th percentile.
    """
    percent = level * 100
    if abs(percent - round(percent)) < 1e-9:
        return f"quantile_mlp_p{round(percent)}"
    return f"quantile_mlp_p{percent:.1f}"


def cost_ratio_for_level(level: float) -> float:
    """Inverse of critical_ratio: the short:idle cost ratio that makes `level` optimal.

    level 0.5 -> 1:1, 0.75 -> 3:1, 0.9 -> 9:1. Lets us sweep over staffing levels and still
    say which real-world cost situation each level corresponds to.
    """
    return level / (1.0 - level)


# The point forecasts that get a learned safety margin. Key = name prefix in results,
# value = the column in the ladder predictions file holding that point forecast.
POINT_FORECASTS = {
    "persistence": "beds_lag1",  # "next week = this week"
    "lightgbm": "lightgbm",  # best point forecast in the ladder
}
# Every result is compared with this one: the strongest simple rule we found on validation.
BASELINE = "persistence_plus_sqrt_margin"


def calibrate_mlp_level(calibration: pd.DataFrame, level: float) -> dict | None:
    """Learn a small correction that makes the MLP's `level` quantile hold `level` of the time.

    [method: conformalized quantile regression, Romano, Patterson & Candes (2019)] On rows the
    model never trained on, measure how far the actual census landed above the MLP's quantile,
    and take the `level` quantile of that miss as the correction. Staffing to quantile +
    correction then covers demand `level` of the time on similar rows. (Team decision
    2026-11-15, option b.)

    One correction PER HOSPITAL-SIZE BAND (team decision A, 2026-11-15), not one shared
    sqrt(size) correction. QC on validation showed a shared correction was right on average
    but wrong by size: the 90% plan covered 92.6% of weeks in hospitals of <=10 beds and only
    85.3% in hospitals of >400 beds. Per band it is 89.4% to 90.5% everywhere, at slightly
    lower total cost. It is learn_margin(shape="size_bands"), the comparators' robustness
    margin, applied to the MLP's own quantile, on the same calibration hospitals.

    Returns:
        The margin dict for margin_plan(), or None if the MLP does not predict this level.
    """
    column = level_column(level)
    if column not in calibration:
        return None
    return learn_margin(
        calibration["y"], calibration[column], calibration["beds_lag1"], level, shape="size_bands"
    )


def compare_staffing(
    calibration: pd.DataFrame,
    evaluation: dict[str, pd.DataFrame],
    levels,
    *,
    allow_test: bool = False,
) -> pd.DataFrame:
    """Cost of every staffing plan at every level, on every evaluation group.

    Plans compared at each level:
        persistence_plus_sqrt_margin     (BASELINE)  lightgbm_plus_sqrt_margin
        persistence_plus_size_bands_margin           lightgbm_plus_size_bands_margin
        quantile_mlp  - only at levels the MLP actually predicts (no guessing in between)
        quantile_mlp_calibrated - the same, plus its calibration correction (conformal)

    Args:
        calibration: rows used ONLY to learn the margins. Needs y, beds_lag1, lightgbm.
        evaluation: {group name: rows to score}, e.g. {"train_hospitals_eval_half": ...,
            "unseen_hospitals": ...}. Every plan is scored on exactly these rows.
        levels: staffing levels (quantiles) to test, e.g. [0.5, 0.714, 0.9].
        allow_test: must be True to pass test-period rows. A guard so the test set can only
            be opened deliberately, once, in the final run.
    Returns:
        One row per (group, level, plan): costs in bed-weeks and dollars, short/idle beds,
        shortfall rate, the margin for a 100-bed hospital (margin plans only), and the %
        cost saving versus BASELINE at the same group and level (positive = cheaper).
    """
    frames = [calibration, *evaluation.values()]
    if not allow_test and any((f.get("period") == "test").any() for f in frames):
        raise ValueError("test rows passed without allow_test=True; test is opened once only")

    rows = []
    for level in levels:
        ratio = cost_ratio_for_level(level)
        # Learn every (point forecast, shape) margin once per level, from calibration only.
        margins = {
            f"{name}_plus_{shape}_margin": (
                column,
                learn_margin(
                    calibration["y"],
                    calibration[column],
                    calibration["beds_lag1"],
                    level,
                    shape,
                ),
            )
            for name, column in POINT_FORECASTS.items()
            for shape in MARGIN_SHAPES
        }
        # The MLP's calibration correction at this level, from the same calibration rows.
        mlp_margin = calibrate_mlp_level(calibration, level)
        if mlp_margin is not None:
            margins["quantile_mlp_calibrated"] = (level_column(level), mlp_margin)
        for group, frame in evaluation.items():
            # df: one row per (hospital, target week) in this evaluation group.
            # Every margin plan, including the calibrated MLP: forecast + learned margin.
            plans = {
                plan_name: margin_plan(frame[column], frame["beds_lag1"], margin)
                for plan_name, (column, margin) in margins.items()
            }
            # The raw MLP needs no margin: its `level` quantile already IS a staffing plan.
            # Kept next to the calibrated one so the effect of calibration is visible.
            # Team decision "wait": only exact quantiles count, missing levels are skipped.
            if level_column(level) in frame:
                plans["quantile_mlp"] = np.maximum(0.0, frame[level_column(level)])
            for plan_name, plan in plans.items():
                result = staffing_cost(frame["y"], plan, short_to_idle=ratio)
                margin = margins.get(plan_name, (None, None))[1]
                rows.append(
                    {
                        "group": group,
                        "level": level,
                        "short_to_idle": ratio,
                        "plan": plan_name,
                        "margin_beds_at_100_bed_hospital": (
                            margin_beds_at(margin) if margin else np.nan
                        ),
                        **result,
                    }
                )

    out = pd.DataFrame(rows)
    # Saving vs BASELINE at the same group and level.
    base = out.loc[out["plan"].eq(BASELINE)].set_index(["group", "level"])["cost_bed_weeks"]
    baseline_cost = out.set_index(["group", "level"]).index.map(base)
    out["saving_vs_baseline_pct"] = 100 * (1 - out["cost_bed_weeks"] / baseline_cost)
    return out


def validation_groups(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Split saved validation predictions into calibration rows and evaluation groups.

    Uses the ladder's validation predictions file (data/processed/ladder_predictions.parquet):
      calibrate                  - training hospitals, calibration half (learn margins here)
      train_hospitals_eval_half  - training hospitals, the other half (score here)
      unseen_hospitals           - the 20% holdout hospitals (score here too)
    """
    train = predictions.loc[predictions["hospital_split"].eq("train")]
    half = calibration_half(train["hospital_pk"])
    calibration = train.loc[half.eq("calibrate")]
    evaluation = {
        "train_hospitals_eval_half": train.loc[half.eq("evaluate")],
        "unseen_hospitals": predictions.loc[predictions["hospital_split"].eq("holdout")],
    }
    return calibration, evaluation


# =======================================================================================
# Stage 4: is the MLP's uncertainty honest (calibration), and what is it worth (cost)?
# =======================================================================================


def calibration_table(
    evaluation: dict[str, pd.DataFrame],
    levels=STAFFING_LEVELS,
    calibration: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """For every level the MLP predicts: how often did the actual beds fall below it?

    [domain: probabilistic calibration] If the MLP is honest, its 70th percentile should sit
    above the actual census about 70% of the time, its 90th about 90%, and so on. A level
    whose observed share is far from its nominal value would make the staffing plan at that
    level systematically short (observed too low) or wasteful (observed too high).

    Args:
        evaluation: {group name: rows}, as in compare_staffing (validation or test rows).
        levels: the levels to check; levels the MLP does not predict are skipped.
        calibration: if given, the calibration rows; the table then also checks the
            calibrated MLP (calibrate_mlp_level learned on these rows), so raw and calibrated
            can be compared on the same evaluation rows.
    Returns:
        One row per (group, version, level), version "raw" or "calibrated": nominal level,
        observed share of actuals at or below the plan, and the gap in percentage points
        (observed - nominal).
    """
    rows = []
    for level in levels:
        column = level_column(level)
        mlp_margin = calibrate_mlp_level(calibration, level) if calibration is not None else None
        for group, frame in evaluation.items():
            if column not in frame:
                continue  # a level the MLP does not predict
            actual = frame["y"].to_numpy(dtype=float)
            # Same >= 0 floor as the staffing plan, so we check what is actually staffed.
            versions = {"raw": np.maximum(0.0, frame[column].to_numpy(dtype=float))}
            if mlp_margin is not None:
                versions["calibrated"] = margin_plan(frame[column], frame["beds_lag1"], mlp_margin)
            for version, plan in versions.items():
                observed = float((actual <= plan).mean())
                rows.append(
                    {
                        "group": group,
                        "version": version,
                        "level": level,
                        "observed_share_below": observed,
                        "gap_points": 100 * (observed - level),
                        "rows": int(actual.size),
                    }
                )
    return pd.DataFrame(rows)


def run_staffing(predictions_path, out_dir, levels=STAFFING_LEVELS) -> dict:
    """Validation only: calibration and cost comparison from the saved ladder predictions.

    Reads data/processed/ladder_predictions.parquet (written by `smartops ladder`), splits it
    into calibration and evaluation hospitals (validation_groups), and writes:
        <out_dir>/calibration.csv     - calibration_table() for every evaluation group
        <out_dir>/staffing_costs.csv  - compare_staffing() at every level
    The test period is never read here; the final test run is a separate, explicit step.

    Returns:
        {"calibration": DataFrame, "costs": DataFrame} for printing or charting.
    """
    from pathlib import Path

    predictions = pd.read_parquet(predictions_path)
    calibration, evaluation = validation_groups(predictions)
    costs = compare_staffing(calibration, evaluation, levels)  # refuses test rows by default
    calib = calibration_table(evaluation, levels, calibration=calibration)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib.to_csv(out_dir / "calibration.csv", index=False)
    costs.to_csv(out_dir / "staffing_costs.csv", index=False)
    return {"calibration": calib, "costs": costs}


# =======================================================================================
# Stage 5: the single final test run.
# =======================================================================================


def final_test_groups(
    validation_predictions: pd.DataFrame, test_predictions: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Calibration rows and evaluation groups for the one final test run (decision A2).

    Calibration = ALL validation rows (training and unseen hospitals): with the test period
    held out, every validation week can teach the margins and the MLP's calibration. Each
    test group is then scored once, with nothing learned from test.
    """
    test = test_predictions.loc[test_predictions["period"].eq("test")]
    evaluation = {
        "train_hospitals": test.loc[test["hospital_split"].eq("train")],
        "unseen_hospitals": test.loc[test["hospital_split"].eq("holdout")],
    }
    return validation_predictions, evaluation


def run_staffing_test(
    validation_predictions_path, test_predictions_path, out_dir, levels=STAFFING_LEVELS
) -> dict:
    """Final test: learn margins and calibration on validation, score test once.

    Both prediction files must come from the SAME fitted models. `smartops final-test`
    refits the ladder and writes them side by side:
        data/processed/final_test/selection_predictions.parquet  (validation)
        data/processed/ladder_test_predictions.parquet           (test)
    Writes calibration.csv and staffing_costs.csv to `out_dir`, like run_staffing().
    """
    from pathlib import Path

    validation = pd.read_parquet(validation_predictions_path)
    if validation["period"].eq("test").any():
        # The calibration file must never contain test rows; that would learn from test.
        raise ValueError("validation predictions contain test rows")
    calibration, evaluation = final_test_groups(validation, pd.read_parquet(test_predictions_path))
    # allow_test=True is the one deliberate place the test period is scored.
    costs = compare_staffing(calibration, evaluation, levels, allow_test=True)
    calib = calibration_table(evaluation, levels, calibration=calibration)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib.to_csv(out_dir / "calibration.csv", index=False)
    costs.to_csv(out_dir / "staffing_costs.csv", index=False)
    return {"calibration": calib, "costs": costs}
