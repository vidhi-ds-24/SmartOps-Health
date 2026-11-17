"""Tests for the staffing cost math (src/smartops/staffing.py).

AI-assisted: drafted with Claude, reviewed by Vidhi Kothari.

Each test checks something we can work out by hand, so a failure points at the code,
not at the data.
"""

import numpy as np
import pandas as pd
import pytest

from smartops.staffing import (
    AGENCY_MULTIPLE,
    STAFFING_LEVELS,
    bed_week_cost_usd,
    calibration_half,
    calibration_table,
    compare_staffing,
    cost_ratio_for_level,
    critical_ratio,
    learn_margin,
    level_column,
    margin_beds_at,
    margin_plan,
    staffing_cost,
)


def test_critical_ratio_matches_hand_calculation():
    # Equal costs -> staff to the median; agency case -> 2.5/3.5; 9:1 -> the 90th percentile.
    assert critical_ratio(1.0) == pytest.approx(0.5)
    assert critical_ratio(AGENCY_MULTIPLE) == pytest.approx(2.5 / 3.5)
    assert critical_ratio(9.0) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        critical_ratio(0.0)


def test_staffing_cost_small_example():
    # Week 1: 10 beds needed, 8 staffed -> 2 short. Week 2: 10 needed, 13 staffed -> 3 idle.
    # With short:idle = 2.5, cost = (2.5*2 + 3) / 2 weeks = 4.0 idle-bed-weeks per week.
    result = staffing_cost([10, 10], [8, 13], short_to_idle=2.5)
    assert result["cost_bed_weeks"] == pytest.approx(4.0)
    assert result["mean_short_beds"] == pytest.approx(1.0)
    assert result["mean_idle_beds"] == pytest.approx(1.5)
    assert result["shortfall_rate"] == pytest.approx(0.5)
    assert result["cost_usd"] == pytest.approx(4.0 * bed_week_cost_usd())


def test_bed_week_dollars():
    # 168 hours / 5 patients per nurse x $47.32 per hour.
    assert bed_week_cost_usd() == pytest.approx(168 / 5 * 47.32)


def test_rejects_missing_values_instead_of_dropping_them():
    with pytest.raises(ValueError):
        staffing_cost([10, np.nan], [10, 10])


def test_critical_ratio_quantile_is_the_cheapest_plan():
    # [domain: newsvendor] The core claim of the whole module: if demand is uncertain,
    # staffing to the critical-ratio quantile beats staffing a bit lower or a bit higher.
    # Simulate 200,000 weeks of demand from a known distribution and check it.
    rng = np.random.default_rng(42)
    demand = rng.normal(loc=100, scale=10, size=200_000)
    ratio = AGENCY_MULTIPLE
    best_level = critical_ratio(ratio)  # about 0.714

    def cost_at(level: float) -> float:
        # A constant plan at the given quantile of demand, scored on every simulated week.
        plan = np.full_like(demand, np.quantile(demand, level))
        return staffing_cost(demand, plan, short_to_idle=ratio)["cost_bed_weeks"]

    assert cost_at(best_level) < cost_at(best_level - 0.10)
    assert cost_at(best_level) < cost_at(best_level + 0.10)
    assert cost_at(best_level) < cost_at(0.5)  # the median plan ignores the cost asymmetry


# ---------------------------------------------------------------------------------------
# Stage 2: plans, margins and the comparison table.
# ---------------------------------------------------------------------------------------


def test_calibration_half_is_fixed_and_whole_hospital():
    # Every week of a hospital must land in the same half, and the split must not change
    # between runs (so margins are always learned on the same hospitals).
    ids = pd.Series([f"h{i % 400}" for i in range(4000)])  # 400 hospitals x 10 weeks
    first, second = calibration_half(ids), calibration_half(ids)
    assert first.equals(second)
    assert first.groupby(ids).nunique().eq(1).all()
    share = first.groupby(ids).first().eq("calibrate").mean()
    assert 0.4 < share < 0.6  # a fair coin over 400 hospitals


def test_sqrt_margin_grows_with_square_root_of_size():
    # Errors are exactly 2 x sqrt(last week's beds) everywhere, so the learned k must be 2:
    # a 100-bed hospital gets 20 extra beds, a 400-bed one 40 (not 80: square root, not %).
    beds = np.array([100.0, 400.0, 100.0, 400.0])
    actual = beds + 2 * np.sqrt(beds)
    margin = learn_margin(actual, beds, beds, level=0.9, shape="sqrt")
    assert margin["k"] == pytest.approx(2.0)
    assert margin_plan(beds, beds, margin) == pytest.approx(actual)
    assert margin_beds_at(margin, 100) == pytest.approx(20.0)


def test_size_band_margin_learns_each_band_separately():
    # Small hospitals always run 1 bed over the forecast, big ones 30 over. Each size band
    # must learn its own margin instead of one shared number.
    beds = np.concatenate([np.full(500, 10.0), np.full(500, 1000.0)])
    actual = np.where(beds < 100, beds + 1, beds + 30)
    margin = learn_margin(actual, beds, beds, level=0.9, shape="size_bands")
    assert margin_beds_at(margin, 10) == pytest.approx(1.0)
    assert margin_beds_at(margin, 1000) == pytest.approx(30.0)


def test_cost_ratio_for_level_inverts_critical_ratio():
    for level in (0.5, 0.75, 0.9):
        assert critical_ratio(cost_ratio_for_level(level)) == pytest.approx(level)


def _toy_predictions(rng, n=4000, period="val"):
    # Synthetic validation rows where the "MLP" knows the true spread and LightGBM is a
    # decent point forecast; persistence is last week's value.
    beds = rng.uniform(20, 500, n)
    y = beds * (1 + rng.normal(0, 0.05, n))
    return pd.DataFrame(
        {
            "hospital_pk": [f"h{i % 200}" for i in range(n)],
            "period": period,
            "y": y,
            "beds_lag1": beds,
            "lightgbm": beds * 1.0,
            "quantile_mlp_p50": beds,
            "quantile_mlp_p90": beds * (1 + 1.2816 * 0.05),  # true 90th percentile
        }
    )


def test_compare_staffing_table_and_missing_levels():
    rng = np.random.default_rng(0)
    rows = _toy_predictions(rng)
    half = calibration_half(rows["hospital_pk"])
    table = compare_staffing(
        rows.loc[half.eq("calibrate")],
        {"eval": rows.loc[half.eq("evaluate")]},
        levels=[0.5, 2.5 / 3.5, 0.9],
    )
    # The MLP only predicts p50 and p90, so it is absent at the agency level (0.714):
    # B = wait, no guessing between quantiles.
    mlp_levels = sorted(table.loc[table["plan"].eq("quantile_mlp"), "level"])
    assert mlp_levels == pytest.approx([0.5, 0.9])
    # Every margin plan is present at every level, and the baseline saves 0% by definition.
    assert set(table["plan"]) >= {
        "persistence_plus_sqrt_margin",
        "lightgbm_plus_sqrt_margin",
        "persistence_plus_size_bands_margin",
        "lightgbm_plus_size_bands_margin",
    }
    baseline = table.loc[table["plan"].eq("persistence_plus_sqrt_margin")]
    assert baseline["saving_vs_baseline_pct"].abs().max() == pytest.approx(0.0)


def test_compare_staffing_refuses_test_rows_by_default():
    rng = np.random.default_rng(1)
    rows = _toy_predictions(rng, period="test")
    with pytest.raises(ValueError, match="test"):
        compare_staffing(rows, {"eval": rows}, levels=[0.9])


# ---------------------------------------------------------------------------------------
# Stage 4: staffing levels, column names, calibration.
# ---------------------------------------------------------------------------------------


def test_staffing_levels_are_the_grid_plus_exact_agency_level():
    # 19 five-point levels plus 2.5/3.5 exactly (not 0.71 or 0.714): 20 outputs.
    assert len(STAFFING_LEVELS) == 20
    assert 2.5 / 3.5 in STAFFING_LEVELS
    assert 0.05 in STAFFING_LEVELS and 0.95 in STAFFING_LEVELS
    assert list(STAFFING_LEVELS) == sorted(STAFFING_LEVELS)


def test_level_column_keeps_original_names_and_exact_agency_name():
    # Madhav's p10/p50/p90 names must not change, or existing metrics lose their columns.
    assert level_column(0.1) == "quantile_mlp_p10"
    assert level_column(0.9) == "quantile_mlp_p90"
    assert level_column(2.5 / 3.5) == "quantile_mlp_p71.4"


def test_calibration_table_on_a_perfectly_calibrated_forecast():
    # y ~ Normal(100, 10) and the "MLP" quantiles are the true ones, so every level's observed
    # share should match its nominal level within sampling noise.
    rng = np.random.default_rng(3)
    y = rng.normal(100, 10, 50_000)
    z = {0.1: -1.2816, 0.5: 0.0, 0.9: 1.2816}
    frame = pd.DataFrame({"y": y, **{level_column(q): 100 + 10 * s for q, s in z.items()}})
    table = calibration_table({"eval": frame})
    assert list(table["level"]) == [0.1, 0.5, 0.9]  # missing levels skipped, not invented
    assert table["gap_points"].abs().max() < 1.0


# ---------------------------------------------------------------------------------------
# Option (b): conformal calibration of the MLP's quantiles.
# ---------------------------------------------------------------------------------------


def _biased_mlp_rows(rng, n):
    # Demand ~ Normal(100, 10) in 100-bed hospitals. The "MLP" 90th percentile is 5 beds too
    # low (z = 1.28 - 0.5 = 0.78), so raw it only covers about 78% of weeks instead of 90%.
    y = rng.normal(100, 10, n)
    return pd.DataFrame(
        {
            "y": y,
            "beds_lag1": 100.0,
            "lightgbm": 100.0,
            "quantile_mlp_p90": 100 + 1.2816 * 10 - 5,
        }
    )


def test_calibration_repairs_a_biased_quantile():
    rng = np.random.default_rng(7)
    calibration, evaluation = _biased_mlp_rows(rng, 20_000), _biased_mlp_rows(rng, 20_000)
    table = calibration_table({"eval": evaluation}, levels=[0.9], calibration=calibration)
    raw = table.loc[table["version"].eq("raw"), "observed_share_below"].item()
    fixed = table.loc[table["version"].eq("calibrated"), "observed_share_below"].item()
    assert raw < 0.80  # the bias is real
    assert fixed == pytest.approx(0.9, abs=0.01)  # learned on other rows, holds on these


def test_calibrated_mlp_is_compared_alongside_the_raw_one():
    rng = np.random.default_rng(8)
    rows = _toy_predictions(rng)
    half = calibration_half(rows["hospital_pk"])
    table = compare_staffing(
        rows.loc[half.eq("calibrate")], {"eval": rows.loc[half.eq("evaluate")]}, levels=[0.9]
    )
    assert {"quantile_mlp", "quantile_mlp_calibrated"} <= set(table["plan"])
    # Its correction is reported like any other margin.
    calibrated = table.loc[table["plan"].eq("quantile_mlp_calibrated")]
    assert calibrated["margin_beds_at_100_bed_hospital"].notna().all()


# ---------------------------------------------------------------------------------------
# Stage 5: the single final test run.
# ---------------------------------------------------------------------------------------


def _split_rows(rng, period, n=4000):
    rows = _toy_predictions(rng, n=n, period=period)
    rows["hospital_split"] = np.where(np.arange(n) % 5 == 0, "holdout", "train")
    rows["quantile_mlp_p71.4"] = rows["beds_lag1"] * (1 + 0.566 * 0.05)
    return rows


def test_final_test_run_learns_on_validation_and_scores_test(tmp_path):
    from smartops.staffing import run_staffing_test

    rng = np.random.default_rng(11)
    _split_rows(rng, "val").to_parquet(tmp_path / "val.parquet")
    _split_rows(rng, "test").to_parquet(tmp_path / "test.parquet")
    result = run_staffing_test(
        tmp_path / "val.parquet", tmp_path / "test.parquet", tmp_path / "out"
    )
    costs = result["costs"]
    assert set(costs["group"]) == {"train_hospitals", "unseen_hospitals"}
    assert (tmp_path / "out" / "staffing_costs.csv").exists()
    assert (tmp_path / "out" / "calibration.csv").exists()


def test_final_test_run_refuses_test_rows_in_the_calibration_file(tmp_path):
    from smartops.staffing import run_staffing_test

    rng = np.random.default_rng(12)
    leaky = pd.concat([_split_rows(rng, "val"), _split_rows(rng, "test")])
    leaky.to_parquet(tmp_path / "val.parquet")
    _split_rows(rng, "test").to_parquet(tmp_path / "test.parquet")
    with pytest.raises(ValueError, match="test rows"):
        run_staffing_test(tmp_path / "val.parquet", tmp_path / "test.parquet", tmp_path / "out")


def test_calibration_is_correct_within_each_hospital_size():
    # Decision A: the MLP's 90th percentile is too HIGH for small hospitals and too LOW for
    # large ones, but right on average. A single shared correction cannot fix both; one
    # correction per size band must bring every size to about 90%.
    rng = np.random.default_rng(13)

    def rows(n):
        beds = np.where(np.arange(n) % 2 == 0, 10.0, 500.0)
        y = beds + rng.normal(0, np.sqrt(beds), n)
        bias = np.where(beds < 100, +2.0, -2.0) * np.sqrt(beds)  # small over, large under
        return pd.DataFrame(
            {"y": y, "beds_lag1": beds, "quantile_mlp_p90": beds + 1.2816 * np.sqrt(beds) + bias}
        )

    calibration, evaluation = rows(40_000), rows(40_000)
    table = calibration_table({"eval": evaluation}, levels=[0.9], calibration=calibration)
    assert table.loc[table["version"].eq("calibrated"), "observed_share_below"].item() == (
        pytest.approx(0.9, abs=0.01)
    )
    from smartops.staffing import calibrate_mlp_level

    margin = calibrate_mlp_level(calibration, 0.9)
    plan = margin_plan(evaluation["quantile_mlp_p90"], evaluation["beds_lag1"], margin)
    for size in (10.0, 500.0):
        mask = evaluation["beds_lag1"].eq(size)
        assert (evaluation["y"][mask] <= plan[mask]).mean() == pytest.approx(0.9, abs=0.015)
