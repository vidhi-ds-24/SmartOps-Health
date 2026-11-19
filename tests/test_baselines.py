"""The monthly rule uses complete validation history and a matching comparator."""

import duckdb

from smartops.baselines import score_baselines


def test_monthly_mean_scores_only_complete_finite_validation_rows(tmp_path):
    features = tmp_path / "features.parquet"
    duckdb.sql(
        """SELECT * FROM (VALUES
            ('val', 'train', 14.0, 10.0, 12.0, 14.0, 16.0, 8.0),
            ('val', 'train', 20.0, 20.0, 20.0, NULL, 20.0, 20.0),
            ('val', 'train', 99.0, NULL, 1.0, 1.0, 1.0, 1.0),
            ('val', 'train', 20.0, 20.0, CAST('NaN' AS DOUBLE), 20.0, 20.0, 20.0),
            ('test', 'holdout', 5.0, 8.0, 6.0, 4.0, 2.0, 8.0)
        ) AS t(period, hospital_split, y, beds_lag1, beds_lag2,
               beds_lag3, beds_lag4, beds_lag52)"""
    ).write_parquet(str(features))

    results = score_baselines(features, tmp_path / "baselines.json")

    val = results["val/train_hospitals"]
    assert val["monthly_rows"] == {
        "n": 1,
        "monthly_mae": 1.0,
        "persistence_mae": 4.0,
    }
    assert results["val/holdout_hospitals"]["monthly_rows"] == {
        "n": 0,
        "monthly_mae": None,
        "persistence_mae": None,
    }
    assert "monthly_rows" not in results["test/holdout_hospitals"]
