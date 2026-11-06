"""The shared feature table every model and baseline trains and is scored on.

One row is one forecast: standing at the end of `origin_week`, predict occupied beds in
`target_week` (= origin_week + 7 days). The inputs are exactly the ones the proposal fixes:
occupancy lags 1-4 and 52, capacity, week of year, state, and lagged COVID and flu counts.

Lags are counted back from the target week, so
    beds_lag1  = beds in origin_week          (persistence predicts y = beds_lag1)
    beds_lag52 = beds 52 weeks before target  (seasonal naive predicts y = beds_lag52)

The table is built from data/clean/beds_weekly.parquet, whose weekly grid has no gaps, so
"k rows back" is always "k weeks back". A sample's `period` and `hospital_split` are those of
its target week, so no val or test target is ever trained on.

Values a model may not see are kept as NULL (not filled): each model decides how to handle
them, and the ablation measures what that choice does.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from smartops.config import TRAIN_START
from smartops.data.clean import DataValidationError, period_sql

OCCUPANCY_LAGS = (1, 2, 3, 4, 52)

# Columns a model may use as inputs. Everything else in the table is a key, a target, or metadata.
FEATURES = (
    *(f"beds_lag{k}" for k in OCCUPANCY_LAGS),
    "capacity_lag1",
    "week_of_year",
    "state",
    "covid_lag1",
    "flu_lag1",
)


def _features_sql(clean_path: Path) -> str:
    # beds_lag{k} sits k weeks before the target, i.e. k-1 rows before the origin row.
    lags = ",\n".join(
        f"lag(beds_used, {k - 1}) OVER w AS beds_lag{k}" if k > 1 else "beds_used AS beds_lag1"
        for k in OCCUPANCY_LAGS
    )
    return f"""
        CREATE TABLE features AS
        WITH f AS (
            SELECT hospital_pk,
                   week AS origin_week,
                   lead(week) OVER w AS target_week,
                   -- targets (next week)
                   lead(beds_used) OVER w AS y,
                   lead(beds_used_filled) OVER w AS y_filled,
                   lead(beds_used_status) OVER w AS y_status,
                   lead(capacity) OVER w AS y_capacity,
                   lead(flag_over_capacity) OVER w AS y_flag_over_capacity,
                   -- inputs (known at the end of the origin week)
                   {lags},
                   beds_used_status AS beds_lag1_status,
                   capacity AS capacity_lag1,
                   covid_beds AS covid_lag1,
                   flu_patients AS flu_lag1,
                   state,
                   -- metadata
                   hospital_subtype,
                   hospital_split
            FROM '{clean_path}'
            WINDOW w AS (PARTITION BY hospital_pk ORDER BY week)
        )
        SELECT hospital_pk, origin_week, target_week,
               {period_sql("target_week")} AS period,
               hospital_split,
               y, y_filled, y_status, y_capacity, y_flag_over_capacity,
               {", ".join(f"beds_lag{k}" for k in OCCUPANCY_LAGS)},
               beds_lag1_status, capacity_lag1,
               weekofyear(target_week) AS week_of_year,
               state, covid_lag1, flu_lag1,
               hospital_subtype
        FROM f
        WHERE target_week IS NOT NULL AND target_week >= DATE '{TRAIN_START}'
        ORDER BY hospital_pk, target_week
    """


def build_features(clean_path: Path, out_path: Path) -> dict:
    """Write the feature table. Returns (and prints) how many rows have each piece."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    gaps = con.execute(
        f"""SELECT count(*) FROM (
                SELECT week - lag(week) OVER (PARTITION BY hospital_pk ORDER BY week) AS d
                FROM '{clean_path}') WHERE d <> 7"""
    ).fetchone()[0]
    if gaps:
        raise DataValidationError(f"beds_weekly has {gaps} non-weekly steps; rerun clean")

    con.execute(_features_sql(clean_path))
    con.execute(f"COPY features TO '{out_path}' (FORMAT parquet, COMPRESSION zstd)")

    def one(sql: str) -> int:
        return int(con.execute(f"SELECT count(*) FROM features {sql}").fetchone()[0])

    summary = {
        "rows": one(""),
        "rows_with_target_y": one("WHERE y IS NOT NULL"),
        "rows_with_target_and_lag1": one("WHERE y IS NOT NULL AND beds_lag1 IS NOT NULL"),
        "rows_with_target_and_lag52": one("WHERE y IS NOT NULL AND beds_lag52 IS NOT NULL"),
        "rows_with_target_and_all_occupancy_lags": one(
            "WHERE y IS NOT NULL AND "
            + " AND ".join(f"beds_lag{k} IS NOT NULL" for k in OCCUPANCY_LAGS)
        ),
    }
    print(f"wrote {out_path} ({summary['rows']:,} rows)")
    for k, v in summary.items():
        print(f"  {v:>12,}  {k}")
    return summary
