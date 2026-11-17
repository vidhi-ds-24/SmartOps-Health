"""The fixed list of keys an LLM prompt may contain.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code). Original work for SmartOps-Health.

Kept in its own tiny module (no pandas import) so explain.py can check a facts dict before it
goes into a prompt without loading the data stack. facts.py builds exactly these keys.
"""

# Exactly the keys the LLM receives, in the spec's order (+ forecast_range_pct, see facts.py).
FACT_KEYS = (
    "hospital_pk",
    "state",
    "target_week",
    "origin_week",
    "last_week_beds",
    "beds_two_weeks_ago",
    "beds_four_weeks_ago",
    "change_last_week",
    "trend",
    "capacity_beds",
    "occupancy_pct",
    "holiday_week",
    "forecast_median_beds",
    "forecast_low_beds",
    "forecast_high_beds",
    "forecast_range_pct",
    "cost_ratio",
    "staffing_level_pct",
    "recommended_beds",
    "simple_rule_beds",
    "difference_vs_simple_rule_beds",
    "recommended_nurses_on_duty",
    "weekly_cost_of_difference_usd",
)
