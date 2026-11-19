"""Step 2 of the LLM interface: a deterministic explanation, written by code, no LLM.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code).
Original work for SmartOps-Health.

Why a template exists (two jobs)
--------------------------------
1. FALLBACK. If the LLM's text fails the number check twice (Step 5), the coordinator still
   gets an explanation, and this one is correct by construction: every number in it is copied
   from the facts dict, never computed here.
2. DELETION-TEST BASELINE. The course asks "what is lost without the LLM?" The fair comparison
   is not "LLM vs nothing" but "LLM vs this template". The evaluation (Step 7) rates both side
   by side; if the template is just as good, that is an honest finding.

Rules this file follows
-----------------------
- Only fact VALUES are printed. Words are chosen from facts (e.g. "more" vs "fewer"), but no
  new number is made, with one exception: a negative difference is printed without its sign
  ("3.5 beds fewer", not "-3.5 beds fewer"). Step 3's number check accepts the absolute value
  of a fact for that reason.
- Four sentences: (1) recent census and trend, (2) forecast and its 80% range,
  (3) the plan, why it sits where it does at this cost ratio, in nurses, and its intended
  coverage level (an aim, not a guarantee), (4) the comparison with the simple rule, in beds,
  with the regular-wage dollar scale of that difference (not a saving).
- It never sees the actual outcome: it takes only the facts dict.
"""

from __future__ import annotations

# Plain-language wording for the code-computed trend label (facts.trend_label).
TREND_WORDS = {
    "rising": "rising",
    "falling": "falling",
    "stable": "stable",
    "unknown": "not yet clear (fewer than four weeks of history)",
}


def _num(value: float | int) -> str:
    """Print a fact as given, without a trailing '.0' (212.0 -> '212', 71.4 -> '71.4').

    This only changes how the number LOOKS: 212.0 and 212 are the same value, so the number
    check sees the same number either way.
    """
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def template_explanation(facts: dict) -> str:
    """Explain one staffing recommendation from the facts dict alone, in four sentences."""
    trend = TREND_WORDS.get(facts["trend"], facts["trend"])

    # Sentence 1: where the hospital is now.
    s1 = (
        f"Last week this hospital had {_num(facts['last_week_beds'])} occupied beds, "
        f"and the recent trend is {trend}."
    )

    # Sentence 2: the forecast and how uncertain it is (MLP 10th-90th percentile = 80% range).
    # A holiday is a clause, not an extra sentence, so the template stays at four sentences.
    holiday = ", and it accounts for next week being a holiday week" * bool(
        facts.get("holiday_week")
    )
    s2 = (
        f"The forecast for next week is {_num(facts['forecast_median_beds'])} beds, "
        f"with an {_num(facts['forecast_range_pct'])}% range of "
        f"{_num(facts['forecast_low_beds'])} to "
        f"{_num(facts['forecast_high_beds'])} beds{holiday}."
    )

    # Sentence 3: the plan. Its position relative to the median depends on the cost ratio:
    # when running short costs more than an idle bed, the plan sits above the median.
    recommended, median = facts["recommended_beds"], facts["forecast_median_beds"]
    if recommended > median:
        position = "above"
    elif recommended < median:
        position = "below"
    else:
        position = "at"
    # staffing_level_pct is the INTENDED coverage (the quantile the plan is calibrated to),
    # not a promise about any single week, so it is worded as an aim, never as a guarantee.
    s3 = (
        f"Because running short costs {_num(facts['cost_ratio'])}x as much as an idle bed, "
        f"the plan is {_num(recommended)} beds (about "
        f"{_num(facts['recommended_nurses_on_duty'])} nurses on duty), {position} the forecast "
        f"and aimed at covering demand in {_num(facts['staffing_level_pct'])}% of weeks; that "
        f"is the intended coverage level, not a guarantee."
    )

    # Sentence 4: how the plan differs from the simple rule (last week + standard margin).
    # The dollar figure is |difference| x bed_week_cost_usd(), which staffing.py defines as the
    # regular-staff cost of covering one bed for one week (a proxy, about $1,590). It shows the
    # SCALE of the difference only. It is not a saving or a loss: what a plan really costs
    # depends on next week's actual demand (staffing_cost() charges shortages at 2.5x), which
    # nobody knows when planning.
    difference = facts["difference_vs_simple_rule_beds"]
    simple = _num(facts["simple_rule_beds"])
    if difference == 0:
        s4 = f"This is the same as the simple rule of last week's census plus a margin ({simple})."
    else:
        size = _num(abs(difference))
        direction = "more" if difference > 0 else "fewer"
        s4 = (
            f"That is {size} beds {direction} than the simple rule of last week's census plus "
            f"a margin ({simple} beds); at the regular nurse wage, {size} beds for one week "
            f"cost about ${facts['weekly_cost_of_difference_usd']:,}, which shows the scale of "
            f"the difference, not a guaranteed saving or loss."
        )
    return " ".join([s1, s2, s3, s4])
