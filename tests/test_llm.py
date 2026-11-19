"""Tests for the LLM explanation interface (src/smartops/llm/).

AI-assisted: drafted with Claude Code, reviewed by Suhani Ingle.

Step 1: the facts builder, on small synthetic data. No real data, no model bundle, no network.
Each expected value is recomputed independently with the team's staffing functions, so a
failure points at facts.py, not at the data.
"""

import csv
import hashlib
import json
import os
import re
import sys
import types

import numpy as np
import pandas as pd
import pytest

from smartops import staffing
from smartops.llm import evaluate
from smartops.llm import facts as facts_module
from smartops.llm.client import (
    LLM_MODEL,
    LLMCallError,
    LLMClient,
    LLMResponse,
    ReplayMissError,
    request_key,
)
from smartops.llm.explain import (
    SYSTEM_PROMPT,
    Explanation,
    build_user_prompt,
    explain,
    retry_prompt,
)
from smartops.llm.facts import FACT_KEYS, FactsBuilder, resolve_level, trend_label
from smartops.llm.numbers import extract_numbers, number_check
from smartops.llm.template import template_explanation

N_HOSPITALS = 60
WEEKS = pd.date_range("2023-01-08", periods=6, freq="7D")


def _toy_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation predictions + engineered features for 60 hospitals x 6 weeks.

    Every 5th hospital is an unseen ("holdout") hospital; the rest are training hospitals,
    which validation_groups() splits into calibration and evaluation halves by hash.
    """
    rng = np.random.default_rng(0)
    pred_rows, feat_rows = [], []
    for h in range(N_HOSPITALS):
        pk = f"H{h:03d}"
        size = 10 + 8 * h  # hospitals from 10 to ~480 beds, so every size band is populated
        for week in WEEKS:
            lags = size + rng.normal(0, 2, size=4)  # beds_lag1 .. beds_lag4
            median = lags[0] + rng.normal(0, 1)
            spread = 0.05 * size + 1
            pred = {
                "hospital_pk": pk,
                "target_week": week,
                "period": "val",
                "hospital_split": "holdout" if h % 5 == 0 else "train",
                "y": median + rng.normal(0, spread),
                "beds_lag1": lags[0],
                "momentum": 999.0,  # the momentum MODEL's prediction: must never leak into facts
            }
            # Monotone quantile columns for every level the MLP predicts (p5 .. p95, p71.4).
            for level in staffing.STAFFING_LEVELS:
                z = (level - 0.5) * 3.3
                pred[staffing.level_column(level)] = median + z * spread
            pred_rows.append(pred)
            feat_rows.append(
                {
                    "hospital_pk": pk,
                    "target_week": week,
                    "origin_week": week - pd.Timedelta(days=7),
                    "beds_lag2": lags[1],
                    "beds_lag3": lags[2],
                    "beds_lag4": lags[3],
                    "capacity_lag1": size * 1.3,
                    "occupancy_rate_lag1": lags[0] / (size * 1.3),
                    "momentum": lags[0] - lags[1],  # the FEATURE
                    "slope_4w": (3 * lags[0] + lags[1] - lags[2] - 3 * lags[3]) / 10,
                    "holiday_week": int(week == WEEKS[2]),
                    "state": "MA",
                }
            )
    return pd.DataFrame(pred_rows), pd.DataFrame(feat_rows)


@pytest.fixture(scope="module")
def toy():
    predictions, features = _toy_data()
    return predictions, features, FactsBuilder(predictions, features)


def _first_row(builder: FactsBuilder) -> pd.Series:
    return builder.explainable_rows().iloc[0]


def test_facts_have_exactly_the_spec_keys_and_no_outcome(toy):
    _, _, builder = toy
    row = _first_row(builder)
    result = builder.build(row.hospital_pk, row.target_week)
    assert tuple(result.facts) == FACT_KEYS
    # The actual census is evaluation-only: separate dict, never in the facts.
    assert "y" not in result.facts and "actual_beds" not in result.facts
    assert result.outcome == {"actual_beds": round(float(row.y), 1)}
    json.dumps(result.facts)  # must be valid JSON for the prompt and the frozen eval file


def test_plans_match_the_staffing_functions(toy):
    predictions, _, builder = toy
    row = _first_row(builder)
    f = builder.build(row.hospital_pk, row.target_week, cost_ratio=2.5).facts

    # Recompute independently, exactly like run_staffing(): margins on the calibration half.
    level = staffing.critical_ratio(2.5)
    calibration, _ = staffing.validation_groups(predictions)
    mlp_margin = staffing.calibrate_mlp_level(calibration, level)
    simple_margin = staffing.learn_margin(
        calibration.y, calibration.beds_lag1, calibration.beds_lag1, level, "sqrt"
    )
    recommended = staffing.margin_plan([row["quantile_mlp_p71.4"]], [row.beds_lag1], mlp_margin)
    simple = staffing.margin_plan([row.beds_lag1], [row.beds_lag1], simple_margin)

    rec, simp = float(recommended[0]), float(simple[0])
    assert f["staffing_level_pct"] == 71.4
    assert f["recommended_beds"] == round(rec, 1)
    assert f["simple_rule_beds"] == round(simp, 1)
    # Derived facts come from the UNROUNDED plans, rounded once at the end (spec).
    assert f["difference_vs_simple_rule_beds"] == round(rec - simp, 1)
    assert f["recommended_nurses_on_duty"] == round(rec / 5, 1)
    expected_cost = int(round(abs(rec - simp) * staffing.bed_week_cost_usd() / 10) * 10)
    assert f["weekly_cost_of_difference_usd"] == expected_cost
    assert f["weekly_cost_of_difference_usd"] % 10 == 0


def test_inputs_are_copied_and_rounded(toy):
    _, features, builder = toy
    row = _first_row(builder)
    f = builder.build(row.hospital_pk, row.target_week).facts
    feat = features.set_index(["hospital_pk", "target_week"]).loc[
        (row.hospital_pk, row.target_week)
    ]
    assert f["last_week_beds"] == round(float(row.beds_lag1), 1)
    assert f["beds_four_weeks_ago"] == round(float(feat.beds_lag4), 1)
    # change_last_week is the momentum FEATURE (lag1 - lag2), not the model prediction (999).
    assert f["change_last_week"] == round(float(feat.momentum), 1)
    assert f["forecast_low_beds"] < f["forecast_median_beds"] < f["forecast_high_beds"]
    assert f["occupancy_pct"] == round(100 * feat.occupancy_rate_lag1)
    assert isinstance(f["capacity_beds"], int)
    assert f["target_week"] == row.target_week.date().isoformat()
    assert f["trend"] == trend_label(feat.slope_4w)


@pytest.mark.parametrize(
    ("slope", "label"),
    [(0.51, "rising"), (0.5, "stable"), (0.0, "stable"), (-0.5, "stable"), (-0.51, "falling")],
)
def test_trend_thresholds(slope, label):
    assert trend_label(slope) == label


def test_trend_unknown_when_history_missing():
    assert trend_label(float("nan")) == "unknown"


@pytest.mark.parametrize(("ratio", "level"), [(1.0, 0.5), (1.5, 0.6), (3.0, 0.75), (9.0, 0.9)])
def test_supported_cost_ratios_map_to_model_levels(ratio, level):
    assert resolve_level(ratio) == level
    assert resolve_level(2.5) in staffing.STAFFING_LEVELS  # the 71.4% agency level


def test_every_model_level_ratio_is_supported():
    # The supported ratios come from the implementation, not from assumptions: each staffing
    # level the MLP predicts (STAFFING_LEVELS) has one cost ratio, level / (1 - level).
    # Checked 2026-11-16: 1, 1.5, 2.5, 3, 4, 9, 19 (plus fractions below 1, e.g. 0.25).
    for level in staffing.STAFFING_LEVELS:
        assert resolve_level(staffing.cost_ratio_for_level(level)) == level


# Genuinely unsupported: 2.0 -> 0.667, 3.5 -> 0.778, 5.0 -> 0.833, 10.0 -> 0.909 are not
# levels the MLP predicts; 0 and negative ratios are invalid in critical_ratio() itself.
@pytest.mark.parametrize("ratio", [2.0, 3.5, 5.0, 10.0, 0.0, -1.0])
def test_unsupported_cost_ratio_is_refused(ratio):
    if ratio > 0:  # confirm from the implementation that it really is unsupported
        levels = staffing.STAFFING_LEVELS
        assert min(abs(staffing.critical_ratio(ratio) - lv) for lv in levels) >= 1e-9
    with pytest.raises(ValueError):
        resolve_level(ratio)


def test_calibration_rows_cannot_be_explained(toy):
    predictions, _, builder = toy
    calibration, _ = staffing.validation_groups(predictions)
    row = calibration.iloc[0]
    with pytest.raises(KeyError, match="calibration half"):
        builder.build(row.hospital_pk, row.target_week)


def test_explainable_rows_are_the_evaluation_groups_only(toy):
    predictions, _, builder = toy
    calibration, evaluation = staffing.validation_groups(predictions)
    rows = builder.explainable_rows()
    assert len(rows) == sum(len(g) for g in evaluation.values())
    assert set(rows.evaluation_group) == {"train_hospitals_eval_half", "unseen_hospitals"}
    assert not set(calibration.hospital_pk) & set(rows.hospital_pk)


def test_test_period_rows_are_refused():
    predictions, features = _toy_data()
    predictions.loc[0, "period"] = "test"
    with pytest.raises(ValueError, match="validation only"):
        FactsBuilder(predictions, features)


def test_margins_are_learned_once_per_level(toy, monkeypatch):
    predictions, features, _ = toy
    builder = FactsBuilder(predictions, features)
    calls = []
    real = staffing.calibrate_mlp_level

    def counting(calibration, level):
        calls.append(level)
        return real(calibration, level)

    monkeypatch.setattr(facts_module.staffing, "calibrate_mlp_level", counting)
    rows = builder.explainable_rows().head(5)
    for row in rows.itertuples():
        builder.build(row.hospital_pk, row.target_week, cost_ratio=2.5)
    builder.build(rows.iloc[0].hospital_pk, rows.iloc[0].target_week, cost_ratio=9.0)
    assert len(calls) == 2  # once for 71.4%, once for 90%


@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.5, 3.0, 4.0, 9.0, 19.0])
def test_plan_follows_the_calibration_and_margin_functions_at_every_ratio(toy, ratio):
    """Diagnostic: at each ratio, the plan is exactly Vidhi's calibration + margin_plan.

    Replaces an earlier test that assumed a higher cost ratio can never lower the plan. That
    is NOT guaranteed by the staffing code, and the toy data showed it (2026-11-16, for review
    with Vidhi): one 10-bed toy hospital got 9.6 beds at 1x but 9.4 beds at 2.5x. Reason:
    calibrate_mlp_level() learns a separate conformal correction per size band AT EACH LEVEL,
    from that level's own quantile errors, so the corrected plans are not forced to rise with
    the level. The MLP quantiles themselves do rise. This test checks that facts.py follows the
    staffing code exactly, whatever it gives, and does not judge the staffing code itself.
    """
    predictions, _, builder = toy
    level = resolve_level(ratio)
    calibration, _ = staffing.validation_groups(predictions)
    margin = staffing.calibrate_mlp_level(calibration, level)
    for _, row in builder.explainable_rows().head(10).iterrows():
        facts = builder.build(row.hospital_pk, row.target_week, cost_ratio=ratio).facts
        quantile = row[staffing.level_column(level)]
        expected = staffing.margin_plan([quantile], [row.beds_lag1], margin)[0]
        assert facts["recommended_beds"] == round(float(expected), 1)
        assert facts["staffing_level_pct"] == round(100 * level, 1)


# ---------------------------------------------------------------------------------------
# Step 2: the deterministic template explanation.
# ---------------------------------------------------------------------------------------

# A hand-written facts dict (realistic values) so the template tests do not depend on the
# builder. Built from FACT_KEYS order so a renamed key fails here too.
SAMPLE_FACTS = {
    "hospital_pk": "220071",
    "state": "MA",
    "target_week": "2023-03-12",
    "origin_week": "2023-03-05",
    "last_week_beds": 205.0,
    "beds_two_weeks_ago": 198.4,
    "beds_four_weeks_ago": 190.2,
    "change_last_week": 6.6,
    "trend": "rising",
    "capacity_beds": 260,
    "occupancy_pct": 79,
    "holiday_week": False,
    "forecast_median_beds": 203.6,
    "forecast_low_beds": 191.2,
    "forecast_high_beds": 216.9,
    "forecast_range_pct": 80,
    "cost_ratio": 2.5,
    "staffing_level_pct": 71.4,
    "recommended_beds": 212.0,
    "simple_rule_beds": 214.8,
    "difference_vs_simple_rule_beds": -2.8,
    "recommended_nurses_on_duty": 42.4,
    "weekly_cost_of_difference_usd": 4450,
}


def _numbers_in(text: str) -> list[float]:
    """Every number in the text ($4,450 -> 4450, 71.4% -> 71.4, 2.5x -> 2.5)."""
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def _allowed(facts: dict) -> set[float]:
    """Fact values, their absolute values, and the small counting words (as in Step 3)."""
    values = {float(v) for v in facts.values() if isinstance(v, int | float)}
    return values | {abs(v) for v in values} | set(range(1, 11))


def test_sample_facts_match_the_builder_keys():
    assert tuple(SAMPLE_FACTS) == FACT_KEYS


def test_template_uses_only_fact_numbers():
    text = template_explanation(SAMPLE_FACTS)
    assert set(_numbers_in(text)) <= _allowed(SAMPLE_FACTS)


def test_template_has_four_sentences_and_covers_the_spec_points():
    text = template_explanation(SAMPLE_FACTS)
    assert len(re.findall(r"[.!?](?:\s|$)", text)) == 4
    for phrase in (
        "205 occupied beds",
        "trend is rising",
        "203.6 beds",
        "191.2 to 216.9",
        "80% range",
        "2.5x",
        "212 beds",
        "42.4 nurses",
        "71.4% of weeks",
        "intended coverage level, not a guarantee",
        "$4,450",
    ):
        assert phrase in text, phrase


def test_template_is_deterministic():
    assert template_explanation(SAMPLE_FACTS) == template_explanation(dict(SAMPLE_FACTS))


def test_negative_difference_reads_as_fewer_without_a_minus_sign():
    text = template_explanation(SAMPLE_FACTS)
    assert "2.8 beds fewer than the simple rule" in text
    assert "-2.8" not in text
    # The dollars show the scale of the difference only, never a promised saving.
    assert "2.8 beds for one week cost about $4,450" in text
    assert "not a guaranteed saving or loss" in text
    assert "less in regular staff cost" not in text


def test_positive_and_zero_difference_wording():
    more = template_explanation({**SAMPLE_FACTS, "difference_vs_simple_rule_beds": 3.1})
    assert "3.1 beds more than the simple rule" in more
    assert "3.1 beds for one week cost about" in more
    same = template_explanation({**SAMPLE_FACTS, "difference_vs_simple_rule_beds": 0.0})
    assert "same as the simple rule" in same and "$" not in same


def test_plan_position_relative_to_forecast():
    above = template_explanation(SAMPLE_FACTS)  # 212.0 > 203.6
    assert "above the forecast" in above
    below = template_explanation({**SAMPLE_FACTS, "recommended_beds": 200.0})
    assert "below the forecast" in below


def test_unknown_trend_and_holiday_wording():
    text = template_explanation({**SAMPLE_FACTS, "trend": "unknown", "holiday_week": True})
    assert "not yet clear" in text
    assert "holiday week" in text
    assert len(re.findall(r"[.!?](?:\s|$)", text)) == 4  # a clause, not a 5th sentence
    assert set(_numbers_in(text)) <= _allowed(SAMPLE_FACTS)


def test_template_on_builder_facts_uses_only_fact_numbers(toy):
    _, _, builder = toy
    for row in builder.explainable_rows().head(20).itertuples():
        result = builder.build(row.hospital_pk, row.target_week)
        text = template_explanation(result.facts)
        assert set(_numbers_in(text)) <= _allowed(result.facts)


# ---------------------------------------------------------------------------------------
# Step 3: the number check.
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("about $1,590 per bed-week", [1590.0]),
        ("cover demand in 71.4% of weeks", [71.4]),
        ("running short costs 2.5x as much", [2.5]),
        ("a change of -3.5 beds", [-3.5]),
        ("a change of −3.5 beds", [-3.5]),  # Unicode minus sign
        ("staff for 212 beds.", [212.0]),
        ("week of 2023-03-12", [2023.0, 3.0, 12.0]),  # hyphens in a date are not minus signs
        ("a 4-week trend", [4.0]),
        ("$12,345.5 and .5", [12345.5, 0.5]),
        ("191.2 to 216.9", [191.2, 216.9]),
        ("no numbers here", []),
    ],
)
def test_extract_numbers(text, values):
    assert [value for _, value in extract_numbers(text)] == values


def test_extract_keeps_the_number_as_written():
    assert extract_numbers("about $1,590 and 71.4%") == [("$1,590", 1590.0), ("71.4", 71.4)]


def test_template_passes_the_number_check():
    for facts in (
        SAMPLE_FACTS,
        {**SAMPLE_FACTS, "trend": "unknown", "holiday_week": True},
        {**SAMPLE_FACTS, "difference_vs_simple_rule_beds": 0.0},
    ):
        assert number_check(template_explanation(facts), facts) == (True, [])


def test_template_on_builder_facts_passes_the_number_check(toy):
    _, _, builder = toy
    for row in builder.explainable_rows().head(30).itertuples():
        for ratio in (1.0, 2.5, 9.0):
            facts = builder.build(row.hospital_pk, row.target_week, cost_ratio=ratio).facts
            assert number_check(template_explanation(facts), facts) == (True, [])


def test_correct_llm_style_sentence_passes():
    text = (
        "Hospital 220071 had 205 beds last week, up 6.6 from 198.4, and the trend is rising. "
        "Next week's forecast is 203.6 beds (likely 191.2 to 216.9, an 80% range). Because a "
        "shortage costs 2.5x an idle bed, plan for 212 beds, about 42.4 nurses, aiming to cover "
        "71.4% of weeks; that is 2.8 beds fewer than the simple rule's 214.8, about $4,450 at "
        "the regular wage, for the week of March 12, 2023."
    )
    assert number_check(text, SAMPLE_FACTS) == (True, [])


def test_invented_number_fails():
    passed, offending = number_check("Staff for 250 beds next week.", SAMPLE_FACTS)
    assert not passed
    assert offending == ["250"]


def test_fabricated_recommendation_fails():
    text = template_explanation(SAMPLE_FACTS).replace("212 beds", "215.5 beds")
    passed, offending = number_check(text, SAMPLE_FACTS)
    assert not passed
    assert offending == ["215.5"]


def test_tolerance_is_0_05_for_beds():
    assert number_check("203.65 beds", SAMPLE_FACTS)[0]  # 0.05 from 203.6
    assert not number_check("203.7 beds", SAMPLE_FACTS)[0]  # 0.1 from 203.6
    assert number_check("about 204 beds", SAMPLE_FACTS)[0]  # whole-number rounding of 203.6


def test_tolerance_is_10_for_dollars():
    assert number_check("about $4,460", SAMPLE_FACTS)[0]  # $10 from $4,450
    assert not number_check("about $4,470", SAMPLE_FACTS)[0]  # $20 away


def test_absolute_value_allowed_but_sign_flip_rejected():
    assert number_check("2.8 beds fewer", SAMPLE_FACTS)[0]  # |-2.8|
    assert number_check("a difference of -2.8 beds", SAMPLE_FACTS)[0]  # the fact itself
    assert number_check("-212 beds", SAMPLE_FACTS) == (False, ["-212"])  # 212 is positive


def test_dates_and_counting_numbers_allowed_but_not_other_small_numbers():
    assert number_check("the week of March 12, 2023, in 3 weeks, 1 in 10", SAMPLE_FACTS)[0]
    assert number_check("origin week March 5", SAMPLE_FACTS)[0]
    assert number_check("about 11 extra beds", SAMPLE_FACTS) == (False, ["11"])


def test_true_false_facts_are_not_numbers():
    facts = {"holiday_week": True, "target_week": "2023-03-12"}
    # 1 passes only as a counting number, never because holiday_week is True; 0 never passes.
    assert number_check("0 beds", facts) == (False, ["0"])


def test_offending_numbers_listed_once_in_order():
    passed, offending = number_check("250 beds, $9,999, then 250 again", SAMPLE_FACTS)
    assert (passed, offending) == (False, ["250", "$9,999"])


# ---------------------------------------------------------------------------------------
# Step 4: the client (replay and live), with no network. Live mode talks to a FAKE
# `anthropic` module put in sys.modules, so the real package and an API key are not needed.
# ---------------------------------------------------------------------------------------


def _log_line(system, user, text, stop_reason="end_turn", **extra):
    return {
        "key": request_key(system, user),
        "model": LLM_MODEL,
        "system": system,
        "user": user,
        "response_text": text,
        "stop_reason": stop_reason,
        **extra,
    }


def _write_log(path, lines):
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_request_key_is_sha256_of_the_spec_fields():
    payload = {"model": LLM_MODEL, "system": "S", "user": "U", "effort": "low"}
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert request_key("S", "U") == expected
    assert request_key("S", "U2") != expected
    assert request_key("S2", "U") != expected
    assert request_key("S", "U", model="other") != expected
    assert request_key("S", "U", effort="high") != expected


def test_mode_defaults_to_replay(monkeypatch, tmp_path):
    monkeypatch.delenv("SMARTOPS_LLM_MODE", raising=False)
    assert LLMClient(log_path=tmp_path / "c.jsonl").mode == "replay"
    monkeypatch.setenv("SMARTOPS_LLM_MODE", "LIVE")
    assert LLMClient(log_path=tmp_path / "c.jsonl").mode == "live"
    monkeypatch.setenv("SMARTOPS_LLM_MODE", "offline")
    with pytest.raises(ValueError, match="SMARTOPS_LLM_MODE"):
        LLMClient(log_path=tmp_path / "c.jsonl")


def test_replay_hit_returns_the_logged_text(tmp_path):
    log = tmp_path / "calls.jsonl"
    _write_log(log, [_log_line("S", "U", "Hello.")])
    response = LLMClient("replay", log).complete("S", "U")
    assert response.text == "Hello."
    assert response.stop_reason == "end_turn"
    assert response.key == request_key("S", "U")


def test_replay_miss_raises_a_clear_error(tmp_path):
    log = tmp_path / "calls.jsonl"
    _write_log(log, [_log_line("S", "U", "Hello.")])
    with pytest.raises(ReplayMissError, match="SMARTOPS_LLM_MODE=live"):
        LLMClient("replay", log).complete("S", "different question")
    with pytest.raises(ReplayMissError):  # no log file at all
        LLMClient("replay", tmp_path / "missing.jsonl").complete("S", "U")


def test_replay_repeats_a_live_sequence_in_order(tmp_path):
    log = tmp_path / "calls.jsonl"
    _write_log(log, [_log_line("S", "U", "first", "refusal"), _log_line("S", "U", "second")])
    client = LLMClient("replay", log)
    assert client.complete("S", "U").stop_reason == "refusal"
    assert client.complete("S", "U").text == "second"
    assert client.complete("S", "U").text == "second"  # then the last answer repeats


def test_replay_reproduces_a_logged_api_error(tmp_path):
    log = tmp_path / "calls.jsonl"
    _write_log(log, [_log_line("S", "U", None, None, error="rate limited", transient=True)])
    with pytest.raises(LLMCallError, match="rate limited") as info:
        LLMClient("replay", log).complete("S", "U")
    assert info.value.transient


class _FakeAPIStatusError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.message, self.status_code = message, status_code


class _FakeRateLimitError(_FakeAPIStatusError):
    def __init__(self, message):
        super().__init__(message, 429)


class _FakeConnectionError(Exception):
    pass


def _block(kind, text=""):
    return types.SimpleNamespace(type=kind, text=text, thinking="")


class _FakeSDK:
    """Stands in for anthropic.Anthropic(): records kwargs, returns a canned response."""

    def __init__(self, outcome):
        self.calls = []
        self.outcome = outcome
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _fake_response(stop_reason="end_turn", blocks=None):
    if blocks is None:
        blocks = [_block("thinking"), _block("text", "Plan for 212 beds. "), _block("text", "Ok.")]
    return types.SimpleNamespace(
        stop_reason=stop_reason,
        content=blocks,
        usage=types.SimpleNamespace(input_tokens=321, output_tokens=45),
        model=LLM_MODEL,
        _request_id="req_test",
    )


@pytest.fixture
def fake_anthropic(monkeypatch):
    module = types.ModuleType("anthropic")
    module.APIStatusError = _FakeAPIStatusError
    module.RateLimitError = _FakeRateLimitError
    module.APIConnectionError = _FakeConnectionError
    module.Anthropic = lambda: pytest.fail("tests must inject the SDK client")
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return module


def test_live_call_sends_the_spec_request_and_logs_it(tmp_path, fake_anthropic):
    log = tmp_path / "llm" / "calls.jsonl"
    sdk = _FakeSDK(_fake_response())
    response = LLMClient("live", log, sdk_client=sdk).complete("SYS", "USER")

    kwargs = sdk.calls[0]
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["max_tokens"] == 2000
    assert kwargs["system"] == "SYS"
    assert kwargs["messages"] == [{"role": "user", "content": "USER"}]
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
    assert kwargs["fallbacks"] == "default"
    assert "thinking" not in kwargs  # thinking can't be disabled on Opus 5.5; never sent

    assert response.text == "Plan for 212 beds. Ok."  # text blocks only, no thinking block
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    for name in ("key", "model", "system", "user", "response_text", "stop_reason"):
        assert name in entry, name
    for name in ("usage", "request_id", "timestamp"):
        assert name in entry, name
    assert entry["key"] == request_key("SYS", "USER")
    assert entry["usage"] == {"input_tokens": 321, "output_tokens": 45}
    assert entry["request_id"] == "req_test"
    assert "api_key" not in json.dumps(entry).lower()
    # Course zip rule: each logged call records the provider and the raw response as well.
    assert entry["provider"] == "anthropic"
    assert "raw_response" in entry  # None for this test fake; the SDK's full dict when live


def test_raw_response_uses_the_sdk_dict_when_available():
    from smartops.llm.client import _raw

    class WithDict:
        def to_dict(self):
            return {"id": "msg_1", "content": []}

    assert _raw(WithDict()) == {"id": "msg_1", "content": []}
    assert _raw(object()) is None


def test_live_logs_every_call_and_replay_reads_them_back(tmp_path, fake_anthropic):
    log = tmp_path / "calls.jsonl"
    live = LLMClient("live", log, sdk_client=_FakeSDK(_fake_response()))
    live.complete("S", "U")
    live.complete("S", "U")  # same key again: still appended, so retries are visible
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    assert LLMClient("replay", log).complete("S", "U").text == "Plan for 212 beds. Ok."


def test_live_refusal_is_returned_not_raised(tmp_path, fake_anthropic):
    sdk = _FakeSDK(_fake_response(stop_reason="refusal"))
    response = LLMClient("live", tmp_path / "c.jsonl", sdk_client=sdk).complete("S", "U")
    assert response.stop_reason == "refusal"


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (_FakeRateLimitError("slow down"), True),
        (_FakeAPIStatusError("overloaded", 529), True),
        (_FakeAPIStatusError("bad parameter", 400), False),
        (_FakeAPIStatusError("bad key", 401), False),
        (_FakeConnectionError("no network"), True),
    ],
)
def test_live_api_errors_are_classified_and_logged(tmp_path, fake_anthropic, error, transient):
    log = tmp_path / "calls.jsonl"
    with pytest.raises(LLMCallError) as info:
        LLMClient("live", log, sdk_client=_FakeSDK(error)).complete("S", "U")
    assert info.value.transient is transient
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["error"]
    assert entry["transient"] is transient
    with pytest.raises(LLMCallError):  # replay reproduces the failure
        LLMClient("replay", log).complete("S", "U")


# ---------------------------------------------------------------------------------------
# Step 5: explain() with a fake client: prompt, number check, retry once, template fallback.
# ---------------------------------------------------------------------------------------

GOOD = (
    "The forecast for next week is 203.6 beds, likely between 191.2 and 216.9. The recent "
    "trend is rising, from 198.4 to 205 beds. Because running short costs 2.5x as much as an "
    "idle bed, the plan is 212 beds, aiming to cover demand in 71.4% of weeks. That is about "
    "42.4 nurses on duty, a planning recommendation rather than a guarantee."
)
BAD = GOOD.replace("212 beds", "250 beds")


class _ScriptedClient:
    """Fake LLMClient: returns scripted answers in order and records every prompt."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append((system, user))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        text, stop_reason = answer if isinstance(answer, tuple) else (answer, "end_turn")
        return LLMResponse(text=text, stop_reason=stop_reason, key=request_key(system, user))


def test_user_prompt_is_sorted_facts_json_only():
    prompt = build_user_prompt(SAMPLE_FACTS)
    assert prompt.startswith("FACTS:\n")
    assert json.loads(prompt.removeprefix("FACTS:\n")) == SAMPLE_FACTS
    reordered = dict(reversed(list(SAMPLE_FACTS.items())))
    assert prompt == build_user_prompt(reordered)  # sorted keys: order never changes the key


@pytest.mark.parametrize("leak", ["actual_beds", "y", "outcome"])
def test_the_actual_outcome_can_never_reach_the_prompt(leak):
    client = _ScriptedClient(GOOD)
    with pytest.raises(ValueError, match="must not reach the LLM"):
        explain({**SAMPLE_FACTS, leak: 207.0}, client)
    assert client.prompts == []  # refused before any call


def test_system_prompt_states_the_rules():
    rules = (
        "3 to 5 sentences",
        "digits",
        "Use only numbers that appear in FACTS",
        "not a guarantee",
        "no clinical claims",
        "intended coverage level",
        "never call it a saving",
    )
    for rule in rules:
        assert rule in SYSTEM_PROMPT, rule
    assert "actual" not in SYSTEM_PROMPT.lower()


def test_pass_on_first_try():
    client = _ScriptedClient(GOOD)
    result = explain(SAMPLE_FACTS, client)
    assert result == Explanation(GOOD, "llm", 1, [])
    assert client.prompts == [(SYSTEM_PROMPT, build_user_prompt(SAMPLE_FACTS))]


def test_retry_with_feedback_then_pass():
    client = _ScriptedClient(BAD, GOOD)
    result = explain(SAMPLE_FACTS, client)
    assert (result.source, result.attempts, result.offending_first_try) == ("llm_retry", 2, ["250"])
    assert result.text == GOOD
    second_user = client.prompts[1][1]
    assert second_user == retry_prompt(build_user_prompt(SAMPLE_FACTS), ("250",))
    assert second_user.endswith(
        "Your previous answer used numbers not in FACTS: [250]. Rewrite using only FACTS numbers."
    )


def test_two_failures_fall_back_to_the_template():
    result = explain(SAMPLE_FACTS, _ScriptedClient(BAD, BAD.replace("250", "299")))
    assert result.source == "template_fallback"
    assert result.text == template_explanation(SAMPLE_FACTS)
    assert (result.attempts, result.offending_first_try, result.error) == (2, ["250"], None)
    assert number_check(result.text, SAMPLE_FACTS) == (True, [])


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_refusal_or_cutoff_retries_the_original_prompt(stop_reason):
    client = _ScriptedClient(("", stop_reason), GOOD)
    result = explain(SAMPLE_FACTS, client)
    assert (result.source, result.attempts, result.offending_first_try) == ("llm_retry", 2, [])
    assert client.prompts[0] == client.prompts[1]  # nothing to feed back: same prompt


def test_cutoff_text_is_not_used_even_if_numbers_pass():
    client = _ScriptedClient((GOOD, "max_tokens"), ("", "refusal"))
    assert explain(SAMPLE_FACTS, client).source == "template_fallback"


def test_empty_answer_counts_as_a_failure():
    assert explain(SAMPLE_FACTS, _ScriptedClient("   ", GOOD)).source == "llm_retry"


def test_transient_api_error_falls_back_with_the_error_recorded():
    client = _ScriptedClient(LLMCallError("rate limited", transient=True))
    result = explain(SAMPLE_FACTS, client)
    assert (result.source, result.attempts) == ("template_fallback", 1)
    assert result.error == "rate limited"
    assert len(client.prompts) == 1  # no retry after an outage the SDK already retried


def test_transient_error_on_the_retry_falls_back():
    client = _ScriptedClient(BAD, LLMCallError("overloaded", transient=True))
    result = explain(SAMPLE_FACTS, client)
    assert (result.source, result.attempts) == ("template_fallback", 2)
    assert (result.offending_first_try, result.error) == (["250"], "overloaded")


def test_configuration_errors_are_raised_not_hidden():
    with pytest.raises(LLMCallError, match="bad parameter"):
        explain(SAMPLE_FACTS, _ScriptedClient(LLMCallError("bad parameter", transient=False)))


def test_replay_miss_is_raised_not_hidden(tmp_path):
    with pytest.raises(ReplayMissError):
        explain(SAMPLE_FACTS, LLMClient("replay", tmp_path / "empty.jsonl"))


def test_end_to_end_live_then_replay_gives_the_same_explanation(tmp_path, fake_anthropic):
    log = tmp_path / "calls.jsonl"
    sdk = _FakeSDK(_fake_response(blocks=[_block("text", GOOD)]))
    live = explain(SAMPLE_FACTS, LLMClient("live", log, sdk_client=sdk))
    replayed = explain(SAMPLE_FACTS, LLMClient("replay", log))
    assert live == replayed == Explanation(GOOD, "llm", 1, [])


# ---------------------------------------------------------------------------------------
# Step 6: CLI wiring (parser only; the commands themselves need data or a log).
# ---------------------------------------------------------------------------------------


def test_cli_explain_and_llm_eval_parse():
    from smartops.cli import _explain, _llm_eval, build_parser

    args = build_parser().parse_args(
        ["explain", "--hospital", "220071", "--week", "2023-03-12", "--ratio", "9"]
    )
    assert (args.func, args.hospital, args.week, args.ratio) == (
        _explain,
        "220071",
        "2023-03-12",
        9.0,
    )
    assert build_parser().parse_args(["explain", "--hospital", "1", "--week", "x"]).ratio == 2.5
    args = build_parser().parse_args(["llm-eval"])
    assert (args.func, args.prepare, args.allow_unlabelled, args.force) == (
        _llm_eval,
        False,
        False,
        False,
    )
    assert build_parser().parse_args(["llm-eval", "--prepare", "--force"]).prepare


# ---------------------------------------------------------------------------------------
# Step 7a: case selection and frozen files (toy builder; needs pandas).
# ---------------------------------------------------------------------------------------


def test_select_cases_is_deterministic_and_uses_only_evaluation_rows(toy):
    predictions, _, builder = toy
    rows = builder.explainable_rows()
    first = evaluate.select_cases(rows, n_cases=20)
    again = evaluate.select_cases(rows.sample(frac=1, random_state=7), n_cases=20)
    assert first.equals(again)  # same seed, any input order -> same cases
    assert list(first.columns) == list(evaluate.CASE_COLUMNS)
    assert list(first.case_id) == [f"C{i:02d}" for i in range(1, 21)]
    assert first.hospital_pk.is_unique  # 20 different hospitals
    calibration, _ = staffing.validation_groups(predictions)
    assert not set(first.hospital_pk) & set(calibration.hospital_pk)
    assert set(first.evaluation_group) <= set(evaluate.GROUPS)
    assert "unknown" not in set(first.trend)
    counts = first.evaluation_group.value_counts()
    assert counts.max() - counts.min() <= 2  # both groups represented about equally


def test_select_cases_covers_strata_before_doubling_up(toy):
    _, _, builder = toy
    rows = evaluate.add_strata(builder.explainable_rows())
    n_strata = rows.loc[rows.trend.ne("unknown"), "stratum"].nunique()
    cases = evaluate.select_cases(builder.explainable_rows(), n_cases=n_strata)
    # Rarest strata first: every stratum gets one case before any gets a second.
    assert cases.stratum.nunique() == n_strata
    assert cases.attrs["uncovered_strata"] == []


def test_select_cases_never_looks_at_the_outcome(toy):
    _, _, builder = toy
    rows = builder.explainable_rows()
    shuffled_y = rows.assign(y=rows.y.sample(frac=1, random_state=1).to_numpy())
    pd.testing.assert_frame_equal(
        evaluate.select_cases(rows, n_cases=15), evaluate.select_cases(shuffled_y, n_cases=15)
    )


@pytest.mark.parametrize(
    ("beds", "band"),
    [(10, "small"), (50, "small"), (50.1, "medium"), (200, "medium"), (201, "large")],
)
def test_size_bands(beds, band):
    assert evaluate.size_band(beds) == band


def test_prepare_writes_frozen_files_and_a_blank_label_template(toy, tmp_path):
    _, _, builder = toy
    info = evaluate.prepare(builder, tmp_path, n_cases=12)
    assert info["n_cases"] == 12

    cases = evaluate._read_csv(tmp_path / "cases.csv")
    lines = (tmp_path / "facts.jsonl").read_text(encoding="utf-8").splitlines()
    frozen = [json.loads(line) for line in lines]
    assert [f["case_id"] for f in frozen] == [c["case_id"] for c in cases]
    for entry, case in zip(frozen, cases, strict=True):
        assert tuple(entry["facts"]) == FACT_KEYS  # facts only, never the outcome
        assert entry["facts"]["hospital_pk"] == case["hospital_pk"]
        assert entry["facts"]["cost_ratio"] == 2.5

    labels = evaluate._read_csv(tmp_path / "labels.csv")
    assert [row["case_id"] for row in labels] == [c["case_id"] for c in cases]
    assert all(not row[c] for row in labels for c in evaluate.LABEL_COLUMNS[1:])  # blank

    with pytest.raises(FileExistsError):  # frozen: no silent re-selection
        evaluate.prepare(builder, tmp_path, n_cases=12)
    (tmp_path / "labels.csv").write_text("human work", encoding="utf-8")
    evaluate.prepare(builder, tmp_path, force=True, n_cases=12)
    assert (tmp_path / "labels.csv").read_text(encoding="utf-8") == "human work"  # never touched


# ---------------------------------------------------------------------------------------
# Step 7 run stage: frozen files + fake client (no pandas, no data, no network).
# ---------------------------------------------------------------------------------------


def _frozen_eval(tmp_path, n=3, labelled=True):
    """Write cases.csv / facts.jsonl / labels.csv by hand for n copies of SAMPLE_FACTS."""
    ids = [f"C{i:02d}" for i in range(1, n + 1)]
    with (tmp_path / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=evaluate.CASE_COLUMNS)
        writer.writeheader()
        for case_id in ids:
            writer.writerow(
                {
                    "case_id": case_id,
                    "hospital_pk": SAMPLE_FACTS["hospital_pk"],
                    "target_week": SAMPLE_FACTS["target_week"],
                    "evaluation_group": "unseen_hospitals",
                    "size_band": "large",
                    "forecast_direction": "down",
                    "trend": "rising",
                    "stratum": "large/down/rising",
                    "cost_ratio": 2.5,
                }
            )
    (tmp_path / "facts.jsonl").write_text(
        "".join(json.dumps({"case_id": c, "facts": SAMPLE_FACTS}) + "\n" for c in ids),
        encoding="utf-8",
    )
    with (tmp_path / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=evaluate.LABEL_COLUMNS)
        writer.writeheader()
        for case_id in ids:
            filled = {
                "expected_direction": "down",
                "main_driver": "rising trend",
                "plan_vs_last_week": "above",
                "labeler": "A; B",
            }
            writer.writerow({"case_id": case_id, **(filled if labelled else {})})
    return ids


DOWN_TEXT = GOOD.replace(
    "The forecast for next week is 203.6 beds,",
    "The forecast for next week is 203.6 beds, slightly lower than last week,",
)


def test_run_refuses_until_labels_are_complete(tmp_path):
    _frozen_eval(tmp_path, labelled=False)
    client = _ScriptedClient()
    with pytest.raises(RuntimeError, match="BEFORE looking at any explanation"):
        evaluate.run_eval(client, tmp_path)
    assert client.prompts == []  # no explanation was generated, so none could be seen
    assert not (tmp_path / "results.csv").exists()


def test_run_scores_cases_and_leaves_human_columns_blank(tmp_path):
    _frozen_eval(tmp_path, n=3)
    client = _ScriptedClient(DOWN_TEXT, BAD, DOWN_TEXT, BAD, BAD)
    summary = evaluate.run_eval(client, tmp_path)
    assert summary["cases"] == 3
    assert (summary["source_llm"], summary["source_llm_retry"]) == (1, 1)
    assert summary["source_template_fallback"] == 1
    assert summary["number_check_pass_first_try"] == 1
    assert summary["number_check_pass_final"] == 2
    assert summary["direction_auto_correct"] == 2  # the template states no direction

    rows = evaluate._read_csv(tmp_path / "results.csv")
    assert list(rows[0]) == list(evaluate.RESULT_COLUMNS)
    assert [r["source"] for r in rows] == ["llm", "llm_retry", "template_fallback"]
    assert rows[1]["offending_first_try"] == "250"
    assert all(not r[c] for r in rows for c in evaluate.HUMAN_COLUMNS)
    assert all(r["template_explanation"] == template_explanation(SAMPLE_FACTS) for r in rows)
    assert rows[2]["explanation"] == rows[2]["template_explanation"]


def test_run_never_overwrites_human_scores(tmp_path):
    _frozen_eval(tmp_path, n=1)
    evaluate.run_eval(_ScriptedClient(DOWN_TEXT), tmp_path)
    path = tmp_path / "results.csv"
    rows = evaluate._read_csv(path)
    rows[0]["clarity_llm"] = "3"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=evaluate.RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(FileExistsError, match="human scores"):
        evaluate.run_eval(_ScriptedClient(DOWN_TEXT), tmp_path)
    evaluate.run_eval(_ScriptedClient(DOWN_TEXT), tmp_path, force=True)


def test_run_dry_run_without_labels_reports_it(tmp_path):
    _frozen_eval(tmp_path, n=1, labelled=False)
    summary = evaluate.run_eval(_ScriptedClient(DOWN_TEXT), tmp_path, allow_unlabelled=True)
    assert summary["direction_auto_correct"] == "labels incomplete"


def test_run_in_replay_mode_without_a_log_raises_clearly(tmp_path):
    _frozen_eval(tmp_path, n=1)
    with pytest.raises(ReplayMissError):
        evaluate.run_eval(LLMClient("replay", tmp_path / "calls.jsonl"), tmp_path)


def test_frozen_files_must_agree(tmp_path):
    _frozen_eval(tmp_path, n=2)
    (tmp_path / "facts.jsonl").write_text(
        json.dumps({"case_id": "C01", "facts": SAMPLE_FACTS}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="different case ids"):
        evaluate.read_frozen(tmp_path)


def test_label_problems_flags_blank_and_invalid_values():
    rows = [
        {
            "case_id": "C01",
            "expected_direction": "up",
            "main_driver": "stable",
            "plan_vs_last_week": "above",
        },
        {
            "case_id": "C02",
            "expected_direction": "sideways",
            "main_driver": "",
            "plan_vs_last_week": "Below",
        },
    ]
    problems = evaluate.label_problems(rows)
    assert problems == [
        "C02: expected_direction='sideways' not in ['down', 'flat', 'up']",
        "C02: main_driver is blank",
    ]


@pytest.mark.parametrize(
    ("text", "direction"),
    [
        ("The forecast is 203.6 beds, lower than last week.", "down"),
        ("Next week the forecast rises to 212 beds.", "up"),
        ("The forecast falls to 198 beds.", "down"),
        ("The forecast shows an increase to 212 beds.", "up"),
        ("The forecast is stable at 205 beds.", "flat"),
        ("The trend is rising. The forecast is 203.6 beds, below last week.", "down"),
        ("The forecast is 203.6 beds, with the plan above it but demand lower.", "unclear"),
        ("No mention of the prediction at all.", "unclear"),
    ],
)
def test_detect_direction(text, direction):
    assert evaluate.detect_direction(text) == direction


def test_human_summary_counts_yes_and_averages_clarity(tmp_path):
    # Step 7d tally: yes/no columns counted, clarity averaged, blanks reported as missing.
    import csv

    from smartops.llm.evaluate import RESULT_COLUMNS, human_summary

    rows = [
        {
            "direction_confirmed": "y",
            "driver_correct": "y",
            "unsupported_claim": "n",
            "clarity_llm": "3",
            "clarity_template": "2",
        },
        {
            "direction_confirmed": "n",
            "driver_correct": "",
            "unsupported_claim": "n",
            "clarity_llm": "2",
            "clarity_template": "2",
        },
    ]
    with (tmp_path / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in RESULT_COLUMNS} for row in rows)
    summary = human_summary(tmp_path)
    assert summary["direction_confirmed_yes"] == 1
    assert summary["driver_correct_missing"] == 1
    assert summary["unsupported_claim_yes"] == 0
    assert summary["clarity_llm_mean"] == 2.5
    assert summary["clarity_template_mean"] == 2.0


def test_dotenv_loader_reads_env_file(tmp_path, monkeypatch):
    # The loader must pick up KEY=VALUE lines (with optional quotes and comments) without
    # overwriting an existing env var — same behaviour as python-dotenv's defaults.
    from smartops.llm.client import _load_dotenv

    env = tmp_path / ".env"
    env.write_text(
        "# a comment\n"
        'ANTHROPIC_API_KEY="sk-ant-from-file"\n'
        "SMARTOPS_LLM_MODE=live\n"
        "ALREADY_SET=from_file\n"
    )
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SMARTOPS_LLM_MODE", raising=False)
    monkeypatch.setenv("ALREADY_SET", "from_environment")
    _load_dotenv(env)
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-from-file"
    assert os.environ["SMARTOPS_LLM_MODE"] == "live"
    # Existing env var wins; `.env` never overwrites a value the shell already set.
    assert os.environ["ALREADY_SET"] == "from_environment"
