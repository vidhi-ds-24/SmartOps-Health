"""Step 3 of the LLM interface: reject any explanation that contains a number not in the facts.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code).
Original work for SmartOps-Health.

Why this exists
---------------
LLMs can produce numbers that sound right but are made up ("staff for 250 beds"). Our design
rule is that code computes and the LLM only explains, and this file enforces it: every number
in the text must match a value in the facts dict, or the whole explanation is rejected (Step 5
then retries once and, failing that, uses the template).

How it works
------------
1. EXTRACT every number in the text with one regular expression. It understands "$1,590"
   (currency and thousands commas), "71.4%" (percent), "2.5x" (ratio), "-3.5" (negative), and
   "212". The symbols are not part of the value: "$1,590" is 1590, "71.4%" is 71.4.
2. BUILD THE ALLOWED VALUES from the facts:
   - every numeric fact, plus its whole-number rounding and its 1-decimal form;
   - its absolute value, because the template and the LLM write a negative difference as
     "2.8 beds fewer" rather than "-2.8 beds fewer";
   - numeric identifiers in the facts (the hospital ID is a string of digits);
   - the year, month and day of target_week and origin_week;
   - the counting numbers 1 to 10 ("in 4 weeks", "1 nurse per 5 patients").
3. COMPARE with a tolerance: 0.05 for everything, except 10 for the dollar figure
   (weekly_cost_of_difference_usd is itself rounded to the nearest $10).

What it deliberately does NOT do
--------------------------------
- It does not accept a value just because it is "close" in a loose sense: 203.7 is rejected
  when the fact is 203.6 (0.1 > 0.05), and a sign flip (-212 when the fact is 212) is
  rejected, because a negative value is accepted only as the absolute value of a negative fact.
- True/False facts (holiday_week) are not numbers and add nothing to the allowed set.
- Known limit: numbers spelled out in words ("eighty percent") are not extracted. The system
  prompt (Step 5) tells the LLM to write numbers as digits, and the human labels (Step 7)
  record any unsupported claim.
"""

from __future__ import annotations

import re

DEFAULT_TOLERANCE = 0.05
# The dollar fact is rounded to the nearest $10, so a text value within $10 is the same number.
TOLERANCES = {"weekly_cost_of_difference_usd": 10.0}
COUNTING_NUMBERS = range(1, 11)
DATE_FACTS = ("target_week", "origin_week")

# One number, as written in prose. Read it in parts:
#   (?:(?<![\w.,])(?P<sign>[-−]))?  an optional minus sign (ASCII or Unicode), but only when it
#                                   is not glued to a word or a number, so the hyphens in
#                                   "2023-03-12" or "4-week" are not read as minus signs;
#   (?<![\d.,])                     never start in the middle of a number ("1,590" is not "590");
#   \$?                             an optional dollar sign;
#   (?P<num>...)                    digits with thousands commas (1,590 / 12,345.5), or plain
#                                   digits with an optional decimal part (212 / 71.4), or a
#                                   bare decimal (.5).
# A trailing "%" or "x" is simply left unmatched, so "71.4%" and "2.5x" give 71.4 and 2.5.
NUMBER_PATTERN = re.compile(
    r"(?:(?<![\w.,])(?P<sign>[-−]))?"
    r"(?<![\d.,])\$?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
)


def extract_numbers(text: str) -> list[tuple[str, float]]:
    """Every number in `text`, as (exactly as written, value). '$1,590' -> ('$1,590', 1590.0)."""
    found = []
    for match in NUMBER_PATTERN.finditer(text):
        value = float(match.group("num").replace(",", ""))
        if match.group("sign"):
            value = -value
        found.append((match.group(0), value))
    return found


def _is_number(value) -> bool:
    # bool is a subclass of int in Python; holiday_week=True must not become the number 1.
    return isinstance(value, int | float) and not isinstance(value, bool)


def allowed_values(facts: dict) -> list[tuple[float, float]]:
    """All (value, tolerance) pairs a number in the text may match. See the module docstring."""
    allowed: list[tuple[float, float]] = []
    for key, value in facts.items():
        tolerance = TOLERANCES.get(key, DEFAULT_TOLERANCE)
        if _is_number(value):
            value = float(value)
            for form in (value, round(value), round(value, 1)):
                allowed.append((float(form), tolerance))
                allowed.append((abs(float(form)), tolerance))  # "2.8 beds fewer"
        elif isinstance(value, str) and re.fullmatch(r"\d+(?:\.\d+)?", value):
            allowed.append((float(value), DEFAULT_TOLERANCE))  # numeric identifier
    for key in DATE_FACTS:
        if facts.get(key):
            year, month, day = (int(part) for part in str(facts[key]).split("-"))
            allowed += [(float(year), 0.0), (float(month), 0.0), (float(day), 0.0)]
    allowed += [(float(n), 0.0) for n in COUNTING_NUMBERS]
    return allowed


def number_check(text: str, facts: dict) -> tuple[bool, list[str]]:
    """Check that every number in `text` is supported by `facts`.

    Returns:
        (True, []) if every number matches an allowed value within its tolerance;
        (False, offending) otherwise, where `offending` lists each unsupported number once,
        exactly as written in the text (e.g. ["250", "$9,999"]), in order of appearance. That
        list is fed back to the LLM in the retry prompt (Step 5).
    """
    allowed = allowed_values(facts)
    offending: list[str] = []
    for written, value in extract_numbers(text):
        # The 1e-9 absorbs floating-point noise (203.65 - 203.6 is 0.0500000000000114).
        supported = any(abs(value - ok) <= tol + 1e-9 for ok, tol in allowed)
        if not supported and written not in offending:
            offending.append(written)
    return (not offending, offending)
