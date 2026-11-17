"""Step 5 of the LLM interface: ask the LLM, check its numbers, retry once, else use the template.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code). Original work for SmartOps-Health.

The flow (spec section 4, Step 5)
---------------------------------
1. Build the prompt: a FIXED system prompt + "FACTS:" and the facts dict as JSON (sorted keys).
   Fixed text matters: the replay key (client.py) is a hash of the prompts, so any change to
   the wording would make every logged call unreplayable.
2. Call the LLM, then run number_check() on the answer.
3. If it fails, call ONCE more: the original prompt plus "Your previous answer used numbers not
   in FACTS: [...]. Rewrite using only FACTS numbers."
4. If that fails too, return template_explanation(facts): correct by construction.

What counts as a failed attempt
-------------------------------
- unsupported numbers (number_check fails);
- stop_reason "refusal" (the whole fallback chain declined) or "max_tokens" (cut off);
- an empty answer.
After a refusal or a cut-off there are no numbers to feed back, so the retry resends the
original prompt.

API errors
----------
- Transient (rate limit, 5xx, network; the SDK already retried twice): go straight to the
  template, and record the error in Explanation.error. The coordinator still gets an answer.
- Not transient (bad request, bad key, unknown model): raise. That is a setup bug and must be
  seen, not hidden behind template text.
- ReplayMissError (replay mode, call not in llm/calls.jsonl): raise, never a silent template.

Safety rule: the prompt may contain ONLY the keys in schema.FACT_KEYS. A dict with any other
key (for example `actual_beds` or `y`, the real outcome) is refused before anything is sent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from smartops.llm.client import LLMCallError
from smartops.llm.numbers import number_check
from smartops.llm.schema import FACT_KEYS
from smartops.llm.template import template_explanation

# Fixed text. Changing even one character changes every replay key (see module docstring).
SYSTEM_PROMPT = """\
You explain one hospital staffing recommendation to a nurse-staffing coordinator. The reader is \
not a data scientist.

Write 3 to 5 sentences of plain language, as one paragraph, with no headings, lists or \
markdown.

Numbers:
- Use only numbers that appear in FACTS, copied exactly as given. Never calculate, round, \
convert or invent a new number or percentage.
- Write every number as digits, never in words.
- A negative difference may be written without its minus sign together with the word "fewer".

Cover these four points:
1. The forecast for next week and its uncertainty range.
2. The recent trend that drove it.
3. Why the plan sits where it does relative to the forecast at this cost ratio: running short \
costs cost_ratio times as much as an idle bed, so the plan aims to cover demand in \
staffing_level_pct percent of weeks. That is the intended coverage level, not a promise.
4. What the plan means in nurses on duty.

You may also compare the plan with the simple rule (last week's census plus a margin). The \
dollar figure is only the regular-wage cost of that difference for one week; never call it a \
saving or a loss.

Say that this is a planning recommendation, not a guarantee. Make no clinical claims and do \
not mention anything that is not in FACTS."""

RETRY_TEMPLATE = (
    "Your previous answer used numbers not in FACTS: [{numbers}]. Rewrite using only FACTS numbers."
)


@dataclass(frozen=True)
class Explanation:
    """The result shown to the coordinator, plus what the evaluation needs to score it.

    text:                the explanation (LLM text, or the template on fallback)
    source:              "llm" (passed first try), "llm_retry" (passed on the retry) or
                         "template_fallback"
    attempts:            how many LLM calls were made (0, 1 or 2)
    offending_first_try: unsupported numbers in the first answer ([] if it passed or was
                         refused)
    error:               the transient API error that caused a fallback, if any (addition to
                         the spec's four fields, so the evaluation can tell why)
    """

    text: str
    source: str
    attempts: int
    offending_first_try: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class _Attempt:
    passed: bool
    text: str = ""
    offending: tuple[str, ...] = ()
    reason: str = ""  # why it failed: "numbers", "refusal", "max_tokens", "empty"


def check_facts(facts: dict) -> None:
    """Refuse any dict that is not exactly a facts dict, so the outcome can never leak in."""
    extra = sorted(set(facts) - set(FACT_KEYS))
    if extra:
        raise ValueError(f"facts contain keys that must not reach the LLM: {extra}")


def build_user_prompt(facts: dict) -> str:
    """'FACTS:' + the facts as JSON with sorted keys (stable text = stable replay key)."""
    check_facts(facts)
    return "FACTS:\n" + json.dumps(facts, sort_keys=True, indent=2)


def retry_prompt(user_prompt: str, offending: tuple[str, ...]) -> str:
    return user_prompt + "\n\n" + RETRY_TEMPLATE.format(numbers=", ".join(offending))


def _attempt(client, user_prompt: str, facts: dict) -> _Attempt:
    """One LLM call, judged. LLMCallError and ReplayMissError are left to the caller."""
    response = client.complete(SYSTEM_PROMPT, user_prompt)
    if response.stop_reason in ("refusal", "max_tokens"):
        return _Attempt(passed=False, reason=response.stop_reason)
    text = (response.text or "").strip()
    if not text:
        return _Attempt(passed=False, reason="empty")
    passed, offending = number_check(text, facts)
    return _Attempt(passed=passed, text=text, offending=tuple(offending), reason="numbers")


def explain(facts: dict, client) -> Explanation:
    """Explain one recommendation: LLM, number check, one retry, template fallback.

    Args:
        facts: a facts dict from FactsBuilder.build(...).facts (never the outcome).
        client: anything with complete(system, user) -> LLMResponse (LLMClient, or a fake).
    """
    user_prompt = build_user_prompt(facts)  # also refuses non-fact keys

    def fallback(attempts: int, offending_first: list[str], error: str | None = None):
        return Explanation(
            template_explanation(facts), "template_fallback", attempts, offending_first, error
        )

    # ---- attempt 1
    try:
        first = _attempt(client, user_prompt, facts)
    except LLMCallError as exc:
        if not exc.transient:
            raise
        return fallback(attempts=1, offending_first=[], error=str(exc))
    if first.passed:
        return Explanation(first.text, "llm", 1, [])
    offending_first = list(first.offending)

    # ---- attempt 2 (once). Feed back the bad numbers if there were any.
    second_prompt = retry_prompt(user_prompt, first.offending) if first.offending else user_prompt
    try:
        second = _attempt(client, second_prompt, facts)
    except LLMCallError as exc:
        if not exc.transient:
            raise
        return fallback(attempts=2, offending_first=offending_first, error=str(exc))
    if second.passed:
        return Explanation(second.text, "llm_retry", 2, offending_first)

    # ---- both failed: the template is correct by construction.
    return fallback(attempts=2, offending_first=offending_first)
