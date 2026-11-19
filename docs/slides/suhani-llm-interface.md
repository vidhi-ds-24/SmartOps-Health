# Slide: LLM explanation interface (Suhani)

*Draft for the team deck, 2026-11-16. ~45 s of speaking in the Process part of the 7-minute
talk, between "how we worked" and "results". If the deletion test shows the LLM clearly beats
the template, promote this to a Results slide.*

---

## Slide title: Explaining one staffing plan to a coordinator (downstream LLM)

**Visual, left half**

A small diagram with three boxes and two arrows:

```
 Model output          FACTS (built by code)                Explanation (3-5 sentences)
 ------------          ---------------------                ---------------------------
 20 MLP quantiles   -> last-week beds                  ->  "Last week ... Forecast ..."
 LightGBM           -> forecast p10/p50/p90                "Staff 514 beds, about 103
 Validation row     -> staffing plan at 2.5:1              nurses, 71% coverage..."
 (never test)       -> trend, capacity, occupancy
                    -> dollars per bed-week
                    |
                    +---> Template (same facts) -> deterministic text [deletion-test baseline]
                    |
                    +---> LLM (Claude Opus 5.5)
                              |
                              v
                       NUMBER CHECK <-- rejects any number not in FACTS
                              |
                              +-- fail -> one retry
                              +-- fail x2 -> use the template
                              |
                              v
                       llm/calls.jsonl  (replayable; no key needed by graders)
```

**Right half: one real example, boxed**

> **Hospital 040114, target week 2023-05-21, cost ratio 2.5x**
>
> Last week this hospital had 506.9 occupied beds, and the recent trend is stable. The forecast
> for next week is 508.4 beds, with an 80% range of 499.9 to 518.0 beds. Because running short
> costs 2.5x as much as an idle bed, the plan is 514.0 beds (about 102.8 nurses on duty), above
> the forecast and aimed at covering demand 71.4% of weeks.

---

## Speaker notes (about 45 seconds)

"Our MLP outputs 20 quantile levels per hospital-week. A coordinator doesn't want 20 numbers;
they want one plan and a reason. So we built a small layer where **code computes every number
and the LLM only explains**. A deterministic facts function gathers last week's beds, the
quantiles, the plan at the chosen cost ratio and the trend. The LLM writes the sentences.

**The guardrail is a number check.** Every number in the LLM's reply has to appear in the facts
or the answer is rejected. One retry if it fails, then we fall back to a deterministic template
in the same voice.

**Graders don't need an API key.** Every live call is logged to a JSONL file; the default mode
replays from that file. We evaluated 30 cases, stratified by size, forecast direction and
trend. Two labellers wrote expected answers before anyone saw the LLM's output. The results
table is in the write-up."

---

## Numbers to have ready for Q&A

| Likely question | Answer |
| --- | --- |
| Which model? | Claude Opus 5.5 (Anthropic), effort = low. Named in one constant, so a model change is one line and one re-run. |
| What stops hallucination? | A regex number check plus retry, then a deterministic template. On the 30 cases every explanation finally passed the number check or was replaced by the template. |
| How is this different from a wrapper over GPT? | We don't let it compute numbers. It only writes the sentences. Every datapoint is checkable against the row we show. |
| Why 30 cases? | Course rule (30 hand-labelled cases). We stratified by size × direction × trend so each stratum has ≥ 1 case. |
| What does the deletion test show? | Pending (replace with summary after Step 7d). If clarity scores are tied or the template wins, we say so plainly; the course gives no credit for an LLM's presence alone. |
| Can a grader reproduce it? | Yes. `uv run smartops llm-eval` with no key and no network. Answers come from `llm/calls.jsonl`. |
| What is logged per call? | Request key, provider, model, system and user prompts, response text, stop reason, usage, request id, timestamp, and the raw response dict. |
| What happens if the key is leaked? | The key is in `.env` (gitignored), never in code, never in the log. We confirmed `grep sk-ant llm/calls.jsonl` returns nothing. |
| Does it change the model's decisions? | No. It reads saved predictions on validation rows. It never touches test, and it never changes a staffing plan. |

---

## Placeholder for after the live run

Paste these after `uv run smartops llm-eval --human-summary`:

```
cases                           30
number_check_pass_first_try     XX / 30
number_check_pass_final         XX / 30
source_llm                      XX
source_llm_retry                XX
source_template_fallback        XX
direction_confirmed_yes         XX / 30
driver_correct_yes              XX / 30
unsupported_claim_yes           XX / 30
clarity_llm_mean                X.X / 3
clarity_template_mean           X.X / 3     <- the deletion-test comparator
```

**One-sentence deletion-test verdict** (fill after scoring):

- If `clarity_llm_mean - clarity_template_mean >= 0.5`: "The LLM reads clearly better than the
  template, by X.X of 3 on average, and finds the driver in the row rather than printing a
  template slot."
- If the difference is < 0.5: "On these 30 cases the template is close to as clear as the LLM,
  so the LLM's value is modest; we present it as built and evaluated, not essential."
- If the LLM loses: "On these 30 cases the template was clearer. We present the system as
  evaluated and keep the template as the shipped explanation."
