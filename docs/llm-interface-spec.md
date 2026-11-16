# LLM explanation interface: build spec

*Owner: **Suhani** (Integration and LLM lead). Advisor and reviewer: Vidhi (the staffing code it
reads). Written 2026-11-15. Due with the final submission, **Tue 2026-11-17 night**.*

**How to use this file with Claude Code.** Open the repo on a branch from `main` (for example
`llm-interface`) and tell Claude Code:

> Read `docs/llm-interface-spec.md` and implement it one step at a time, in the order of the
> "Build order" section. After each step, run `uv run pytest` and `uv run ruff check .`,
> explain what you built, and stop so I can review and commit. Follow every rule in
> "Constraints".

You (Suhani) review, run and commit each step yourself, and must be able to explain every line
in Q&A (course GenAI policy). Ask for heavy comments.

## Status 2026-11-16 and how to finish

**Done (branch `llm-interface`):**

- Steps 1–6: all code and 119 LLM tests, by Suhani (2 more added on review). Full suite: 182
  passed.
- Added on review:
    - `anthropic` dependency;
    - `provider` and `raw_response` in every log line (the course zip rule asks for prompt,
      provider, exact model version, date and raw response);
    - a `--human-summary` tally for Step 7d.
- **Step 7a:** 30 cases selected, covering all 18 strata. Facts are frozen in
  `llm/eval/facts.jsonl`; a blank `llm/eval/labels.csv` is ready.

**Left, in this order** (the order matters: labels before outputs):

1. **Step 7b, hand labels (2 people, about 45 min).** Open
   [`llm/eval/labelling_sheet.md`](../llm/eval/labelling_sheet.md). It shows facts only, never an
   explanation. Fill `expected_direction`, `main_driver`, `plan_vs_last_week` and `labeler` in
   `llm/eval/labels.csv` for C01–C30. Commit the labels **before** step 2.
2. **Step 7c, the live run (once, by whoever holds the API key, about 10 minutes, roughly
   $1–3).**
    1. Create a key at console.anthropic.com: add a payment method or credits under Billing,
       then API Keys → Create Key.
    2. **Either** copy `.env.example` to `.env` and paste the key into
       `ANTHROPIC_API_KEY=` there. `.env` is in `.gitignore`, so it stays local. Then run:

       ```bash
       uv run smartops llm-eval
       ```

       **Or** export the key in the terminal (for one session, never in a file):

       ```bash
       export ANTHROPIC_API_KEY="paste-key-here"
       SMARTOPS_LLM_MODE=live uv run smartops llm-eval
       unset ANTHROPIC_API_KEY
       ```

    3. Run it **once**. A second live run appends duplicate calls and costs money again.
3. **Check the key-free replay** (what graders do): `uv run smartops llm-eval`. It must print the
   same summary with no key set. Then commit `llm/calls.jsonl` and `llm/eval/results.csv`.
4. **Step 7d, human scoring (2 people).** In `llm/eval/results.csv`, fill for each case:
    - `direction_confirmed`, `driver_correct`, `unsupported_claim` with y/n;
    - `clarity_llm` and `clarity_template` from 1 to 3. Rate the two explanations side by side;
      ideally one person hides which column is which.

   Then `uv run smartops llm-eval --human-summary` prints the totals.
5. **Step 8:** a README section with the summary table, the deletion-test paragraph and one
   example explanation, plus one slide.

**If nobody can get an API key before the slides deadline:** the evaluation still runs from the
template (`--allow-unlabelled` dry run). But the LLM component can't be claimed as evaluated, so
present it as built-and-tested with the live evaluation pending, and say so plainly. The course
gives no credit for an LLM's presence alone, and full marks are possible without one.

---

## 1. What we are building and why

**The job.** A staffing coordinator sees "staff for 212 beds next week" and asks *why*. The
interface returns 3–5 plain-English sentences explaining that one recommendation:

- what the forecast is and how uncertain it is;
- what recent trend drove it;
- why the plan sits above the forecast at this cost ratio;
- what that means in nurses and dollars.

**Why it matters for the course.** The TA flagged the project as ML-heavy. This is our
**downstream extension**: an AI-engineering layer that makes model output usable by
non-technical staff. It must pass the course's LLM rules:

1. a **deletion test** (what is lost without it?);
2. evaluation on **hand-labelled cases** (we do 30);
3. **every call logged to `llm/calls.jsonl`**, so graders regenerate everything with **no API
   key**.

**The core design rule: code computes, the LLM only explains.**

- Every number in the explanation comes from a deterministic "facts" dict built by our code.
- An automatic **number check** rejects any explanation containing a number that is not in the
  facts.
- If the LLM fails twice, a deterministic template explanation is used instead. That template is
  also the deletion-test baseline.

```
saved ladder predictions + features                      (from `smartops ladder`, validation only)
        │
        ▼
facts.py      build_facts(hospital, week, cost_ratio)    → dict of rounded numbers (no LLM)
        │
        ├──► template.py   template_explanation(facts)    → deterministic text (baseline + fallback)
        │
        ▼
explain.py    prompt(facts) → client.py → LLM text
              number_check(text, facts) → pass? else retry once with feedback → else template
        │
        ▼
client.py     live: Claude API call, appended to llm/calls.jsonl
              replay: same request key looked up in llm/calls.jsonl (no network, no key)
        │
        ▼
evaluate.py   30 frozen cases → auto checks + hand labels → llm/eval/results.csv + summary
```

## 2. Constraints (non-negotiable)

- **Never change models, features, calibration or cost assumptions.** Do not edit
  `ladder_models.py`, `features.py`, `evaluate.py`, or the functions in `staffing.py`. Only
  *call* them.
- **Never run `uv run smartops final-test`.** The LLM layer uses **validation** predictions from
  `uv run smartops ladder` (`data/processed/ladder_predictions.parquet`). Test was scored once
  and is frozen.
- **Never commit `data/`, `.venv/`, `mlruns/`, `models/<new id>/` or API keys.** Do commit
  `llm/calls.jsonl` and `llm/eval/*`.
- **The actual outcome `y` is never in the facts.** At decision time the coordinator does not
  know next week's census. `y` is used only in evaluation.
- **Tests make no network calls.** Use a fake client.
- Style: ruff (100-char lines), type hints, heavy "why" comments, and the header line
  `AI-assisted: drafted with Claude Code, reviewed by Suhani Ingle.`

## 3. Files to create

| Path | Purpose |
| --- | --- |
| `src/smartops/llm/__init__.py` | Package marker plus a one-paragraph module docstring |
| `src/smartops/llm/facts.py` | `FactsBuilder`: loads predictions and features once, builds the facts dict per hospital-week |
| `src/smartops/llm/template.py` | `template_explanation(facts) -> str`: deterministic explanation, no LLM |
| `src/smartops/llm/numbers.py` | `number_check(text, facts) -> tuple[bool, list[str]]`: rejects numbers not in the facts |
| `src/smartops/llm/client.py` | `LLMClient`: Claude call with live/replay modes and the `llm/calls.jsonl` log |
| `src/smartops/llm/explain.py` | `explain(facts, client) -> Explanation`: prompt, check, retry once, template fallback |
| `src/smartops/llm/evaluate.py` | Case selection, frozen facts, running the 30 cases, scoring, summary |
| `src/smartops/cli.py` (edit) | New subcommands `explain` and `llm-eval` (added only, nothing else changed) |
| `tests/test_llm.py` | Facts on toy data, number check, replay hit/miss, retry and fallback, all with a fake client |
| `llm/calls.jsonl` | Committed log of every real call (generated once, by one person with a key) |
| `llm/eval/cases.csv`, `llm/eval/facts.jsonl`, `llm/eval/labels.csv`, `llm/eval/results.csv` | The 30 frozen cases, their frozen facts, the hand labels, and the scored results |

Dependency: `uv add anthropic` (commit `pyproject.toml` and `uv.lock`).

## 4. Step-by-step spec

### Step 1: `facts.py`, the facts builder (no LLM)

**Inputs** (all already produced by `uv run smartops ladder`):

- `data/processed/ladder_predictions.parquet`: one row per (`hospital_pk`, `target_week`) for
  validation. Columns: `y`, `beds_lag1`, `lightgbm`, and the 20 MLP levels
  `quantile_mlp_p5` … `quantile_mlp_p95`, including `quantile_mlp_p71.4`.
    - **Pitfall:** this file's column `momentum` is the *momentum model's prediction*, not the
      momentum feature.
- `smartops.features.load_model_rows(Path("data/processed/features.parquet"))`: engineered
  inputs. Merge on `hospital_pk`, `target_week`, keeping these columns:
    - `beds_lag1` … `beds_lag4`, `capacity_lag1`, `occupancy_rate_lag1`;
    - the `momentum` **feature** (rename it to `momentum_feature` to avoid the clash);
    - `slope_4w`, `holiday_week`, `state`, `origin_week`.

**Staffing numbers.** Reuse `smartops.staffing` exactly the way `run_staffing()` does:

- `calibration, evaluation = validation_groups(predictions)`. Margins and calibration are
  learned on `calibration`, and **only** rows in `evaluation` are explained.
- `level = critical_ratio(cost_ratio)`. Accept only cost ratios whose level matches an entry
  of `STAFFING_LEVELS` **within 1e-9** (1.0, 1.5, 2.5, 3.0, 9.0, …), and then use that
  entry exactly, so `level_column()` names a real column. Raise `ValueError` otherwise.
- `mlp_margin = calibrate_mlp_level(calibration, level)`, then the recommended plan is
  `margin_plan(row[level_column(level)], row.beds_lag1, mlp_margin)`.
- The simple-rule plan, for comparison: `learn_margin(cal.y, cal.beds_lag1, cal.beds_lag1, level,
  "sqrt")`, then `margin_plan(row.beds_lag1, row.beds_lag1, that_margin)`.
- **Cache the margins per level** inside `FactsBuilder` (computed once, not per row).

**Output.** A flat `dict`. Every number is rounded once, here, and nowhere else:

| Key | Value | Rounding |
| --- | --- | --- |
| `hospital_pk`, `state`, `target_week` (ISO date), `origin_week` | identifiers | — |
| `last_week_beds` | `beds_lag1` | 1 decimal |
| `beds_two_weeks_ago`, `beds_four_weeks_ago` | `beds_lag2`, `beds_lag4` | 1 decimal |
| `change_last_week` | `momentum_feature` (lag1 − lag2) | 1 decimal |
| `trend` | `"rising"` if `slope_4w` > 0.5, `"falling"` if < −0.5, else `"stable"` (computed by code, not the LLM) | — |
| `capacity_beds` | `capacity_lag1` | integer |
| `occupancy_pct` | `100 × occupancy_rate_lag1` | integer |
| `holiday_week` | bool | — |
| `forecast_median_beds` | `quantile_mlp_p50` | 1 decimal |
| `forecast_low_beds`, `forecast_high_beds` | `quantile_mlp_p10`, `quantile_mlp_p90` (the 80% range) | 1 decimal |
| `cost_ratio` | e.g. `2.5` | as given |
| `staffing_level_pct` | `100 × level` | 1 decimal (71.4) |
| `recommended_beds` | calibrated MLP plan | 1 decimal |
| `simple_rule_beds` | persistence + square-root margin plan | 1 decimal |
| `difference_vs_simple_rule_beds` | recommended − simple rule | 1 decimal |
| `recommended_nurses_on_duty` | `recommended_beds / PATIENTS_PER_NURSE` | 1 decimal |
| `weekly_cost_of_difference_usd` | `abs(difference) × bed_week_cost_usd()` | nearest 10 |

Also return `actual_beds` (= `y`) **in a separate dict** for evaluation only. It never goes into
the prompt.

### Step 2: `template.py`, the deterministic explanation

`template_explanation(facts) -> str` is an f-string of 3–4 sentences using only fact values. For
example: "Last week this hospital had {last_week_beds} occupied beds and the trend is {trend}.
The forecast for next week is {forecast_median_beds} beds (80% range {forecast_low_beds}–
{forecast_high_beds}). Because a shortage costs {cost_ratio}x an idle bed, staff for the
{staffing_level_pct}th percentile: {recommended_beds} beds, about {recommended_nurses_on_duty}
nurses on duty…"

It is both the **fallback** and the **deletion-test baseline**.

### Step 3: `numbers.py`, the number check

`number_check(text, facts) -> (passed, offending)`:

- **Extract** every number in the text with a regex that handles `$1,590`, `71.4%`, `212`,
  `-3.5` and `2.5x`. Strip `$`, `,`, `%` and a trailing `x`.
- **Allowed values:** every numeric fact; its integer rounding; its 1-decimal form; the
  `target_week` and `origin_week` date parts (year, month, day); and the small counting words
  1–10 written as digits.
- **Comparison:** a text number passes if it equals an allowed value within 0.05 (or within 10
  for `weekly_cost_of_difference_usd`).
- **Return** `(False, [offending numbers])` on any miss.
- **Tests:** a correct sentence passes; an invented "250 beds" fails; "$1,590" and "71.4%" parse
  correctly.

### Step 4: `client.py`, Claude call with replay

- **Model:** `claude-opus-5-5`, set as a constant `LLM_MODEL` in one place. Choosing a cheaper
  model is a team decision; change only that constant.
- **SDK:** the official `anthropic` Python SDK. Client `anthropic.Anthropic()` (credentials from
  `ANTHROPIC_API_KEY` or an `ant auth login` profile; never hard-coded).
- **Request** (no `thinking` parameter: on Claude Opus 5.5 thinking is always on, and
  `{"type": "disabled"}` returns a 400):
    - use `client.beta.messages.create(...)` with `model=LLM_MODEL`, `max_tokens=2000`,
      `system=SYSTEM_PROMPT` and `messages=[{"role": "user", "content": user_prompt}]`;
    - `output_config={"effort": "low"}`: short explanatory text, so low effort keeps it fast
      and cheap;
    - `betas=["server-side-fallback-2026-07-01"]` and `fallbacks="default"`: if a safety
      classifier declines, the API retries on a fallback model inside the same call.
- **Reading the response:**
    - check `response.stop_reason` first; if it is `"refusal"`, treat it as a failed attempt;
    - the text is the concatenation of blocks with `block.type == "text"` (ignore `thinking`
      blocks, whose text is empty by default).
- **Errors:** catch `anthropic.RateLimitError`, then `anthropic.APIStatusError`, then
  `anthropic.APIConnectionError`, in that order. The SDK already retries 429s and 5xx twice.
- **Replay key:** `sha256` of `json.dumps({"model", "system", "user", "effort"}, sort_keys=True)`.
- **Log line** (one JSON object per line in `llm/calls.jsonl`): `key`, `model`, `system`,
  `user`, `response_text`, `stop_reason`, `usage` (input and output tokens), `request_id`,
  `timestamp`.
- **Modes,** from the env var `SMARTOPS_LLM_MODE`:
    - `replay` (the **default**, and what graders use): look the key up in `llm/calls.jsonl`. If
      it is missing, raise a clear error explaining how to run live.
    - `live`: call the API and append the log line, even when the key already exists, so
      retries are visible.

### Step 5: `explain.py`, prompt, check, retry and fallback

**System prompt** (fixed text, so the replay key and prompt cache stay stable):

- The audience is a hospital nurse-staffing coordinator, not a data scientist.
- Write 3–5 sentences in plain language.
- **Use only numbers that appear in FACTS.** Never compute or invent new numbers or
  percentages.
- Cover four things:
    1. the forecast and its uncertainty range;
    2. the recent trend that drove it;
    3. why the plan is above the forecast at this cost ratio;
    4. what it means in nurses on duty.
- Say this is a planning recommendation, not a guarantee. Make no clinical claims.

**User prompt:** `FACTS:` followed by the facts dict as JSON (sorted keys).

**Flow:**

1. Call, then `number_check`.
2. If it fails, call once more with the original prompt plus: "Your previous answer used numbers
   not in FACTS: [list]. Rewrite using only FACTS numbers."
3. If it still fails, use `template_explanation`.

Return a dataclass `Explanation(text, source, attempts, offending_first_try)`, where `source`
is `"llm"`, `"llm_retry"` or `"template_fallback"`.

### Step 6: CLI

- `uv run smartops explain --hospital <pk> --week YYYY-MM-DD [--ratio 2.5]` prints the facts and
  the explanation.
- `uv run smartops llm-eval` runs Step 7 and prints the summary table.

Both respect `SMARTOPS_LLM_MODE`, so graders run them with the default `replay` and no key.

### Step 7: `evaluate.py`, 30 cases, labels, deletion test

1. **Pick 30 cases**, deterministic with seed 42, from the explainable validation rows:
    - stratified by size band (≤50, 50–200, >200 beds) × forecast direction (median above or
      below last week) × `trend`;
    - 2–3 per stratum, from training (scored half) and unseen hospitals.

   Write `llm/eval/cases.csv` (`case_id`, `hospital_pk`, `target_week`, stratum).
2. **Freeze the facts.** Write `llm/eval/facts.jsonl`, one facts dict per case. Evaluation reads
   these frozen facts, so a grader whose rerun differs in the last decimal still replays exactly.
3. **Hand labels, written BEFORE looking at any LLM output.** Suhani plus one teammate fill
   `llm/eval/labels.csv`:
    - `case_id`;
    - `expected_direction` (`up` / `down` / `flat`);
    - `main_driver` (`rising trend` / `falling trend` / `returning to normal` / `holiday or
      season` / `stable`);
    - `plan_vs_last_week` (`above` / `below`);
    - `labeler`, `notes`.

   Where the two labelers disagree, discuss and record the agreed label.
4. **Run.** Generate the explanations (live once, then replay) and the template explanations.
5. **Score** into `llm/eval/results.csv`:

   | Score | How |
   | --- | --- |
   | Number check pass, first try | Automatic |
   | Number check pass, final | Automatic |
   | Source | `llm` / `llm_retry` / `template_fallback` |
   | Direction correct | Automatic keyword check against the label, then a human confirms |
   | Driver correct | Human, y/n |
   | Unsupported claim | Human, y/n |
   | Clarity | Human, 1–3, for **both** the LLM text and the template, rated side by side with the source hidden |

6. **Summary** (README and one slide): counts for each row above, plus a short **deletion-test
   paragraph**. It says honestly what the LLM adds over the template (clarity, a driver in plain
   words) and what it costs (latency, API cost, hallucination risk caught by the check). If the
   template is just as good, say so: that is a valid, honest finding.

## 5. Build order and time budget (Mon–Tue)

| # | Step | Est. | Done when |
| --- | --- | --- | --- |
| 1 | `facts.py` + tests on toy data | 2 h | `explain`'s facts print for a real validation row |
| 2 | `template.py` + test | 0.5 h | — |
| 3 | `numbers.py` + tests | 1 h | Invented-number test fails as expected |
| 4 | `client.py` (replay first, then live) + fake-client tests | 1.5 h | Replay miss raises a clear error |
| 5 | `explain.py` + retry and fallback tests | 1 h | — |
| 6 | CLI subcommands | 0.5 h | `uv run smartops explain …` works |
| 7a | Case selection + frozen facts | 1 h | `cases.csv` and `facts.jsonl` committed |
| 7b | **Hand labels** (with a teammate, before seeing outputs) | 1.5 h | `labels.csv` committed |
| 7c | One live run of the 30 cases → `llm/calls.jsonl` | 0.5 h | Replay reproduces every explanation |
| 7d | Scoring, deletion test, summary | 1.5 h | `results.csv` + summary table |
| 8 | README "LLM interface" section, slide, final-doc paragraph | 1 h | — |

**Cut list if behind (in order):**

1. drop the live retry (use the template fallback directly);
2. reduce to 20 cases;
3. skip the `explain` CLI (keep `llm-eval`).

**Never cut:** the number check, `llm/calls.jsonl` replay, or the hand labels. Those are the
course requirements.

## 6. Decisions the team owes Suhani (before Step 7c, the live run)

1. **Whose API key** generates `llm/calls.jsonl` once (≈ 60–90 calls including retries; small
   cost).
2. **Model:** `claude-opus-5-5` by default; any change is a team decision, made by editing the
   one constant.
3. **Second labeler** for Step 7b.

## 7. What to put in the README (Step 8)

A short section "LLM explanation interface" covering:

- what it does and the design (code computes, the LLM explains, number check, template
  fallback);
- how to run it with no key (`uv run smartops llm-eval`, default replay mode);
- the summary table;
- the deletion-test paragraph;
- one example explanation.
