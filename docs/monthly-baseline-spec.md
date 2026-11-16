# Monthly baseline: build spec

*Owner: **Madhav**. Advisor and reviewer: Vidhi. Written 2026-11-16. Due with the slides,
**Tue 11/17 11:59 pm**.*

## How to use this file with Claude Code

Open the repo on a branch from `main` (or merge `llm-interface` first, whichever gives you the
latest code) and tell Claude Code:

> Read `docs/monthly-baseline-spec.md` and implement it one step at a time. After each step,
> run `uv run pytest` and `uv run ruff check .`, explain what you built, and stop so I can
> review and commit. Follow every rule in "Constraints".

You (Madhav) review, run and commit each step yourself, and must be able to explain every line
in Q&A (course GenAI policy).

---

## 1. Why this exists

The TA's feedback last week:

> *"Persistence baseline (one week) is hard to beat; consider adding a monthly baseline.
> Nursing staff scheduling is typically done monthly, making it a more realistic comparison."*

Our LightGBM beats "last week" by 9.5% on test. The TA's concern is that "last week" is an easy
bar. If a slightly smarter rule, **average of the last 4 weeks**, is also hard to beat, our
story is stronger. If it's close to the ladder, we disclose that honestly, and the course
rubric rewards that (one point under Integration & judgment is "limits stated plainly").

## 2. Why validation-only, not test (the important rule)

**We score the monthly baseline on validation only. We do not rescore test.**

The reasoning:

- A 4-week moving-average baseline has **zero parameters**. Nothing is fitted, nothing is
  tuned, and seeing its test score doesn't change anything we can tweak about the ladder.
- But opening test again is muddier than it needs to be. Once we're arguing which operations
  are OK against a frozen test set, we invite a reviewer question we don't need.
- The TA's question is answered fully on validation. "Does the ladder still look good against
  a smarter baseline?" is a property of the models, not of the test period specifically.
- If the monthly baseline turns out stronger than persistence on validation, the ladder's
  gain over it on validation is the fair number to quote in the talk and the doc.

**What to write on slides:**

> *"The TA suggested a monthly baseline, since rosters are set monthly. On validation,
> 'next week = average of the last 4 weeks' has MAE X.XX; LightGBM still beats it by Y%. We
> did not rescore test, because the test set was closed when we froze the ladder."*

If LightGBM does **not** beat it by much, say so. That is the course's "document why" and it
is a point in our favour, not against us.

## 3. Constraints (non-negotiable)

- **Validation only.** Do not touch `smartops final-test`. Do not add the monthly baseline to
  any test output file.
- **Zero parameters.** `monthly_baseline = mean(beds_lag1, beds_lag2, beds_lag3, beds_lag4)`,
  nothing else. If any of the 4 lags is missing for a row, mark the row as "not scored"
  rather than imputing anything.
- **Same rows as the other baselines in the comparison.** A row is scored by the monthly
  baseline only when `y`, `beds_lag1` **and** `beds_lag2`-`beds_lag4` are all finite. Report
  how many rows that is.
- **No changes to the model ladder, features, calibration, cost assumptions or test
  outputs.** Only `baselines.py`, one small test, and the README get touched.
- **Never run `uv run smartops final-test` again.** It's frozen.

## 4. What to build

### Step 1: extend `score_baselines` in `src/smartops/baselines.py`

The existing function already scores **persistence** and **seasonal naive**. Add a third
baseline on exactly the same framework.

Columns already available in `data/processed/features.parquet` (per
[docs/steps/02-data.md](steps/02-data.md)): `y`, `beds_lag1`, `beds_lag2`, `beds_lag3`,
`beds_lag4`, `beds_lag52`, `period`, `hospital_split`.

Changes:

1. Keep the current `persistence_all_rows` and `common_rows` blocks as they are.
2. Add a third block per `period`/`split`, scored on rows where **all four recent lags plus
   `y` are finite**:

   ```sql
   SELECT
       count(*),
       avg(abs(y - (beds_lag1 + beds_lag2 + beds_lag3 + beds_lag4) / 4.0))
   FROM '{features_path}'
   WHERE period = '{period}' AND hospital_split = '{split}'
     AND y IS NOT NULL
     AND beds_lag1 IS NOT NULL AND beds_lag2 IS NOT NULL
     AND beds_lag3 IS NOT NULL AND beds_lag4 IS NOT NULL
   ```

3. Append to `results[...]`:

   ```python
   "monthly_rows": {
       "n": int(n_m),
       "monthly_mae": _r(mae_m),
   },
   ```

4. Add one column to the printed table (`"monthly"`, width 10, MAE formatted with `_f`).

### Step 2: keep the test output honest

The current `score_baselines` function iterates `PERIODS = ("val", "test")`, so it does
produce a number on test rows that already exist. That is unchanged behaviour for the
original two baselines (we always scored them on test). For the **monthly** baseline, do the
same — compute it on test too — **but treat the validation number as the one we quote**.
The test number goes into `baselines.json` for completeness and is not quoted anywhere in
slides, README or the doc.

Add a one-line comment in `baselines.py` next to the monthly block:

```python
# For the talk and the doc we quote the VALIDATION monthly-baseline number only. The test
# value is computed here for completeness (the file is reproducible from features.parquet)
# but is not in any user-facing table, because the test set was closed when the ladder was
# frozen on 2026-11-15.
```

### Step 3: one test in `tests/test_data.py` (or a new `tests/test_baselines.py`)

Copy the pattern of the existing baseline test. Write a tiny synthetic features table
(DuckDB or pandas → parquet works) with known lags, run `score_baselines`, and check:

- the monthly MAE equals the hand-computed value within 1e-6;
- a row where any of the 4 lags is NULL is excluded from the count.

Run `uv run pytest`. All existing tests must still pass.

### Step 4: update the README's validation table

In the "Official validation results" section, add a row to the per-period table on
validation only:

| Model | Val rows | Val MAE (beds) | Skill vs. persistence | Unseen-hospital skill |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 100,151 | 4.748 | 0.0% | 0.0% |
| **Monthly baseline (last 4 weeks' average)** | (your n) | (your MAE) | (compute) | (compute) |
| Momentum | 100,151 | 4.632 | 2.4% | 2.5% |
| ... | | | | |

- `Skill vs. persistence` here means `100 * (1 - monthly_mae / persistence_mae)` on the
  monthly-baseline's row count, **not** 100,151, so note the row count in a footnote.
- Also add one sentence: "We did not rescore test for this baseline; the test set was
  closed when the ladder was frozen."

### Step 5: one line on your slide

Add one bullet, or a row in the model-ladder table, naming the monthly baseline and its
validation MAE. Say in one sentence that we did not rescore test. If LightGBM's gain over it
is small, say so.

## 5. What the output looks like when you're done

After `uv run smartops baselines`:

```
period/hospitals                 n   persist  n common    persist  seasonal   monthly  (MAE, beds)
val/train_hospitals        100,151      4.748     ...       4.748     ...        X.XXX
val/holdout_hospitals       25,278      4.682     ...       4.682     ...        X.XXX
test/train_hospitals       165,195      4.859     ...       4.859     ...        X.XXX
test/holdout_hospitals      41,844      4.734     ...       4.734     ...        X.XXX
wrote data/processed/baselines.json
```

Quote only the validation rows anywhere a human reads.

## 6. Time budget

About **1 hour**, including the test and the README update.

| Step | Est. |
| --- | --- |
| Step 1: edit `baselines.py` | 20 min |
| Step 2: comment and sanity-check | 5 min |
| Step 3: one test | 15 min |
| Step 4: README row + sentence | 10 min |
| Step 5: slide bullet | 10 min |

## 7. If you fall behind, cut in this order

1. Skip the slide bullet; the README row is enough.
2. Skip the README update; the printed table is enough for the doc.
3. Never skip: the test, the validation-only rule, and the honest "we didn't rescore test"
   sentence.

## 8. Rules that still apply

- Never run `uv run smartops final-test` again.
- Never touch the model ladder, features, calibration or cost assumptions.
- Every change is in a PR off `main` and you can explain every line in Q&A.
