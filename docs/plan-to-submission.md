# Plan to final submission (Tue 2026-11-17, night)

*Written 2026-11-15 (Sun night) by Vidhi. **Slides are due Tue 11/17, 11:59 pm**, and that is
the project freeze: nothing in the project changes after it. **The written document (3–4 page
PDF) and the zip are due Mon 11/23, 11:59 pm** (course page), so they can address questions
from the talk. **Every team member has a technical contribution.** Suhani's is the LLM
explanation interface, end to end. The integration chores are spread out so she has time to
build it. **The split is a proposal; confirm it at the next check-in.***

| Person | Technical contribution |
| --- | --- |
| Jiyao | Data pipeline: download, cleaning, gap-free weekly grid, shared feature table (done) |
| Madhav | Model ladder, evaluation harness, leakage and MLflow audits (done); monthly baseline (to do) |
| Vidhi | Uncertainty and decision: 20-level quantiles, conformal calibration, newsvendor staffing cost (done) |
| Suhani | **LLM explanation interface**: facts function, LLM call, number checker, 30-case evaluation, replay log (to do) |

Leads: Data, Jiyao · Model, Madhav · Uncertainty and decision, Vidhi · Integration and LLM,
Suhani.

## Where the project is

Modeling is **done and frozen**. The test set was scored **once** (2026-11-15, commit
`fbb4a5f`).

**Headline results (test, Jul 2023–Apr 2024):**

- LightGBM is 9.5% more accurate than "same as last week" (9.3% on unseen hospitals).
- A calibrated 20-level quantile MLP turns forecast uncertainty into a staffing plan.
- At agency-nurse cost ratios, that plan cuts staffing-mismatch cost by 12.6%, about $79k a
  year for an average hospital (proxy).

Read first (20 min): the [README](../README.md) top section,
[qc-and-business-implications.md](qc-and-business-implications.md), then
[sources-and-rationale.md](sources-and-rationale.md). Charts are in [figures/](figures/).

## What the TA check-in changes

| TA point | What we do by 11/17 |
| --- | --- |
| Reads more like ML than AI engineering | Build a **small LLM explanation interface** (it is our strongest AI-engineering element), and show our **toolchain** in the slides |
| Agentic judge workflow | One line in **Future work** |
| Add a **monthly** baseline | One-week forecast where "next week = average of the last 4 weeks", labelled "added after the test run". A 4-week-ahead horizon goes in Future work |
| Document limits and confounders | Already in the QC doc; pull them into the final doc and a slide |
| 7-minute talk: intro / process / results | Slide outline below |
| Short AI disclosure | One paragraph plus CREDITS.md |
| Follow the final-project website structure | The final doc follows it |
| Presentation date | Vidhi emails the professors |

## Proposed split and timeline

| Who | Mon 11/16 | Tue 11/17 (by evening) |
| --- | --- | --- |
| **Suhani** (integration and LLM lead) | Review and merge the PR into `main`. **Build the LLM interface** (task 2 below): facts function, prompt, number check | 30 labelled cases, deletion test, `llm/calls.jsonl` replay. Assemble the slide deck from everyone's sections. Add the LLM section to the README and doc. **Submit** |
| **Vidhi** | Open the PR. Email the professors. **Advise and review Suhani's facts function** (it reads `staffing.py` outputs, Vidhi's code). Slides for uncertainty, staffing and business | **Assemble the final doc** (website structure), the AI disclosure and CREDITS.md. Rehearse |
| **Madhav** | **Monthly baseline** (4-week average, about 10 lines in `baselines.py` plus a test). Comments in `ladder_models.py` so the team can explain it in Q&A. Ablation table (list below) | Slides for the model ladder and "what went wrong". Rehearse |
| **Jiyao** | **Clean-machine test:** fresh clone on your laptop, follow the README exactly, note every snag. Write the **"For graders: run it locally"** README section | **Build the zip** (rules in task 4) and run it once from a clean folder. Slides for data. Rehearse |
| **Everyone** | Write your own slides (1–2 each) in the shared deck | **Tue afternoon: full run-through, 7 minutes, timed** |

**Working with Git from now on.** Once the PR is merged:

1. Everyone runs `git checkout main && git pull`.
2. Each piece of new work goes on its own branch from `main` (for example `monthly-baseline`,
   `llm-interface`, `grader-readme`), with one PR each and a teammate as reviewer.
3. Old branches (`step-01-foundation`, `step-02-data`, `models_backup`) are finished. Do not add
   to them.
4. Never commit `data/`, `.venv/`, `mlruns/` or new `models/<id>/` folders (`.gitignore`
   handles these).

## Task details

### 1. Slides: 7 minutes, three parts (everyone writes their own; Suhani assembles)

The course fixes the order and the minutes: what the project is (2), how the team went about it
(2: plan vs what we did, a dead end, the data-to-model handoff, what we'd do with three more
weeks), and results (3: model vs baseline on held-out data, what the data did to the result, **one
case where it fails**). Expect the question "show us a case where it fails". Vidhi's draft slides
are in [slides/vidhi-uncertainty-staffing.md](slides/vidhi-uncertainty-staffing.md).

| Part (time) | Slide | Content and source |
| --- | --- | --- |
| What the project is (2 min) | Problem | Coordinators book flexible staff a week ahead without knowing demand ("why" paragraph in the QC doc) |
| | Data | HHS facility data, 5,172 hospitals, 2020–2024. The target is **all-cause** occupancy, not COVID. Splits by time and by hospital. Counts from the README "Data" section (Jiyao) |
| How we went about it as a team (2 min) | Toolchain | uv, DuckDB/Parquet, CI, MLflow, leakage audit (17 checks), 60 tests, one-command CLI. **This answers "is it AI engineering?"** |
| | Model ladder | Persistence → momentum → linear → LightGBM → quantile MLP. Momentum φ ≈ −0.15 (mild reversal) answers the professor's "rate of change" question (Madhav) |
| | What went wrong and how we handled it | (1) The old staffing check was a coin flip, so we built a cost-based newsvendor evaluation. (2) A weak percentage baseline was replaced by square-root staffing. (3) Calibration failed for large hospitals; fixed per size band. (4) A hospital-size input was **reverted under a rule fixed in advance**. (5) A Mac deadlock and an early test peek were found and disclosed (Vidhi, Madhav) |
| Results (3 min) | Accuracy | Test table, including the monthly baseline row: 9.5% better than persistence; holds on unseen hospitals and in every size band |
| | **Headline** | [figures/test_cost_saving.png](figures/test_cost_saving.png): the costlier a shortage, the more uncertainty saves. Agency scenario: 12.6%, about $79k per hospital per year |
| | Trust | [figures/test_calibration.png](figures/test_calibration.png): every level holds within about 1 point of its promise |
| | LLM demo | One explained recommendation, plus the number-check result on 30 cases |
| | Implications, limits, future work | Deploy where census is volatile and at mid-size and large hospitals; one week ahead fits the flexible staffing layer; weekly averages hide daily peaks. Future: agentic judge, monthly horizon, unit-level and daily data |

### 2. LLM explanation interface: minimum version for 11/17 (Suhani)

**Full build spec, written to hand to Claude Code: [llm-interface-spec.md](llm-interface-spec.md).**
The summary below is the short version.

- **The job:** explain one staffing recommendation to a non-technical coordinator. Example:
  "Why staff for 212 beds next week rather than 198?"
- **Code computes, the LLM explains.**
    - **The facts function (Suhani builds it; Vidhi advises)** returns, for one hospital-week:
      last week's census, the forecast quantiles, the plan at the chosen cost ratio, the
      persistence plan, and the inputs that moved it (momentum, trend).
    - **Where the numbers come from:**
        - quantiles: the `quantile_mlp_p*` columns in the saved predictions;
        - the calibrated plan: `calibrate_mlp_level()` and `margin_plan()` in `staffing.py`;
        - persistence plan: `learn_margin(..., shape="sqrt")` on `beds_lag1`;
        - cost of each plan: `staffing_cost()`.
    - The LLM (Claude API, as in the proposal) writes 3–5 sentences from those facts only.
- **Number check:** every number in the LLM's text must appear in the facts, or the answer is
  rejected. This was in the proposal and is cheap to build.
- **Course requirements:**
    - **30 hand-labelled cases** (does the explanation say the right thing?);
    - the **deletion test** (what a coordinator loses without it: a reason they can act on and
      check);
    - every call logged to **`llm/calls.jsonl`**, so graders replay without an API key.
- **Out of scope:** the what-if simulator and the agentic judge, both Future work.
- **It only reads saved outputs. It never changes a model.**

### 3. Final doc, AI disclosure and CREDITS.md (Vidhi assembles; each lead writes their section; Suhani adds the LLM part)

- **Structure:** follow the course's final-project website structure. Most content exists
  already:
    - README: data, method and results;
    - QC doc: limitations, confounders and the business "why";
    - sources doc: references;
    - ablation table from Madhav.
- **AI disclosure (TA: brief is enough):** which assistants were used and for what (code,
  audits, documentation, charts); that every decision was the team's; that the team takes
  responsibility for all of it.
- **CREDITS.md:** the data source, the cited papers (from `sources-and-rationale.md`) and AI
  use.
- **Citations:** check the **seven** on the checklist in `sources-and-rationale.md` before they
  go on a slide. If there isn't time, label unverified ones "cited from memory".

### 4. Zip (Jiyao builds; Suhani submits)

- **Must include:** `data/raw/` and `data/clean/` (course rule), code, tests, docs (with
  `docs/figures/`), `uv.lock`, `data/raw/SHA256SUMS`, `llm/calls.jsonl`, and the README
  commands.
- **Must regenerate the numbers with NO API key:** the LLM part replays from
  `llm/calls.jsonl`.
- **Exclude:** `.venv/`, `mlruns/`, stray `models/<id>/` folders (unless the team decides to
  ship the evaluated bundle).
- **Before submitting:** unzip on a clean folder and run the README commands once.

## Ablation table (Madhav collects; most numbers exist)

| Ablation | Result | Source |
| --- | --- | --- |
| Model complexity (the ladder) | Persistence 4.859 → LightGBM 4.398 test MAE | README test table |
| 3 vs 20 MLP quantile levels | Validation MAE 4.443 → 4.409 | `steps/04-uncertainty.md` |
| Calibration off vs on | Worst staffing-range gap 1.9 → 1.3 points (test) | `staffing/test/calibration.csv` |
| Margin shape (percentage / fixed / size bands / square-root) | Square-root cheapest | QC doc and sources doc |
| Hospital-size input (reverted) | MLP MAE +0.7% | QC doc, decision B |
| Cleaning ablation (`y` vs `y_filled`) | **Not done; listed as a limitation** | — |

## Decisions needed at the next check-in

1. **Confirm the split above.**
2. **LLM model and API key:** whose key is used to generate `llm/calls.jsonl` once?

Settled 2026-11-15: **models in Git.** Only the evaluated bundle `models/658490bf…` is
versioned. The old 3-level bundle and the Windows-only "final test" VS Code task were
removed, and `.gitignore` ignores every other run folder.

## Rules that still apply

- **The team never re-scores test after a change.** `final-test` on the frozen commit only
  reproduces the recorded numbers (graders may run it). Any change followed by a test run is
  tuning on test.
- **Anything newly scored on test** (the monthly baseline) is labelled "added after the test
  run". A baseline involves no fitting, so this tunes nothing.
- **Frozen:** models, features, calibration and cost assumptions.
- **Open:** docs, slides, README, the LLM layer and baselines.
- **Every lead must be able to explain their part in Q&A** (course GenAI policy). Read the
  comments in your files before the talk.
