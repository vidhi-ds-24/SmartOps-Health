# SmartOps-Health — Final report

**06-763 Systems and Toolchains for AI Engineers · Carnegie Mellon University · November 2026**

Jiyao Wang · Madhav Agrawal · Vidhi Kothari · Suhani Ingle

Forecasting next week's hospital bed occupancy, and staffing for the uncertainty.

---

## 1. Problem and data

Nurse staffing is a hospital's biggest controllable cost. Every week, a staffing coordinator
books flexible staff (agency, per diem, overtime) before demand is known, usually by assuming
next week will look like this one. We ask two things. Can a probabilistic one-week-ahead
forecast of occupied inpatient beds beat "same as last week" on weeks and hospitals it never
saw? And can staffing to its uncertainty, at a level set by what each kind of mistake costs,
lower total staffing cost?

**Data.** US HHS, *COVID-19 Reported Patient Impact and Hospital Capacity by Facility*
(healthdata.gov `anag-cw7u`), public domain. The snapshot contains **1,045,406 weekly reports
from 5,172 hospitals**, January 2020 through April 2024. The target is **all-cause** occupied
inpatient beds (`inpatient_beds_used`); models use no COVID or flu counts. The test year
(Jul 2023–Apr 2024) is mostly after the federal COVID emergency ended, so it covers ordinary
operations with a normal respiratory season.

**Cleaning.** HHS suppresses small weekly averages as `−999999` but still reports the weekly
sum and days covered; dividing recovers **80,608** values. Only **5,278 (0.5%)** targets are
truly unknown. The cleaner inserts **9,221** missing hospital-weeks so that `lag1` always
refers to the calendar week before. The forecast table has **968,688 rows**; a 17-check leakage
audit rebuilds every feature from the clean files, returning zero mismatches. Data is never
committed; a SHA-256 manifest verifies the download.

**Splits.** Train 2020-08-02 → 2022-12-25; validation Jan–Jun 2023; test 2023-07-02 →
2024-04-21. An orthogonal hospital split holds out **1,034 hospitals (20%)**, chosen by a hash
of the identifier at seed 42. Held-out hospitals never contribute to fitting or early stopping;
their own past observations remain available as forecast inputs. Both splits are chronological
and deterministic.

## 2. Method

### 2.1 Model ladder

Five models of increasing flexibility, with target, split, inputs and scorer held fixed, so
complexity is the only variable. The target is `change = y − beds_lag1` (predict a correction
to a strong baseline) and the forecast is reconstructed as `max(0, beds_lag1 + change)`.

| # | Model | Role |
|---|---|---|
| 1 | Persistence | Baseline: `next_week = beds_lag1` |
| 2 | Momentum | One no-intercept coefficient on `lag1 − lag2` |
| 3 | Linear | OLS on seven engineered features + one-hot state |
| 4 | LightGBM | Boosted trees, quantile objective α = 0.5 (median) |
| 5 | Quantile MLP | 64→32 ReLU net, state embedding, **20** monotone quantile outputs (p5…p95 in steps of 5, plus **71.4%** — the agency staffing level), trained with mean pinball loss |

The seven features are momentum, a four-week slope, an eight-week mean-reversion distance,
occupancy rate, a holiday flag, a sine/cosine week encoding and state. All official fits use
seed 42 and training weeks of training hospitals only; preprocessors (medians, scalers,
encoders, embeddings) are learned on training rows and frozen before scoring.

### 2.2 Uncertainty and staffing

We judge forecasts by the **decision**, not a proxy. Each week has two costs: a short bed
costs `b` (agency fills the gap) and an idle bed costs `h` (regular nurse paid for empty bed).
The newsvendor rule prescribes staffing to the forecast quantile `b/(b+h)`. We sweep
cost ratios from 1 : 1 to 19 : 1 and report four sourced scenarios: overtime 1.5 : 1, agency
2.5 : 1 (Ban & Rudin, 2019), travel 3 : 1, and a patient-safety stance 9 : 1.

The MLP's raw quantiles under-cover at middle levels. Each quantile gets a **conformalized
quantile-regression** correction (Romano, Patterson & Candès, 2019) learned per hospital-size
band on validation. The comparator baseline is persistence plus a **square-root safety margin**
`k·√(lag1)` (Halfin & Whitt, 1981) — the strongest simple rule we tested, replacing an earlier
percentage-of-beds margin that made the MLP look artificially good on large hospitals.

### 2.3 LLM explanation interface

A coordinator sees "staff for 514 beds next week" and asks *why*. The interface produces 3–5
plain sentences a non-technical reader can act on. Design principle: **code computes, the LLM
only explains.** `facts.py` builds a flat dict of the numbers behind one recommendation; the
LLM is sent the facts and asked for 3–5 sentences under a system prompt that forbids inventing
numbers; `numbers.py` extracts every number from the reply and rejects any not in the facts;
on failure, one retry with offending numbers quoted back; if still failing, a deterministic
`template.py` explanation is used and labelled `template_fallback`. Every live call is logged
to `llm/calls.jsonl` with prompt, provider, model, raw response, usage, timestamp and a
SHA-256 request key. **Default mode is replay**, so graders need no API key. The live run used
Claude Opus 5.5 (Anthropic).

## 3. Results

**One final test run**, on 2026-11-15, from commit `fbb4a5f`, scored exactly once. Every
official model and persistence use the same 165,195 training-hospital test rows and 41,844
unseen-hospital test rows.

| Model | Train-hosp. test MAE | Skill | Unseen-hosp. test MAE | Skill |
|---|---:|---:|---:|---:|
| Persistence | 4.859 | — | 4.734 | — |
| Momentum | 4.747 | 2.3% | 4.629 | 2.2% |
| Linear | 4.668 | 3.9% | 4.548 | 3.9% |
| **LightGBM** | **4.398** | **9.5%** | **4.296** | **9.3%** |
| Quantile MLP (median) | 4.469 | 8.0% | 4.363 | 7.8% |

**Uncertainty.** The MLP's 80% interval covers **80.2%** of training-hospital weeks and
**80.1%** of unseen-hospital weeks; pinball losses p10 / p50 / p90 are 1.130 / 2.235 / 1.067.
After calibration, every staffing level from 50% to 95% holds within **+1.3 points** of its
promise, erring to the safe side (raw MLP was 1.9 points short at mid-levels).

**Staffing cost** (saving vs persistence + square-root margin):

| Cost scenario | Staff to | LightGBM + margin | **Calibrated MLP** | MLP, unseen hosp. |
|---|---|---:|---:|---:|
| 1 : 1 | 50% | 9.5% | 8.0% | 7.9% |
| 1.5 : 1 (overtime) | 60% | 10.4% | 10.3% | 9.6% |
| **2.5 : 1 (agency)** | **71.4%** | 11.5% | **12.6%** | **11.5%** |
| 3 : 1 (travel) | 75% | 11.9% | 13.3% | 12.0% |
| 9 : 1 (safety) | 90% | 13.3% | **17.2%** | 15.4% |

**Headline.** At the agency ratio the calibrated MLP avoids about **$79k/year of
staffing-mismatch cost per average hospital** (BLS May-2024 RN wage $47.32/hr, 1 nurse per 5
patients; a cited proxy, not audited savings). The costlier a shortage, the more the MLP's
uncertainty saves. Where overtime fills gaps (1.5 : 1), LightGBM + margin is as good as the
MLP — point forecast is enough.

**LLM evaluation (30 hand-labelled cases, one live run, Claude Opus 5.5).** Cases picked
deterministically at seed 42, stratified by size × forecast direction × trend. Facts frozen
before any explanation was seen; two labellers wrote expected direction, main driver and
plan-vs-last-week from facts only.

| Check | Result |
|---|---:|
| Number check passed first try (no retry, no fallback) | **30 / 30** |
| Direction confirmed by human reviewer | 7 / 30 |
| Main driver correct | 8 / 30 |
| Unsupported-claim flag raised | 5 / 30 |
| Clarity, LLM explanation (1–3) | **2.07** |
| Clarity, deterministic template (1–3) | **2.27** |

**Deletion test, honest result.** The template was rated as clear in 24 cases and clearer in 6;
the LLM was never rated clearer. On these 30 cases the deterministic template gives the
coordinator the same information at least as clearly, with no API cost. The guardrail (number
check) worked perfectly; explanation quality did not. A next step is a prompt that must open
with the direction and the main driver in words.

## 4. Failure cases and limitations

- **Surge weeks defeat every weekly plan.** In the biggest 5% of swings the MLP's 90% plan
  holds 56% of the time (persistence + margin: 36%); better, but no weekly plan prevents a
  surge shortage. Pair with an on-call or float pool.
- **Very stable hospitals.** 42% of the calmest quarter do better with persistence; any
  predicted change is error when the census doesn't move.
- **Large hospitals before calibration.** Raw MLP 90% coverage was 85.3% at >400-bed
  hospitals. Per-size-band conformal calibration fixes this to 89–91%; under-protection at the
  largest hospitals is an *operational* fairness issue, not just statistical.
- **Hospital-size feature reverted under a pre-set rule.** Adding log-size improved LightGBM
  by 0.2% MAE but worsened the MLP by 0.5–0.7%. The rule set *before* the retrain required
  both improvements; only one landed, so the feature was reverted even though half the result
  looked good.
- **Weekly averages hide daily peaks**, so real shortages are larger than ours. Dollar figures
  are a conservative proxy on cited assumptions, not audited savings.
- **Validation slightly optimistic**: models stopped training on the same validation weeks they
  are scored on. The single test run (Jul 2023–Apr 2024, incl. winter) is the clean judge and
  matches or beats validation on every headline number.
- **Test-set disclosure.** The test period was scored once as a pipeline check and in one
  official run of an earlier model version (MAE 4.414, now superseded). **No model, feature
  or setting was chosen because of those test numbers.** Changes made since came from code
  review (a holiday-flag bug fix) and validation (20-level MLP, conformal calibration). Final
  selection used validation only; the result above is the single final-test run.
- **LLM clarity failure (above)** is reported as a result, not hidden.

## 5. Systems and toolchains

The project rebuilds from a clean clone with four commands and about 10 minutes end-to-end;
the LLM part needs no API key. Environments are reproduced with **uv** (locked `uv.lock`,
Python 3.12). Data is downloaded against a committed `data/raw/SHA256SUMS` and cleaned into
Parquet with **DuckDB**. The feature table is a single Parquet read by every model, so the
ladder's "fair comparison" is enforced at the file level.

Models: **scikit-learn** (linear pipeline), **LightGBM** (native model, saved as `lightgbm.txt`),
**PyTorch** (quantile MLP, saved checkpoint + `manifest.json` with state-to-index map,
hyperparameters, feature order and SHA-256s). **MLflow** tracks every fit under one parent run
per ladder invocation, with child runs per model; score runs are linked to their fits.
Failures produce actual `FAILED` runs, not silent pass. The evaluated bundle
(`models/658490bf…`) is the only one in Git; `.gitignore` excludes every other run folder.

The LLM interface uses the **Anthropic SDK** on Claude Opus 5.5. Live calls append to
`llm/calls.jsonl`; replay (the default) reads from it by SHA-256 request key, so a grader
reproduces every reported LLM number without a key. A `.env` loader keeps keys out of code,
history and env vars.

**Quality gates.** **GitHub Actions** runs `uv sync --locked`, `ruff check`, `ruff format
--check` and `pytest` on every PR and push to main. The repo had **184 tests** passing at the
PR into main. Lints and formatters block merges, and all test-period scoring is gated behind
the single `final-test` command. Charts are written to `docs/figures/` and committed, so the
written doc and the deck quote the same files the code just wrote.

## 6. Contributions

- **Jiyao Wang** — data pipeline and audit: download + SHA-256 verification, cleaner (suppressed-value
  recovery, missing-week insertion, feature table), 17-check leakage audit, clean-machine
  reproduction test, "For graders" README section, submission zip build, data slides.
- **Madhav Agrawal** — model ladder and evaluation: momentum, linear, LightGBM and the shared
  scorer; the monthly-mean validation-only baseline; ablation table; model-ladder slides;
  evaluation-risk disclosure.
- **Vidhi Kothari** — uncertainty, calibration and staffing cost: 20-level quantile MLP,
  per-size-band conformal calibration, newsvendor cost evaluation and the square-root
  comparator, cost and calibration charts, pre-test QC doc, citation check, uncertainty and
  staffing slides, final report assembly.
- **Suhani Ingle** — LLM explanation interface: facts/explain/numbers/template modules, the
  30-case stratified evaluation design, labelling pass with Vidhi as second labeller, the
  single live run with replay logging, human scoring and deletion-test comparison, LLM slide.

Every member reviewed, ran and committed the code they are credited with, and the team takes
responsibility for all of the project's code, results and claims.

## 7. AI assistance disclosure

Generative AI (Claude Code; Anthropic Claude Opus models) was used as an engineering tool, as
the course allows, for drafting code and tests, citation checking, documentation and chart
code. **Every modeling, data and reporting decision was made by the team.** The LLM
*explanation interface* (§2.3) is a project artifact, separate from coding-assistant use; its
calls are all logged in `llm/calls.jsonl` and replayed by graders without a key. Per-member AI
use is listed in [CREDITS.md](../CREDITS.md).

## 8. References (short list; full version in `docs/sources-and-rationale.md` and `CREDITS.md`)

- Ban, G.-Y., & Rudin, C. (2019). The Big Data Newsvendor. *Operations Research* 67(1). — 2.5 : 1 agency ratio; 1 : 5 nurse : patient ratio.
- Halfin, S., & Whitt, W. (1981). Heavy-Traffic Limits for Queues with Many Exponential Servers. *Operations Research* 29(3), 567–588. — square-root safety margin.
- Koenker, R., & Bassett, G. (1978). Regression Quantiles. *Econometrica* 46(1), 33–50. — pinball loss.
- Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized Quantile Regression. arXiv:1905.03222. — the calibration step.
- Needleman, J. et al. (2011). Nurse Staffing and Inpatient Hospital Mortality. *NEJM*. — context for the 9 : 1 safety stance.
- US Bureau of Labor Statistics (2025). *Occupational Employment and Wages — May 2024*. — RN wage $47.32/hour.
- US Fair Labor Standards Act, 29 U.S.C. § 207. — 1.5× overtime rate.
- US HHS, *COVID-19 Reported Patient Impact and Hospital Capacity by Facility* (healthdata.gov `anag-cw7u`). — the data.

---

*Repository:* <https://github.com/vidhi-ds-24/SmartOps-Health> · *Written for Jiyao's edit pass
before the 11/23 11:59 pm submission.*
