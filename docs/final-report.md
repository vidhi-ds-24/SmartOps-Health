# SmartOps-Health: Final report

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
lower total staffing cost? **Answer:** the forecast is only modestly better (**9.5%** lower
error), but its uncertainty is predictable, and staffing to it cuts staffing-mismatch cost by
**12.6%** at agency-nurse prices.

**Data.** US HHS, *COVID-19 Reported Patient Impact and Hospital Capacity by Facility*
(healthdata.gov `anag-cw7u`, public domain): **1,045,406 weekly reports from 5,172 hospitals**
across 56 states and territories, 2020 to April 2024, pinned by a committed SHA-256. Despite the name, the target is **all-cause**
occupied inpatient beds (`inpatient_beds_used`), steady near 510,000 a week nationally; COVID-19
was 28% of beds at the January 2022 peak and about 2% in the test period (Figure A1). Models use
no COVID or flu counts. `uv run smartops data` downloads, verifies, ingests with DuckDB (a check
that every CSV record became a row) and cleans to Parquet; every count below is written to
`data/clean/counts.json`.

*Table 1. What arrived and what survived.*

| Step (target = occupied inpatient beds) | Rows |
|---|---:|
| Reports arrived | 1,045,406 |
| − weeks before 2020-08-02 (kept only as lag history) | −80,759 |
| − target not reported | −4,636 |
| − target suppressed and unrecoverable | −4,358 |
| **= usable target: 880,770 measured + 74,883 recovered** | **955,653** |

**Three cleaning decisions.**
(1) *Recover, don't drop.* HHS hides small weekly averages as `−999999` but usually still
publishes the weekly sum and days covered; sum ÷ days recovers **80,608 of 85,886** suppressed
targets (no row off by more than 0.06), leaving only **5,278 (0.5%)** truly unknown. Measured and
recovered values carry a status column and never share a column with the midpoint fill.
(2) *Flag, never delete.* 4,475 over-capacity reports, 60,752 partial-week reports and 39,492
later corrected by HHS are kept and flagged: an over-capacity week is real demand, exactly the
week that strains staffing. (3) *A complete weekly grid.* 1,501 hospitals skip weeks, so we
insert **9,221** empty hospital-weeks and the feature step refuses to run unless every lag step is
exactly 7 days.

**Splits.** One shared table of **968,688 forecast rows** read by every model. Time split on the
target week: train 2020-08-02 → 2022-12-25; validation Jan–Jun 2023; test 2023-07-02 →
2024-04-21 (mostly after the COVID emergency ended, with a normal respiratory season). An
orthogonal hospital split holds out **1,034 hospitals (20%)** by a seeded hash, leaving 4,138
for fitting; the held-out hospitals never contribute to fitting or early stopping, though their
own past occupancy is still available to them as forecast history. A shuffled split would leak, because adjacent weeks of
one hospital are nearly identical.

## 2. Method

### 2.1 Model ladder

Five models of increasing flexibility, with target, split, inputs and scorer held fixed, so
complexity is the only variable. Each predicts `change = y − beds_lag1` and the forecast is
`max(0, beds_lag1 + change)`.

| # | Model | Role |
|---|---|---|
| 1 | Persistence | Baseline: `next_week = beds_lag1` |
| 2 | Momentum | One no-intercept coefficient on `lag1 − lag2` |
| 3 | Linear | OLS on seven engineered features + one-hot state |
| 4 | LightGBM | Boosted trees, quantile objective α = 0.5 (median); learning rate 0.03, 31 leaves, early stopping with patience 100 |
| 5 | Quantile MLP | 64→32 ReLU net with dropout 0.1, state embedding, **20** monotone quantile outputs (p5…p95 plus **71.4%**, the agency staffing level), mean pinball loss |

Features: momentum, four-week slope, eight-week mean-reversion distance, occupancy rate, holiday
flag, sine/cosine week, state. Fits use seed 42 and training weeks of training hospitals only;
preprocessors are learned on training rows and frozen before scoring. Persistence misses by
4.75 beds on validation (hospitals average 106 occupied beds, median 35), and seasonal naive by
12.40. A four-week-mean baseline, added after the TA check-in, misses by **4.92** against
persistence's **4.78** on the rows where both are defined (unseen hospitals: 4.79 vs 4.71), so
even the monthly comparator loses to "same as last week" and persistence is the bar. The
MLP began as a three-output model (p10/p50/p90) and was widened in place to the 20 levels the
staffing rule needs, reaching **4.409** validation MAE with no loss of accuracy.

### 2.2 Uncertainty and staffing

We judge forecasts by the **decision**. A short bed costs `b` (agency fills the gap), an idle
bed costs `h`; the newsvendor rule staffs to the forecast quantile `b/(b+h)`. We sweep ratios
1 : 1 to 19 : 1 and mark three sourced scenarios: overtime 1.5 : 1, agency 2.5 : 1 (Ban &
Rudin, 2019) and a patient-safety stance 9 : 1. The sweep steps in 5% quantile increments, so
intermediate ratios such as 3 : 1 are grid points (the ratio implied by the 75th percentile)
rather than prices we claim a source for. The MLP's quantiles get a per-size-band
**conformalized quantile-regression** correction (Romano et al., 2019) learned on validation.
The comparator is persistence plus a **square-root safety margin** `k·√(lag1)`, fit on
validation: an M/M/s queue needs `s = R + β·√R` servers to hold its service level, so safety
capacity grows with `√R`, not with load (Halfin & Whitt, 1981). Pass checks were fixed in
advance: ≥3% lower error than persistence, a gain on unseen hospitals, a win at over half of
hospitals, and 80% intervals covering 77–83% of weeks. Momentum fails the first of these (its
2.3% test skill is below the 3% bar) and is reported as a rung that did not earn its place.

### 2.3 How the data shaped the model, and how the plan changed

- **The grid makes the lags true.** Momentum and slope are differences of lags; with skipped
  weeks they would mix one- and two-week gaps. A 17-check leakage audit rebuilds every input from
  the clean files: **0 mismatches on all 968,688 rows**.
- **Recovery keeps small hospitals.** HHS hides only small values, so dropping suppressed targets
  would have removed 8.2% of reports, all low-census weeks; recovery leaves 0.5% unknown.
- **That √ scaling shaped the decision.** At the 90% level the square-root margin costs
  **12.60** idle-bed-weeks per hospital-week against **12.69** for a separate margin per
  hospital-size band (validation, training hospitals; **12.72** vs **12.85** on test), so the
  simpler shape is also the better one. Percentage-of-beds and fixed-bed margins were tried
  and rejected early (the first over-staffs large hospitals, the second is too coarse for
  small ones), and calibration had to be done per size band for the same scaling reason.

**Plan vs actual.** At the 11/11 check-in the professor and TA warned that one week ahead may not
beat persistence and suggested the rate of change and a monthly horizon. We reframed the question
as "when are weekly changes predictable?" and fixed pass checks in advance; the rate of change
became the momentum rung (φ ≈ −0.15: a 10-bed rise predicts a 1.5-bed pullback); the monthly
horizon was cut, for time, to the monthly-mean baseline. **Dead ends:** (1) the original staffing
check, how often each plan ran short at p90, was a coin flip (10.3% vs 9.8%) that ignored the size
of mistakes, so we built the cost evaluation; (2) a percentage-of-beds margin made the MLP look
55% cheaper only because it over-staffed large hospitals, so we switched to the square-root rule;
(3) log hospital size improved LightGBM by 0.2% but worsened the MLP by 0.5–0.7%; a keep-or-revert
rule written before the retrain required both, so we reverted it.

### 2.4 LLM explanation interface

A coordinator sees "staff for 514 beds next week" and asks *why*. Design principle: **code
computes, the LLM only explains.** `facts.py` builds the numbers behind one recommendation; the
LLM writes 3–5 plain sentences under a prompt that forbids new numbers; `numbers.py` rejects any
number not in the facts, with one retry and then a deterministic `template.py` fallback. Every
live call is logged to `llm/calls.jsonl` (all 37 to Anthropic `claude-opus-5-5` on 2026-11-16),
and **replay is the default**, so graders need no API key.

## 3. Results

**One final test run**, on 2026-11-15, from commit `fbb4a5f`, scored once on 165,195
training-hospital and 41,844 unseen-hospital test rows.

*Table 2. Test MAE (beds per hospital-week); skill = error reduction vs persistence.*

| Model | Train-hosp. MAE | Skill | Unseen-hosp. MAE | Skill |
|---|---:|---:|---:|---:|
| Persistence | 4.859 | n/a | 4.734 | n/a |
| Momentum | 4.747 | 2.3% | 4.629 | 2.2% |
| Linear | 4.668 | 3.9% | 4.548 | 3.9% |
| **LightGBM** | **4.398** | **9.5%** | **4.296** | **9.3%** |
| Quantile MLP (median) | 4.469 | 8.0% | 4.363 | 7.8% |

**Uncertainty.** The MLP's 80% interval covers **80.2%** of training-hospital and **80.1%** of
unseen-hospital weeks. After calibration every staffing level from 50% to 95% holds within
**+1.3 points** of its promise, erring to the safe side (raw MLP was 1.9 points short; Figure A3).

*Table 3. Test staffing-mismatch cost saved vs persistence + square-root margin.*

| Cost scenario | Staff to | LightGBM + margin | **Calibrated MLP** | MLP, unseen hosp. |
|---|---|---:|---:|---:|
| 1 : 1 | 50% | 9.5% | 8.0% | 7.9% |
| 1.5 : 1 (overtime) | 60% | 10.4% | 10.3% | 9.6% |
| **2.5 : 1 (agency)** | **71.4%** | 11.5% | **12.6%** | **11.5%** |
| 3 : 1 | 75% | 11.9% | 13.3% | 12.0% |
| 9 : 1 (safety) | 90% | 13.3% | **17.2%** | 15.4% |

At the agency ratio the calibrated MLP avoids about **$79k/year of staffing-mismatch cost per
average hospital** (BLS May-2024 RN wage $47.32/hr, 1 nurse per 5 patients; a cited proxy, not
audited savings). The costlier a shortage, the more the uncertainty saves (Figure A2); where
overtime fills gaps (1.5 : 1) LightGBM + margin is as good, so a point forecast is enough.

**LLM evaluation (30 hand-labelled cases, one live run).** Cases were picked at seed 42,
stratified by size × direction × trend; facts were frozen and two labellers wrote the expected
direction and main driver before seeing any explanation. The number check passed first try in
**30/30**; the reviewer confirmed the direction in 7/30 and the main driver in 8/30; 5/30 raised
an unsupported-claim flag; mean clarity (1–3) was **2.07 for the LLM vs 2.27 for the template**.
**Deletion test:** the template was rated as clear in 24 cases and clearer in 6, and the LLM was
never clearer. The guardrail worked; explanation quality did not, so on these cases the template
gives the coordinator the same information at no API cost. A next step is a prompt that must
open with the direction and main driver in words.

## 4. Failure cases and limitations

- **Surge weeks defeat every weekly plan.** In the biggest 5% of swings the MLP's 90% plan holds
  56% of the time (persistence + margin: 36%); hospitals still need an on-call or float pool.
  The model is insurance against swings rather than foresight: across the biggest 10% of swings
  its staffing is 21–22% cheaper than the baseline, about a fifth off the weeks that hurt most,
  but it cannot see a shock coming.
- **Very stable hospitals.** 42% of the calmest quarter do better with persistence; any predicted
  change is error when the census doesn't move.
- **Large hospitals before calibration.** Raw 90% coverage was 85.3% at >400-bed hospitals;
  per-size-band calibration brings it to 89–91%. Under-protecting the largest hospitals is an
  operational fairness issue, not just a statistical one.
- **The value is concentrated, so deployment should be too.** 77% of the dollar saving comes
  from hospitals of more than 50 beds; a 400+-bed hospital avoids roughly $250k a year under our
  cost assumptions and a 10-bed hospital about $20k, most of which disappears once staff are
  counted in whole nurses.
- **Calibration drifts with the season.** On validation the agency-level plan covered only
  66–68% of weeks in February–March instead of its promised 71%, so the correction should be
  relearned each season: a cheap step, since it is one number per hospital-size band.
- **Weekly averages hide daily peaks**, so real shortages are larger than ours; dollar figures
  are a conservative proxy.
- **Test-set disclosure.** The test period was scored once as a pipeline check and once by an
  earlier model version (MAE 4.414, superseded). No model, feature or setting was chosen from
  those numbers; later changes came from code review (a holiday-flag fix) and validation.
  Validation is slightly optimistic (early stopping used it); the single test run matches or
  beats it on every headline number.

## 5. Systems and toolchains

The project rebuilds from a clean clone in about 10 minutes with no API key, and
`scripts/reproduce.py` runs that pipeline end to end and re-checks every headline number in
this report and the talk against the files it has just regenerated. **uv** pins the environment (`uv.lock`, Python 3.12);
data is downloaded against a committed SHA-256, cleaned into Parquet with **DuckDB**, and never
committed. One Parquet feature table feeds every model, so the ladder's fair comparison is
enforced at the file level.

Models use **scikit-learn** (linear), **LightGBM** and **PyTorch** (an MLP checkpoint plus a
`manifest.json` recording the state map, hyperparameters, feature order and SHA-256s).
**MLflow** tracks each fit under one parent run per ladder invocation, with child runs per
model and failures recorded as `FAILED`. The LLM layer uses the **Anthropic SDK**; replay reads
`llm/calls.jsonl` by SHA-256 request key, and a `.env` loader keeps keys out of history.
**GitHub Actions** runs `uv sync --locked`, `ruff` and `pytest` (**184 tests**) on every pull
request; all test-period scoring is gated behind the single `final-test` command.

**Where a course practice changed the result.** Three cases, none hypothetical. (1) *Validation
discipline caught an inflated claim.* Our first safety margin was a percentage of beds, which
made the MLP look 55% cheaper than the baseline; because nothing reaches test before validation
agrees, we found this was an artifact of over-staffing large hospitals, replaced it with the
square-root margin, and the honest figure became 12.6%. (2) *A pre-registered rule overrode a
result we liked.* A keep-or-revert rule written before the retrain required a log hospital-size
feature to improve both models; it helped LightGBM by 0.2% but cost the MLP 0.5–0.7%, so we
reverted it. (3) *Data validation refused bad input.* The feature step raises unless every lag
step is exactly 7 days, which is why 9,221 missing hospital-weeks were inserted rather than
silently differenced across gaps, and the 17-check leakage audit then rebuilt every input from
the clean files and matched on all 968,688 rows. Version control carried all of this: each part
was built on its own branch and merged only after a teammate's review and a green CI run.

## 6. Contributions (not counted toward the page limit)

- **Jiyao Wang**, data pipeline and audit: download + SHA-256 verification, cleaner
  (suppressed-value recovery, missing-week insertion, feature table), 17-check leakage audit,
  clean-machine reproduction test, "For graders" README section, submission zip build, data
  slides.
- **Madhav Agrawal**, model ladder and evaluation: momentum, linear, LightGBM and the shared
  scorer; the monthly-mean validation-only baseline; ablation table; model-ladder slides;
  evaluation-risk disclosure.
- **Vidhi Kothari**, project planning and scoping, and the uncertainty work. Scoped the
  project against the course requirements, set the work split and schedule, and wrote the
  written build specs the LLM interface and the monthly-mean baseline were implemented from,
  plus the keep-or-revert rules applied before each experiment. Built the 20-level quantile
  MLP, per-size-band conformal calibration, the newsvendor cost evaluation and the square-root
  comparator, and the cost and calibration charts; ran the pre-test QC and the citation check;
  assembled this report.
- **Suhani Ingle**, LLM explanation interface: facts/explain/numbers/template modules, the
  30-case stratified evaluation design, labelling pass with Vidhi as second labeller, the
  single live run with replay logging, human scoring and deletion-test comparison, LLM slide.

Every member reviewed, ran and committed the code they are credited with, and the team takes
responsibility for all of the project's code, results and claims.

**AI assistance.** Generative AI was used as an engineering tool, as the course allows, to
draft code and tests and to check citations. Every modeling, data and reporting decision was
made by the team, and each member reviewed, ran and committed the code they are credited with.
The LLM explanation interface (§2.4) is a project artifact, separate from this use.

| Member | Assistant | Used for |
|---|---|---|
| Jiyao Wang | Claude Code (Anthropic Claude Opus) | Data-pipeline code and tests; reproduction test; zip build. |
| Madhav Agrawal | Codex (OpenAI) | Model-ladder and evaluation-harness code; monthly-mean baseline; audits. |
| Vidhi Kothari | Claude Code (Anthropic Claude Opus) | Uncertainty and staffing code and tests; macOS deadlock diagnosis; citation checking. |
| Suhani Ingle | Claude Code (Anthropic) | Drafting code and tests for the LLM interface, numerical verification, replay logging, debugging, and documentation. Suhani made every implementation decision and reviewed, ran, and committed the code. |

## 7. References

- Ban, G.-Y., & Rudin, C. (2019). The Big Data Newsvendor: Practical Insights from Machine Learning. *Operations Research* 67(1), 90–108. doi:10.1287/opre.2018.1757. Used for: the 2.5 : 1 agency-nurse cost ratio and the 1 : 5 nurse-to-patient ratio.
- Halfin, S., & Whitt, W. (1981). Heavy-Traffic Limits for Queues with Many Exponential Servers. *Operations Research* 29(3), 567–588. doi:10.1287/opre.29.3.567. Used for: the square-root safety margin (§2.2).
- Koenker, R., & Bassett, G. (1978). Regression Quantiles. *Econometrica* 46(1), 33–50. doi:10.2307/1913643. Used for: the pinball loss, the MLP's training objective.
- Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems* 32 (NeurIPS 2019), 3543–3553. arXiv:1905.03222. Used for: the per-size-band calibration step.
- Needleman, J., Buerhaus, P., Pankratz, V. S., Leibson, C. L., Stevens, S. R., & Harris, M. (2011). Nurse Staffing and Inpatient Hospital Mortality. *New England Journal of Medicine* 364(11), 1037–1045. doi:10.1056/NEJMsa1001025. Used as context for the 9 : 1 patient-safety stance.
- US Bureau of Labor Statistics (2025, April 2). *Occupational Employment and Wages, May 2024* (news release). Used for: the RN mean wage of $47.32/hour, only to express results in dollars.
- US Fair Labor Standards Act, 29 U.S.C. § 207(a)(1), (j). Used for: the 1.5× overtime rate.
- US Department of Health and Human Services. *COVID-19 Reported Patient Impact and Hospital Capacity by Facility* (healthdata.gov `anag-cw7u`). Public domain. Used for: the data; the exact snapshot is pinned by a committed SHA-256.

Code repository: <https://github.com/vidhi-ds-24/SmartOps-Health>

## Appendix: figures (not counted toward the page limit)

Every chart is written by committed code (`staffing_charts.py` for A2–A5,
`make_data_figure.py` for A1), so the figures, the report and the deck all quote the same
files. A2 and A3 are the test-period results referenced in §3; A4 and A5 are their validation
counterparts, which are what the team saw while choosing margins and calibration.

![Figure A1](figures/data_beds_weekly.png)

*Figure A1. Occupied inpatient beds summed over all reporting hospitals, 2020 to April 2024,
with the train / validation / test time split marked. The target is all-cause occupancy; the
COVID-19 share peaked near 28% in January 2022 and ran about 2% through the test period.*

![Figure A2](figures/test_cost_saving.png)

*Figure A2. Test period (Jul 2023 – Apr 2024). Staffing-mismatch cost saved against the
persistence + square-root-margin baseline, swept across short : idle cost ratios from 1 : 1 to
19 : 1, for training hospitals (left) and unseen hospitals (right); the three sourced scenarios
are marked on each axis. The calibrated quantile MLP overtakes LightGBM + margin at roughly
2 : 1, and its lead widens as shortages get costlier: 20% versus 14% at 19 : 1 on training
hospitals, 18% versus 12% on unseen ones. Below about 2 : 1 the ordering reverses, which is why
§3 reports a point forecast as sufficient in the overtime scenario.*

![Figure A3](figures/test_calibration.png)

*Figure A3. Test period. Calibration gap (observed minus intended coverage, in percentage
points) at each of the MLP's 20 quantile levels, raw against per-size-band conformal
calibration, with the 50–95% staffing range shaded. Zero means a level holds exactly as often
as it promises. In the staffing range the raw model's worst level runs 1.9 points short on both
hospital groups, while the calibrated model's worst level sits 1.1 points (training) and 1.3
points (unseen) above its promise: the correction removes the shortfall and leaves a small
conservative bias.*

![Figure A4](figures/validation_cost_saving.png)

*Figure A4. The same cost sweep on validation (preliminary, before the final retrain). Margins
and calibration are learned on validation, so this is the evidence the team acted on; the test
result in Figure A2 matches or exceeds it at every level through 80%, including the agency level
the headline uses, and runs up to 1.5 points below it at the costliest ratios.*

![Figure A5](figures/validation_calibration.png)

*Figure A5. Calibration gap on validation (preliminary). Raw quantiles run up to 3.0 points
short inside the staffing range at training hospitals and 2.8 points short at unseen hospitals;
per-size-band calibration pulls the worst level to 0.5 and 0.6 points respectively. This is the
diagnostic that motivated calibrating per size band rather than once overall.*
