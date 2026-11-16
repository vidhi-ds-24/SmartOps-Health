# Sources and rationale

*As of 2026-11-14. Covers the uncertainty and staffing work (`src/smartops/staffing.py`).*

Every outside number and method in the uncertainty and staffing work comes from a source
listed here, with the reason we used it and what it changed in the model. Use it when
building slides, writing the final doc, and answering "where did that number come from?"
in Q&A.

The **Status** column says how far each citation has been checked:

- **Read in full text**: we read the passage ourselves.
- **Secondary**: we only saw it quoted elsewhere.
- **From memory**: a standard reference, cited without opening it.

Anything other than "read in full text" must be checked before it goes on a slide (see
[Before the slides](#before-the-slides-citations-to-verify)).

## At a glance

| Source | What we took from it | Where it lives in the project | Status |
| --- | --- | --- | --- |
| Newsvendor model (classic operations research) | Staff to the b/(b+h) quantile of the forecast | `critical_ratio()` in `staffing.py` | Standard result; any OR textbook |
| [Ban & Rudin (2019), *Operations Research*](https://lbsresearch.london.edu/id/eprint/966/1/BanRudin_BDNV_FINAL-onlineversion.pdf) | Agency nurse = 2.5x regular cost; 1 nurse per 5 patients; ER staffing as a newsvendor | `AGENCY_MULTIPLE`, `PATIENTS_PER_NURSE` | Read in full text (Section 5) |
| [29 U.S.C. § 207](https://www.law.cornell.edu/uscode/text/29/207) (Fair Labor Standards Act); [DOL Fact Sheet 17N](https://www.dol.gov/agencies/whd/fact-sheets/17n-overtime-nurses) | Overtime at "not less than one and one-half times the regular rate"; §207(j) lets hospitals use 8 hours a day / 80 hours in 14 days | Cost-ratio scenario 1.5 : 1 | **Verified** (statute text, 2026-11-15) |
| [CEPR travel-nurse pay analysis](https://cepr.net/?p=13101); [Advisory Board, Dec 2022](https://www.advisory.com/daily-briefing/2022/12/20/travel-nurse-pay) | Pandemic travel-nurse pay about 3x staff pay | Cost-ratio scenario 3 : 1 | Secondary; not peer reviewed |
| [Needleman et al. (2011), *NEJM*](https://www.nmlegis.gov/handouts/LHHS%20081312%20Item%200%20NEJM%20Nurse%20Staffing.pdf) | Under-target RN staffing linked to higher mortality | Patient-safety scenario 9 : 1 (judgement, no dollar figure) | Secondary |
| [BLS OEWS, RN wages (SOC 29-1141)](https://www.bls.gov/oes/current/oes291141.htm) | Mean RN wage $47.32/hour (May 2024) | `RN_HOURLY_WAGE_USD` | **Partly verified:** the BLS API's current release (May 2025) gives $48.76/hour; the May 2024 value is from secondary sites (BLS blocks automated access) |
| [Halfin & Whitt (1981), "Heavy-Traffic Limits for Queues with Many Exponential Servers", *Operations Research* 29(3), 567–588](https://doi.org/10.1287/opre.29.3.567) | Square-root staffing: safety capacity grows with the square root of load | Main comparator margin in `staffing.py` | **Verified** (Crossref, 2026-11-15) |
| [Koenker & Bassett (1978), "Regression Quantiles", *Econometrica* 46(1), 33–50](https://doi.org/10.2307/1913643) | Quantile regression and the pinball loss | The MLP's training loss in `ladder_models.py` | **Verified** (Crossref, 2026-11-15) |
| [Romano, Patterson & Candès (2019), "Conformalized Quantile Regression", arXiv:1905.03222](https://arxiv.org/abs/1905.03222) | Shift each predicted quantile by its observed miss on held-out rows | `calibrate_mlp_level()` in `staffing.py` | **Verified** (arXiv page: title, authors, 2019; venue not checked, so cite as arXiv) |
| [Green, Savin & Savva (2013), *Management Science*](https://pubsonline.informs.org/doi/10.1287/mnsc.2013.1713) | Nurse staffing as a newsvendor ("Nursevendor") | Related work only; no numbers used | Paywalled; not read |

## Staffing decision: the newsvendor rule and the 2.5 : 1 cost ratio

We judge a forecast's staffing value by total cost, using the newsvendor rule with Ban &
Rudin's published cost ratio. At 2.5 : 1 this means staffing to the 71st percentile of the
forecast.

**What it is.** Each week a hospital can make two mistakes:

- **Short** (more patients than planned): costs b per bed, because agency nurses fill the gap.
- **Idle** (fewer patients than planned): costs h per bed, because regular nurses are paid for empty beds.

The cheapest plan is the forecast quantile at the critical ratio:

```math
r^{*} = \frac{b}{b+h}, \qquad b = 2.5,\; h = 1 \;\Rightarrow\; r^{*} = \frac{2.5}{3.5} \approx 0.714
```

**Where the 2.5 comes from.** [Ban & Rudin (2019)](https://lbsresearch.london.edu/id/eprint/966/1/BanRudin_BDNV_FINAL-onlineversion.pdf),
Section 5, staff a UK emergency room as a newsvendor. They assume "the hourly wage of an
agency nurse is 2.5 times that of a regular nurse ... our assumption is a modest estimate".

We use their formula exactly (b = 2.5, h = 1) because it is citable. A total-cost version,
in which being short costs only the extra above the regular rate, would give 1.5 : 1 (the
60th percentile). We note it as an alternative, not our main result.

**Why we needed it.** The original staffing check asked only "does the MLP run short less
often than persistence plus a fixed margin?". Both rules aim at about 10% shortfalls, so
that comparison was close to a coin flip (10.3% vs 9.8% on test). It also ignored that the
MLP ran short by half as many beds and left about 12% fewer beds idle.

**How it makes the model better.** It turns the MLP's uncertainty into a decision a staffing
coordinator can act on: one number per hospital-week. It also gives every model one fair
score, cost, that counts both mistakes.

It is implemented in `critical_ratio()` and `staffing_cost()` in `src/smartops/staffing.py`.
A test simulates 200,000 weeks and confirms that the 71st percentile beats staffing 10
points lower, 10 points higher, or at the median.

## Cost-ratio scenarios: why we sweep instead of picking one number

The true short-to-idle cost differs by hospital and year. So we test a range of ratios and
mark four sourced scenarios on the curve, which shows where the MLP starts beating the
baseline.

| Scenario | Short : idle | Staff to the forecast's | Source | Why it is on the curve |
| --- | --- | --- | --- | --- |
| Gap covered by staff overtime | 1.5 : 1 | 60th percentile | [US DOL Fact Sheet 17N](https://www.dol.gov/agencies/whd/fact-sheets/17n-overtime-nurses): hourly RNs get overtime, paid at 1.5x | Cheapest realistic way to cover a shortfall |
| Gap covered by agency nurses | 2.5 : 1 | 71st | [Ban & Rudin (2019)](https://lbsresearch.london.edu/id/eprint/966/1/BanRudin_BDNV_FINAL-onlineversion.pdf) | Our main, published assumption |
| Pandemic-peak travel nurses | about 3 : 1 | 75th | [Advisory Board](https://www.advisory.com/daily-briefing/2022/12/20/travel-nurse-pay): about $150/hr in winter 2022, roughly 3x staff pay; [CEPR](https://cepr.net/?p=13101): weekly travel pay peaked 148% above staff pay | Our data covers 2020-2024, including that peak |
| Patient-safety stance | 9 : 1 | 90th | [Needleman et al. (2011)](https://www.nmlegis.gov/handouts/LHHS%20081312%20Item%200%20NEJM%20Nurse%20Staffing.pdf): under-target RN staffing linked to higher mortality | A judgement call, not a price; it is what the MLP's p90 does today |

**How it helps.**

- A single number would make our conclusion depend on one contestable assumption. The sweep
  shows whether the result holds across every plausible ratio.
- The break-even point tells a hospital when the model is worth using.
- The published models staff near the 70th percentile, so our earlier p90-only check was a
  stricter stance than the literature takes.

## Turning beds into dollars

One occupied bed costs about $1,590 a week to staff with regular nurses. We use this only to
express results in dollars; it can never change which model wins.

```math
\text{cost per bed-week} = \frac{168 \text{ hours}}{5 \text{ patients per nurse}} \times \$47.32 \text{ per hour} \approx \$1{,}590
```

- **168 hours:** an occupied bed needs nursing around the clock (24 x 7).
- **5 patients per nurse:** the ratio [Ban & Rudin (2019)](https://lbsresearch.london.edu/id/eprint/966/1/BanRudin_BDNV_FINAL-onlineversion.pdf)
  assume.
- **$47.32 per hour:** US registered nurse mean wage, BLS Occupational Employment and Wage
  Statistics, May 2024 ($98,430 a year / 2,080 hours), from
  [secondary sites](https://bls-wages.pages.dev/occupation/registered-nurses/). The BLS public
  API's current release (May 2025) gives **$48.76/hour ($101,420/year)**. Using it would raise
  every dollar figure by about 3% (e.g. $79k → $82k a year); percentages and model rankings are
  unaffected. We keep $47.32 because results were frozen before the check.

**Why it cannot change the winner.** The conversion multiplies short and idle costs by the
same factor, so every model's cost is scaled equally. Bed-weeks answer "which model is
better"; dollars answer "how much is it worth", for slides and interviews.

It is a deliberate proxy that ignores shift granularity, skill mix and benefits. It is
implemented in `bed_week_cost_usd()` in `staffing.py`.

## A fair baseline: square-root staffing

The comparator is "forecast plus a safety margin that grows with the square root of hospital
size", the classic square-root staffing rule. It was the strongest simple rule we tested, so
beating it means something.

**What it is.** [Halfin & Whitt (1981)](https://pubsonline.informs.org/doi/10.1287/opre.29.3.567)
showed that a service system with load R needs safety capacity proportional to the square
root of R, not to R itself. A bed census behaves roughly like a count of patients, whose
week-to-week swings also grow with the square root of its size.

The margin is k x sqrt(last week's beds), with one number k per staffing level. It is
learned from forecast errors on half of the training hospitals, and every model is scored on
the other half.

**Why we needed it.** We first tried a margin set as a percentage of last week's beds. Small
hospitals swing a lot in percentage terms (going from 3 to 5 beds is +67%). So one shared
percentage, about 20% at the 90th percentile, made large hospitals hugely over-staffed.
Against that weak baseline the MLP looked 55% cheaper, an artifact we rejected.

The table shows cost at the 90th-percentile staffing level for persistence plus each margin
shape (validation, held-out half of training hospitals; lower is better):

| Margin shape | Cost (idle-bed-weeks per hospital-week) | Verdict |
| --- | --- | --- |
| Percentage of last week's beds | 24.2 | Rejected: over-staffs large hospitals |
| Fixed number of beds (README's original 7.3) | 15.7 | Too big for small hospitals |
| Separate margin per size band (10 bands) | 12.7 | Kept as robustness check |
| **Square root of beds** | **12.6** | **Main comparator** |

**How it makes the result better.** It makes the claim honest. On validation (preliminary,
2026-11-15, 20-level calibrated MLP; scored training hospitals):

- At the agency level (2.5 : 1), the calibrated MLP is 11.3% cheaper than the square-root
  baseline, and LightGBM plus the same margin is 10.0% cheaper.
- At 9 : 1, the figures are 16.9% and 12.3%. The MLP's edge grows as shortages get costlier;
  below about 2 : 1, LightGBM plus a margin is as good or slightly better.
- The size-band check agrees within a point, so the result does not hinge on the
  square-root assumption.

The margin-shape table above was measured on 2026-11-14, before Madhav's final model update.
The 11-15 rerun re-checked only square root against size bands; square root still wins
(by 0.1 to 0.7 points). The percentage and fixed-bed shapes were not rerun.

It is implemented as `learn_margin()` and `margin_plan()` in `staffing.py`.

## Calibrating the MLP: conformalized quantile regression

The MLP's 20 levels are each shifted by a small correction learned on the calibration
hospitals, so every level holds as often as it promises. In the staffing range (50% to 95%),
the worst miss drops from 3.0 points to 0.6 points, and it holds within each hospital-size band
(validation, 2026-11-15).

**What it is.** [Romano, Patterson & Candès (2019)](https://arxiv.org/abs/1905.03222)
(verified on arXiv) calibrate a quantile model on rows it never trained on. For each
level, they measure how far actual values landed above the predicted quantile and shift the
quantile by that amount. We learn **one correction per hospital-size band** (10 bands by
last week's beds), with the same function and on the same calibration hospitals as the
comparators' margins.

A single square-root-scaled correction was tried first. It was right on average but wrong by
size: the 90% plan covered 92.6% of weeks at hospitals of ≤10 beds and 85.3% at hospitals of
>400 beds. Per band, every size is 89.4–90.5% (see `qc-and-business-implications.md`).

**Why we needed it.** Before calibration, the levels between 45% and 85% ran 1 to 3 points
short. For example, the agency level (71.4%) covered only 69.3% of weeks, so a coordinator
staffing to it would run short slightly more often than promised.

**How it makes the model better.**

- It makes the promise in each staffing plan true, for small and large hospitals alike.
- It treats the MLP like the comparators: every plan gets a correction learned on the same
  rows.
- Savings rise slightly, mostly at high levels (9 : 1 goes from 16.0% raw to 16.9%
  calibrated). The main value is honesty.

## Methods underneath the models

Two standard forecasting ideas sit under the whole ladder: the pinball loss that trains the
MLP's quantiles, and the persistence baseline every model is scored against.

**Pinball (quantile) loss, Koenker & Bassett (1978), *Econometrica*** (verified). For a
target quantile q and error e = actual - prediction, the loss is max(q x e, (q - 1) x e).

- At q = 0.9, under-predicting costs 9 times more than over-predicting, so the model learns
  a 90th percentile, not an average.
- This is what lets the MLP output p10/p50/p90 in one network, and the full 5th-95th ladder
  after retraining.
- It connects directly to the newsvendor: the pinball loss at q is the newsvendor cost at
  critical ratio q, so training and decision use the same yardstick.

**Persistence baseline and skill score** (standard forecasting practice, e.g. Hyndman &
Athanasopoulos, *Forecasting: Principles and Practice*; from memory).

- "Next week = this week" is the baseline to beat.
- Skill = 1 - model MAE / persistence MAE, on identical rows.
- Persistence is hard to beat here because occupancy changes far less week to week than it
  differs between hospitals. That is why the ladder predicts the change from last week
  rather than the bed count.

## Citation check (done 2026-11-15)

Checked against the source, or against the official registry when the publisher blocks
automated access:

- [x] **Halfin & Whitt (1981):** title, journal, volume 29(3) and pages 567–588 confirmed via
      Crossref.
- [x] **Koenker & Bassett (1978):** "Regression Quantiles", *Econometrica* 46(1), 33–50,
      confirmed via Crossref.
- [x] **Romano, Patterson & Candès (2019):** title, authors and year confirmed on arXiv. The
      venue was not confirmed, so cite it as arXiv:1905.03222.
- [x] **Overtime 1.5x:** confirmed in the statute text, 29 U.S.C. § 207(a)(1) and (j).
- [x] **California Title 22:** dropped. It was never verified, and Ban & Rudin already
      justifies the 1 : 5 ratio.
- [~] **BLS wage:** the current official figure is $48.76/hour (May 2025, BLS API). The $47.32
      (May 2024) used in the frozen results could only be confirmed via secondary sites.
      Dollar figures may be about 3% low; say so if asked.
- [x] **Travel-nurse figures:** label them "industry reports" on any slide; they are not peer
      reviewed.
- [x] **Ban & Rudin (2019):** read in full earlier (Section 5).

Some numbers in this file are from validation and are labelled as such. Final results are from
the single test run; see the README and `docs/steps/04-uncertainty.md`.
