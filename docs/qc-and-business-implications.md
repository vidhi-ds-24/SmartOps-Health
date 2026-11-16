# Pre-test quality check and business implications

*2026-11-15. Every number here is from the **validation** period (Jan–Jun 2023). The test
period was not opened for any of this. Written so the slides and the final write-up can quote it.*

## Why this project matters (the one-paragraph "why")

Nurse staffing is a hospital's biggest controllable cost. Every week, a staffing coordinator
decides how many flexible staff to book (agency, per diem, overtime) before demand is known,
usually by assuming next week will look like this one. We found that next week's census is only
slightly more predictable than that: our best model is about 8% more accurate. But **how
uncertain** next week is turns out to be very predictable. Turning that uncertainty into a
priced staffing decision cuts the cost of staffing mistakes by about 11–17% against a strong
baseline, and by about a fifth in the volatile weeks that hurt most.

**Is a COVID dataset realistic for day-to-day operations? Yes, for three reasons:**

- The target is **all-cause** occupied inpatient beds (`inpatient_beds_used`), not COVID
  patients.
- The models never use COVID or flu counts.
- The evaluation weeks (2023–2024) are mostly after the federal COVID emergency ended
  (May 2023): ordinary operations with normal respiratory seasons.

The public data is the proving ground across 5,000 hospitals. A hospital would run the same
method on its own census and recalibrate on its own recent weeks.

## Model performance in one table (validation, training hospitals)

| | Persistence ("same as last week") | LightGBM | Quantile MLP |
| --- | ---: | ---: | ---: |
| Mean absolute error (beds per hospital-week) | 4.75 | **4.38** (7.7% better) | 4.41 (7.2% better) |
| Hospitals where it beats persistence | — | 80% | 81% |
| Unseen hospitals: error | 4.68 | 4.31 (8.0% better) | 4.34 (7.4% better) |

- The ~8% gain holds in **every hospital-size band** (5-bed to 430-bed) and on unseen
  hospitals, so it generalizes.
- It is small in absolute terms: about 0.4 beds per hospital-week.

## QC findings

| # | Finding | Evidence (validation) | What we did |
| --- | --- | --- | --- |
| 1 | MLP calibration right on average, wrong by hospital size | The 90% plan covered 92.6% of weeks at hospitals of ≤10 beds and 85.3% at hospitals of >400 beds | **Fixed (decision A):** calibrate per size band. Now 89.4–90.5% for every size |
| 2 | Model value concentrated in volatile weeks | Calmest half of weeks: LightGBM 19% *worse* than persistence. Biggest 10% of swings: 12–15% better, and MLP staffing 21–22% cheaper | Reported as a business insight. The split is by actual outcome, so it is descriptive, not a rule usable in advance |
| 3 | The ~20% of hospitals where the model loses are mostly the most stable | 42% of the calmest quarter of hospitals do better with persistence, vs about 10% elsewhere | Reported as a deployment insight |
| 4 | Surge weeks defeat every weekly plan | In the biggest 5% of swings the MLP's 90% plan holds 56% of the time (persistence + margin: 36%) | Reported; surges need an on-call or float pool |
| 5 | Seasonal drift | Feb–Mar 2023: agency-level plan covered 66–68% instead of 71% | Recalibrate each season; test (Jul 2023–Apr 2024, includes winter) is where results may differ |
| 6 | MLP intervals do not widen enough for large hospitals | Interval width relative to sqrt(size) falls from 2.2 to 1.4 with size while actual error stays flat | Tried decision B (below); covered by fix A instead |
| 7 | Validation slightly optimistic | Models stopped training on the same validation weeks they are scored on | Stated once; test is the clean judge |
| 8 | README out of date | Old staffing check; test table shows an earlier model's results | Update after the test run |

## Decision B: tried and reverted (pre-agreed rule)

**What we tried.** Hospital size (log of last week's beds) as an extra input to every ladder
model.

**The rule, fixed before the retrain.** Keep it only if (1) validation MAE gets no worse for
LightGBM and the MLP, and (2) large-hospital coverage moves closer to 90%.

| Check | Before → after | Verdict |
| --- | --- | --- |
| LightGBM MAE (training / unseen hospitals) | 4.381 → 4.374 / 4.306 → 4.293 | Better |
| MLP MAE (training / unseen hospitals) | 4.409 → 4.439 / 4.336 → 4.359 | **Worse (+0.5–0.7%)** |
| Raw MLP 90% coverage, hospitals of 150+ beds | 86.4% → 90.6% | Better |

Rule (1) failed, so the feature was **reverted**. Its benefit (large-hospital coverage) is
already delivered by fix A, without the accuracy cost. This is a deliberate methodology point:
the rule was set before the result was seen, and the result was followed even though half of
it looked good.

## Final validation results (with fix A)

Saving vs persistence + square-root margin (scored training hospitals; unseen hospitals in
brackets):

| Scenario | Staff to | LightGBM + margin | Calibrated MLP |
| --- | --- | ---: | ---: |
| Equal costs, 1 : 1 | 50% | **7.9%** (8.0) | 7.4% (7.4) |
| Overtime, 1.5 : 1 | 60% | 8.8% (8.8) | 8.8% (8.4), a tie |
| **Agency, 2.5 : 1** | **71.4%** | 10.0% (9.9) | **11.3% (10.6)** |
| Travel, 3 : 1 | 75% | 10.3% (10.4) | **12.0% (11.3)** |
| Safety, 9 : 1 | 90% | 12.3% (12.2) | **16.9% (16.2)** |

Calibration: worst miss in the 50–95% staffing range is 0.5–0.6 points. Every size band is
within about 1.5 points at the agency and 90% levels.

## Business implications

1. **Deploy where volatility is high, not everywhere.** For very stable hospitals, "same as last
   week" is as good. A hospital can check its own recent volatility before adopting.
2. **The money is in mid-size and large hospitals.** 77% of the savings come from hospitals of
   more than 50 beds. Under our cost assumptions, a 400+-bed hospital avoids about $250k a year
   of staffing-mismatch cost, and a 10-bed hospital about $20k, most of which disappears once
   staff come in whole nurses.
3. **How a hospital fills gaps decides the tool:**
   - **Overtime (about 1.5 : 1):** a good point forecast plus a margin is enough.
   - **Agency or travel staff (2.5 : 1 and up):** the calibrated uncertainty forecast is clearly
     better, and the gap grows as shortages get costlier.
4. **It is insurance against swings, not a crystal ball.** It cuts the cost of volatile weeks by
   about a fifth. Surge weeks still need an on-call or float pool.
5. **It fits the flexible layer of staffing.** One week ahead is when agency, per diem and
   overtime are booked. The core schedule is usually posted weeks earlier, and this model does
   not replace it.
6. **Weekly averages hide daily peaks,** so real shortages are larger than ours. Our cost
   figures are a conservative lower bound.
7. **Recalibrate every season.** Calibration drifted in Feb–Mar. The calibration step is cheap,
   and it is what lets a hospital adapt the method to its own data.
8. **Fairness across hospital sizes is an operational issue, not just a statistical one.**
   Before fix A, the largest hospitals, which hold the most patients, were the ones whose plans
   ran short most often.

## Caveats to keep attached

- **Validation numbers:** the single test run is the final word.
- **Dollar figures are a proxy** built on cited assumptions (agency 2.5x, 1 nurse : 5 patients,
  BLS wage); see `sources-and-rationale.md`.
- **One week ahead, whole hospital, weekly averages:** not shift- or unit-level.
