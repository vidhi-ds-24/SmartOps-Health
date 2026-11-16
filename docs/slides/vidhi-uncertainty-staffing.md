# Slides: uncertainty and staffing (Vidhi)

*Draft for the team deck, 2026-11-15. Slides are due Tue 11/17 11:59 pm.*

The course talk is 7 minutes: 2 on what the project is, 2 on how the team went about it, and 3
on results, which must include a failure case. Vidhi's part is about **1 minute 45 seconds in
Results** plus **about 20 seconds of one dead-end story in Process**.

All numbers are from the **single test run** (Jul 2023–Apr 2024) unless marked "validation".
Charts are in [docs/figures/](../figures/).

---

## Process (≈20 s, inside the team's "how we went about it" section)

**Slide title:** Two dead ends that changed the result

- **The staffing check we proposed was a coin flip.** "Does the MLP run short less often than
  persistence plus 7.3 beds?" Both rules aim at about 10% shortfalls (10.3% vs 9.8%). We replaced
  it with a cost-based newsvendor evaluation.
- **Our first safety margin was a weak baseline.** A margin as a percentage of beds made the MLP
  look 55% cheaper, but only because it over-staffed large hospitals. The square-root staffing
  rule replaced it: the strongest simple rule we tested.
- **A feature we reverted under a rule set in advance.** Hospital size as an input improved
  LightGBM slightly but worsened the MLP by 0.7%. The rule said revert, so we reverted.

**Speaker notes:** "Two of our own choices made the model look better than it was. We caught
both on validation, before touching test. And we wrote down the keep-or-drop rule for every
experiment before running it, then followed it even when half the result looked good."

---

## Results slide 1 (≈60 s): turning uncertainty into a staffing decision

**Slide title:** The costlier a shortage, the more the MLP's uncertainty saves

**Figure:** [figures/test_cost_saving.png](../figures/test_cost_saving.png)

- **The rule:** staff to the forecast quantile set by what each mistake costs. If being short
  costs 2.5x an idle bed (agency nurses; Ban & Rudin 2019), staff to the 71.4th percentile.
- **Baseline:** "last week + a square-root safety margin", the strongest simple rule we tested.

| Scenario (short : idle) | LightGBM + margin | Calibrated MLP |
| --- | ---: | ---: |
| Overtime (1.5 : 1) | 10.4% | 10.3% (tie) |
| **Agency (2.5 : 1)** | 11.5% | **12.6%** (unseen hospitals 11.5%) |
| Safety stance (9 : 1) | 13.3% | **17.2%** |

*(staffing-mismatch cost saved vs baseline, test)*

**Speaker notes:**

- "A point forecast tells you the middle; a staffing coordinator has to pick a number above it.
  We price the two mistakes: an agency nurse for a short bed, a paid nurse for an empty bed.
  Classic operations research then says which percentile to staff to."
- "At agency rates, staffing to the calibrated MLP's own percentile saves 12.6% of
  staffing-mismatch cost against last week plus a square-root margin. That's about $79,000 a
  year for an average hospital, under our stated cost assumptions, so it's a proxy, not
  audited savings."
- "Where gaps are covered by overtime, a good point forecast plus a margin is just as good.
  The value of uncertainty grows as shortages get costlier."

---

## Results slide 2 (≈30 s): can you trust the uncertainty?

**Slide title:** After calibration, every staffing level holds within about 1 point of its
promise

**Figure:** [figures/test_calibration.png](../figures/test_calibration.png)

- The MLP predicts 20 levels (5th–95th percentile, plus 71.4% for the agency case).
- **Raw:** the middle levels ran up to 1.9 points short.
- **Calibrated** (conformal correction, learned per hospital-size band on validation): within
  +1.3 points on test, erring slightly toward over-staffing.
- The 80% interval covers **80.2%** of test weeks (unseen hospitals 80.1%).

**Speaker notes:** "When the model says 'the census will be below 212 beds 71% of the time', it
has to be true, or the cost rule is staffing to a lie. On weeks it never saw, it is."

---

## Results slide 3 (≈30 s): where it fails *(the course requires a failure case)*

**Slide title:** Where it fails: surge weeks and very stable hospitals *(validation analysis)*

- **Surge weeks:** in the 5% of weeks with the biggest swings, the "90%" plan holds only **56%**
  of the time. Better than the baseline's 36%, but no weekly forecast prevents a surge
  shortage.
- **Stable hospitals:** in the calmest quarter of hospitals, **42%** do better with "same as
  last week". When nothing changes, any predicted change is error.
- **Large hospitals were under-protected** (the 90% plan held 85% of weeks above 400 beds)
  until we calibrated per size band (now 89–91% at every size).

**What it tells us:**

- Use it where census is volatile and at mid-size and large hospitals.
- Pair it with an on-call or float pool for surges.
- Recalibrate each season.

**Speaker notes:** "The model earns its keep in volatile weeks, about 21% cheaper staffing in
the biggest swings, and costs a little in calm ones. That tells a hospital where to deploy it,
and that surges still need a human backstop."

---

## Q&A prep (answers in one or two sentences)

| Likely question | Answer |
| --- | --- |
| Why 2.5 : 1? | The published ER nurse-staffing newsvendor (Ban & Rudin, *Operations Research*, 2019) assumes agency = 2.5x regular. We also show 1:1 to 19:1, so the conclusion doesn't hinge on it. |
| Is $79k real money? | A proxy: mismatch cost at 1 nurse : 5 patients and the BLS May 2024 mean RN wage ($47.32/hour). The dollar conversion scales both mistakes equally, so it never changes which model wins. |
| Why a square-root margin? | Census swings grow with the square root of size (count-like data; the square-root staffing rule, Halfin & Whitt 1981). It beat percentage, fixed-bed and size-band margins on validation. |
| Did you tune on test? | No. Margins and calibration were learned on validation; test was scored once, from commit `fbb4a5f`. An earlier test check by a previous model version is disclosed in the README. |
| Isn't the calibration just fitting to the data? | It's learned on validation hospitals and weeks, then held on test weeks it never saw (+1.3 points worst case). |
| Is this a COVID model? | No. The target is all-cause occupancy, the models use no COVID inputs, and test is after the federal emergency ended. |
| Why not just staff to the 90th percentile? | That assumes a shortage costs 9x an idle bed; published staffing models use about 70%. We show every ratio. |
| What would you do with three more weeks? | A monthly horizon (staff schedules are set monthly), daily and unit-level data, and seasonal recalibration. |

**Numbers to have ready:**

| Measure | Value |
| --- | --- |
| LightGBM test MAE | 4.398 (9.5% better than persistence; 9.3% at unseen hospitals) |
| MLP test MAE | 4.469 (8.0%) |
| Agency-level cost saving, calibrated MLP | 12.6% (training hospitals), 11.5% (unseen) |
| 9 : 1 cost saving, calibrated MLP | 17.2% (training), 15.4% (unseen) |
| Agency-level mismatch cost avoided per average hospital | $79k/yr (training), $71k/yr (unseen) |
| Worst calibration gap on test | +1.3 points |
