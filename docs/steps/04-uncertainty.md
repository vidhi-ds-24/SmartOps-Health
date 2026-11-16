# Step 4: uncertainty and staffing cost (runbook)

*Status as of 2026-11-14 evening. Owner: Vidhi. Nothing here is committed yet. Madhav's push
(9a078cc) is already pulled into the local `models_backup`.*

The quantile MLP's uncertainty is turned into a staffing plan and scored by cost against a
square-root safety-margin baseline. On validation (preliminary, 3-level MLP), the MLP's 90th
percentile is about 15% cheaper than the baseline and LightGBM plus the same margin about
10% cheaper. The MLP is well calibrated: each level is within about 2 points of its nominal
share. Sources and reasoning: [sources-and-rationale.md](../sources-and-rationale.md).

## Done (uncommitted, in the working tree)

| File | What it holds |
| --- | --- |
| `src/smartops/staffing.py` | Cost math (newsvendor, 2.5 : 1, dollars); hospital-half split; square-root and size-band margins; `compare_staffing`; `calibration_table`; `run_staffing`; `STAFFING_LEVELS` (20 levels incl. exactly 71.43%) |
| `src/smartops/staffing_charts.py` | `cost_saving.png` and `reliability.png` from the CSVs `run_staffing` writes |
| `tests/test_staffing.py` | 14 tests; full suite 48 passed |
| `docs/sources-and-rationale.md` | Every source used, why, and how it helps; citation checklist |

Validation outputs (not in git): `data/processed/staffing/validation/` holds
`calibration.csv`, `staffing_costs.csv`, `cost_saving.png`, `reliability.png`.

## Decisions taken (2026-11-14)

1. Staffing usefulness = total cost, newsvendor rule, Ban & Rudin's 2.5 : 1 (staff to 71.43%).
2. Sweep all cost ratios; mark overtime 1.5 : 1, agency 2.5 : 1, travel 3 : 1, safety 9 : 1.
3. Results in bed-weeks and dollars ($1,590 per bed-week: 168 h / 5 patients x $47.32).
4. Comparators: persistence and LightGBM, each plus a square-root margin (size bands as a
   robustness check). The percentage margin was rejected (it over-staffs large hospitals).
5. Margins learned on one hash-half of training hospitals, scored on the other half and on
   unseen hospitals. Final test: margins learned on all of validation, test scored once.
6. MLP extended in place (Madhav's model): 3 outputs become 20 (`STAFFING_LEVELS`). No
   interpolation between levels.
7. Exploratory models (DeepAR, ARIMA, old LightGBM) deleted; disclosure is one sentence,
   since nothing changed after the early test check.
8. Mac deadlock fix: run PyTorch single-threaded on macOS (code fix, not an env variable).

## Tomorrow, in order

**1. Pull Madhav's push and make the branch.**

```bash
# Madhav's push is already pulled (9a078cc); just branch from here.
git checkout -b step-04-uncertainty
uv sync --locked && uv run pytest
git add src/smartops/staffing.py src/smartops/staffing_charts.py tests/test_staffing.py docs/
git commit -m "Step 4 (part 1): staffing cost, square-root baseline, calibration, charts"
```

Do not `git add` `mlruns/` (not yet gitignored) or anything under `data/`.

**2. Mac deadlock fix (in `ladder_models.py`, `_seed_everything`).** LightGBM and PyTorch
each load their own OpenMP library on macOS and deadlock (diagnosed 2026-11-14). Replace
`torch.set_num_threads(4)` with `torch.set_num_threads(1 if sys.platform == "darwin" else 4)`
and a comment saying why. Until then, run with
`DYLD_LIBRARY_PATH="$(uv run python -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")')"`.

**3. Stage 3: MLP from 3 to 20 outputs (in `ladder_models.py`).**

- `QUANTILES = STAFFING_LEVELS`, imported from `smartops.staffing`.
- `QuantileMLP`: final layer outputs `len(QUANTILES)`. Keep crossing impossible: the median
  output is raw; each level above is the previous one plus a softplus step, and each level
  below is the previous one minus a softplus step (Madhav's 3-output trick, extended).
- Prediction columns: one per level, named with `level_column(level)`; keep
  `quantile_mlp = quantile_mlp_p50`, so every existing metric still works.
- Same change in the final-test path (`_score_final_models`).
- Run `uv run smartops ladder`, then check that MAE and 80% coverage moved only by
  hundredths.

**4. Stage 4 rerun (validation).**

```bash
uv run python -c "from smartops.staffing import run_staffing; run_staffing('data/processed/ladder_predictions.parquet', 'data/processed/staffing/validation')"
uv run python -c "from smartops.staffing_charts import staffing_charts; staffing_charts('data/processed/staffing/validation')"
```

Check the reliability chart for all 20 levels. If any level is off by more than about 3
points, decide whether to recalibrate on validation (a team decision; not built).

**5. Stage 5: test, once.** Still to write: a `smartops staffing` CLI command plus a test
mode for `run_staffing` (margins from all validation rows, `allow_test=True`). Then run
`final-test` once, then staffing on test, then update the README tables and add the
disclosure line.

## Open items

- [ ] Six citations to verify before slides (see the checklist in `sources-and-rationale.md`).
- [x] `mlruns/` gitignored (Madhav's push).
- [ ] Team call: Madhav committed fitted models to git (`models/<id>/`, incl. a `.pkl`): keep or gitignore?
- [ ] README test table still shows the OLD models' test results (4.414); replace after the single Stage 5 test run.
- [ ] README: Mac users need `brew install libomp` for LightGBM.
- [ ] Charts have no automated test; check them by eye after each run.

## Progress, 2026-11-15

- **Part 1 committed** (`0fc1d8a`): staffing cost, square-root baseline, calibration table, charts.
- **Part 2 committed** (`44cc31b`):
  - the MLP is extended in place from 3 to 20 levels (`QUANTILES = STAFFING_LEVELS`), with
    non-crossing by cumulative softplus steps (identical to the original with 3 levels);
  - macOS deadlock fixed (PyTorch single-threaded on darwin);
  - the ladder retrains in about 90 s with no workaround.
- **Validation after the retrain:**
  - MLP MAE improved from 4.443 to 4.409; 80% interval coverage 80.4%; LightGBM unchanged at 4.381;
  - no crossing in any row.
- **Part 3, decision (b), conformal calibration of the MLP:**
  - `calibrate_mlp_level()` reuses the square-root margin on the MLP's own quantiles, learned
    on the same calibration hospitals;
  - the worst miss in the 50-95% staffing range drops from -3.0 to -0.6 points;
  - the calibrated and raw MLP are both reported.

  Savings vs the square-root persistence baseline (scored training hospitals):

  | Level | Calibrated MLP | LightGBM + margin |
  | --- | ---: | ---: |
  | agency, 71.4% | 11.2% | 10.0% |
  | 9 : 1 | 16.1% | 12.3% |

  The MLP wins from about 2 : 1 upward.
- **Charts:**
  - `cost_saving.png` shows the calibrated MLP against LightGBM + margin;
  - `reliability.png` is now a calibration-gap chart (raw vs calibrated) with the staffing range
    shaded.
- **Next: Stage 5.** Write a test mode for `run_staffing` (margins and MLP calibration learned
  on all validation rows, `allow_test=True`) and a `smartops staffing` CLI. Then run `final-test`
  once and staffing on test, and update the README tables and the disclosure line.
- **Part 4 committed** (`f549cb1`): `run_staffing_test()` (calibration on all validation rows,
  refuses test rows in the calibration file) and the `smartops staffing [--test]` CLI.
- **Pre-test QC** (see `docs/qc-and-business-implications.md`):
  - **A, kept:** the MLP is calibrated per hospital-size band. Coverage is 89.4–90.5% at every
    size, and savings at 9 : 1 are 16.9%.
  - **B, reverted by the pre-agreed rule:** the hospital-size input made the MLP's MAE 0.5–0.7%
    worse, although LightGBM improved slightly.
  - **C, skipped:** COVID/flu inputs would make the model more COVID-dependent.
- **Next:** commit part 5, freeze everything, run `final-test` once, then `staffing --test`.

## FINAL TEST RESULTS (single run, 2026-11-15 19:10, code `fbb4a5f`)

Test period 2023-07-02 to 2024-04-21: 165,195 rows from training hospitals and 41,844 from
unseen hospitals. No refit on train plus validation. The refit inside `final-test` reproduced
the validation MAEs exactly (4.381 / 4.409).

| Model | MAE, training hospitals | Skill | Wins | MAE, unseen hospitals | Skill | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 4.859 | — | — | 4.734 | — | — |
| Momentum | 4.747 | 2.3% | 74% | 4.629 | 2.2% | 74% |
| Linear | 4.668 | 3.9% | 66% | 4.548 | 3.9% | 67% |
| **LightGBM** | **4.398** | **9.5%** | 82% | **4.296** | **9.3%** | 82% |
| Quantile MLP (20 levels) | 4.469 | 8.0% | 84% | 4.363 | 7.8% | 84% |

MLP 80% interval coverage: 80.2% (training) and 80.1% (unseen).

Staffing-cost saving vs persistence + square-root margin (training hospitals; unseen in
brackets):

| Scenario | LightGBM + margin | Calibrated MLP | MLP saving per average hospital per year |
| --- | ---: | ---: | ---: |
| 1 : 1 (50%) | **9.5% (9.3)** | 8.0% (7.9) | $32k |
| Overtime 1.5 : 1 (60%) | 10.4% (10.1) | 10.3% (9.6), a tie | $51k |
| **Agency 2.5 : 1 (71.4%)** | 11.5% (11.1) | **12.6% (11.5)** | **$79k ($71k)** |
| Travel 3 : 1 (75%) | 11.9% (11.4) | **13.3% (12.0)** | — |
| Safety 9 : 1 (90%) | 13.3% (12.4) | **17.2% (15.4)** | $181k ($159k) |

- **Calibration on test:** the calibrated MLP is within +1.3 points at every level in the
  50–95% range. It slightly over-covers mid-range on test (conservative); the raw MLP was
  1.9 points short.
- **Robustness:** the persistence size-band baseline is 0–1.9 points worse than the
  square-root one, so the square-root baseline remains the strongest simple rule.
- **Test matches or exceeds validation everywhere** (LightGBM skill 9.5% vs 7.7%; MLP agency
  saving 12.6% vs 11.3%), including the winter 2023–24 season.
- **Outputs:**
  - `data/processed/ladder_test_metrics.json`, `ladder_test_predictions.parquet`,
    `final_test/`;
  - `data/processed/staffing/test/{staffing_costs,calibration}.csv` and its `.png` charts.
- **After the test run, only presentation changed:** the calibration chart's title is now
  neutral, and its subtitle and legend layout were fixed.
- **Post-test engineering fix (no numbers changed):** the macOS OpenMP guard now runs when
  `ladder_models` is imported, not only during training. Reloading a saved bundle
  (`load_ladder_models` + `predict`) had deadlocked on a Mac. Verified: the evaluated bundle
  `models/658490bf…` reproduces all 125,429 evaluated validation predictions exactly.
