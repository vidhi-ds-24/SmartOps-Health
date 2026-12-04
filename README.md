# SmartOps-Health

**Forecasting next week's hospital bed occupancy, and staffing for the uncertainty.**

06-763 Systems and Toolchains for AI Engineers · final project

Can a probabilistic forecast of a hospital's occupied inpatient beds one week ahead beat
"next week looks like this week" on weeks and hospitals it never saw? And can staffing to its
uncertainty, at a level set by what each kind of mistake costs, lower staffing cost? The users
are hospital capacity managers and nurse staffing coordinators, who book next week's flexible
staff (agency, per diem, overtime) before demand is known.

**Why it matters.** Next week's census is only slightly more predictable than "same as last
week", but *how uncertain* next week is turns out to be very predictable. Turning that
uncertainty into a priced staffing decision (the newsvendor rule from operations research)
cuts the cost of staffing mistakes by 12–17% against a strong baseline when gaps are filled by
agency or travel nurses (a shortage costing 2.5 times an idle bed or more). Despite the dataset's name, the target is **all-cause**
occupancy, the models use no COVID inputs, and the test year (Jul 2023–Apr 2024) is after the
federal COVID emergency ended.

### Results at a glance (single final test run, Jul 2023–Apr 2024)

| | Training hospitals | Unseen hospitals |
|---|---:|---:|
| Persistence error (MAE, beds per hospital-week) | 4.859 | 4.734 |
| **LightGBM** error, and skill vs persistence | **4.398 (9.5%)** | **4.296 (9.3%)** |
| Quantile MLP error, and skill vs persistence | 4.469 (8.0%) | 4.363 (7.8%) |
| MLP 80% interval: share of weeks covered | 80.2% | 80.1% |
| **Staffing cost saving at the agency-nurse cost ratio (2.5 : 1), calibrated MLP** | **12.6%** | **11.5%** |
| Same, LightGBM + safety margin | 11.5% | 11.1% |
| Staffing cost saving at 9 : 1 (safety stance), calibrated MLP | 17.2% | 15.4% |

- **Cost savings** are measured against persistence plus a square-root safety margin, the
  strongest simple rule we tested.
- **At agency rates** the calibrated MLP avoids about **$79k a year of staffing-mismatch cost
  for an average hospital**. That is a proxy built on cited assumptions; see
  [docs/sources-and-rationale.md](docs/sources-and-rationale.md).
- **Where shortages are cheap** (covered by overtime, about 1.5 : 1), LightGBM plus a margin is
  as good as the MLP.
- **Business implications** and the pre-test quality check are in
  [docs/qc-and-business-implications.md](docs/qc-and-business-implications.md).
- **Step-by-step record** of the staffing work:
  [docs/steps/04-uncertainty.md](docs/steps/04-uncertainty.md).

**Test-set disclosure.** Before this evaluation, the test period was scored as a pipeline
check and in one earlier official run of a previous model version (MAE 4.414, now superseded).
No model, feature or setting was chosen because of those test numbers. The changes made since
came from code review (a holiday-flag bug fix) and from validation (extending the MLP to 20
quantile levels, conformal calibration). The final models were selected on validation only and
scored on test once, on 2026-11-15, from commit `fbb4a5f`.

## For graders: run it locally

Tested on a fresh clone (macOS, Apple silicon) on 2026-11-16 and again on 2026-11-19: about 10 minutes end to end,
no API key needed.

**Platform.** The end-to-end run has been verified on macOS (Apple silicon) only. Nothing in
the code is macOS-specific — dependencies are pinned in `uv.lock` and `uv` installs Python 3.12
itself — but we have not run it on Linux or Windows, so treat those as untested rather than
supported. The one platform-specific step is the `brew install libomp` prerequisite below;
on Linux the OpenMP runtime usually ships with the system compiler toolchain.

**Everything in one command.** After the prerequisites below,
[scripts/reproduce.py](scripts/reproduce.py) runs the whole pipeline in order and then prints
every number quoted in the talk and the report beside the value it just regenerated, marked
`OK` or `MISMATCH`:

```bash
uv sync --locked
uv run python scripts/reproduce.py
```

It needs no API key: the LLM steps replay from `llm/calls.jsonl`. Useful flags are
`--skip-data` (reuse an existing build and skip the 5-minute download), `--no-test` (stop
after validation) and `--llm-only`. The numbered steps below are the same thing run by hand,
with the expected output at each stage.

**0. Prerequisites**

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 itself) and internet access for
  the 481 MB source download.
- **macOS only:** `brew install libomp` (LightGBM needs it; without it LightGBM fails with
  `Library not loaded: @rpath/libomp.dylib`).

**1. Install and rebuild the data** (about 5 minutes, mostly the download)

```bash
uv sync --locked
uv run smartops data
```

The download is checked against the committed `data/raw/SHA256SUMS`. If healthdata.gov drops
the connection (`peer closed connection`), run `uv run smartops data` again.
Expected: `1,045,406 rows arrived` and `968,688 rows` in the feature table.

**2. Fit the models and score validation** (about 1.5 minutes)

```bash
uv run smartops baselines
uv run smartops ladder
uv run smartops staffing
uv run smartops audit
```

Expected from `baselines` (the trivial comparators the ladder has to beat, validation,
training hospitals): persistence 4.75, seasonal naive 12.40, monthly mean 4.92. The monthly
mean is the four-week-average baseline added after the TA check-in; it is scored on validation
only, and the `-` under `test` is expected.

Expected from the rest: validation MAE persistence 4.748, LightGBM 4.381, quantile MLP about
4.41; `"leakage_passed": true`.

**3. Reproduce the final test numbers** (about 1.5 minutes)

```bash
uv run smartops final-test
uv run smartops staffing --test
```

Expected: test MAE persistence 4.859, LightGBM 4.398 (9.5% better), MLP 4.469, matching
[Final test results](#final-test-results). These commands refit on the frozen commit and only
*reproduce* the recorded test run; they do not change any model choice.

**4. Tests and lint** (under a minute)

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

**What can differ on your machine.** LightGBM, linear and momentum results match to three
decimals. The PyTorch MLP can differ slightly between machines (in our clean run: 0.002 beds of
validation MAE, 0.1–0.3 points of interval coverage and staffing saving). Results are written to
`data/processed/` and MLflow runs to `data/processed/mlflow.db`
(view with `uv run mlflow ui --backend-store-uri sqlite:///data/processed/mlflow.db`).

**5. LLM explanation interface** (no API key needed; see
[LLM explanation interface](#llm-explanation-interface))

```bash
uv run smartops llm-eval --human-summary   # tally the committed human scores
uv run smartops explain --hospital 040114 --week 2023-05-21 --ratio 2.5   # one case, replayed
```

Expected: 30 cases, `direction_confirmed_yes 7`, `driver_correct_yes 8`,
`unsupported_claim_yes 5`, clarity 2.07 (LLM) vs 2.27 (template). To replay all 30 LLM calls
from `llm/calls.jsonl`, run `uv run smartops llm-eval --force`. **This rewrites
`llm/eval/results.csv` and blanks the human scores**, so copy that file first and put it back
afterwards (or `git checkout llm/eval/results.csv` in a clone).

Both commands replay from the log: `SMARTOPS_LLM_MODE` defaults to `replay`, so a fresh clone
needs no key and makes no network call. Each run prints its mode, `[replay, ...]` or
`[live, ...]`, as the first field after the facts.

**For the team, not graders:** if your own `.env` sets `SMARTOPS_LLM_MODE=live`, these commands
call the API and **append a new line to the committed `llm/calls.jsonl`**, which shows up as an
unintended change to a submitted artifact. Either unset it, or prefix a one-off run:
`SMARTOPS_LLM_MODE=replay uv run smartops explain ...`. If you do append by accident,
`git checkout llm/calls.jsonl` restores it.

## Data

US HHS, *COVID-19 Reported Patient Impact and Hospital Capacity by Facility*
([healthdata.gov `anag-cw7u`](https://healthdata.gov/d/anag-cw7u)), public domain as a U.S.
Government work. Data is never committed; download scripts rebuild `data/` from source.

The data pipeline writes `data/clean/beds_weekly.parquet` (one row per hospital per week),
`data/clean/counts.json` (every count we report), and `data/processed/features.parquet`
(the shared model inputs and next-week target). Decisions and numbers:
[docs/steps/02-data.md](docs/steps/02-data.md).

The source snapshot contains 1,045,406 reports from 5,172 hospitals. The cleaner inserts
9,221 missing hospital-weeks so that a lag always means a calendar week, rather than
the previous available report. The resulting forecast table contains 968,688 rows.
Counts come from `data/clean/counts.json` and the
`data/processed/audit/leakage_audit.json`.

Suppressed averages are recovered from the published sum divided by reporting coverage
when possible: 80,608 source rows are recovered this way. Truly unknown targets remain
missing. Official models use measured or derived `y`, never the midpoint-filled
`y_filled` target. Over-capacity and low-coverage reports are flagged and retained;
predictions are not capped at reported capacity. This preserves observed demand and
avoids treating a suppression guess as ground truth. A suppression/cleaning ablation
is not part of the results reported here.

## Modeling method and decision rationale

### Forecast target and evaluation design

Each row represents a forecast made at the end of `origin_week` for `target_week`,
exactly seven days later. The target is the **weekly average number of occupied
inpatient beds**. It can be fractional; it is not a count of new admissions.
`beds_lag1` is occupancy observed in the origin week.

| Target-week period | Dates | Role in the official ladder |
|---|---|---|
| Training | 2020-08-02 to 2022-12-25 | Fit weights, imputers, scalers and encoders |
| Validation | 2023-01-01 to 2023-06-25 | Select tree iterations and the MLP checkpoint |
| Test | 2023-07-02 to 2024-04-21 | Evaluate the frozen, validation-selected models |

An additional hospital split holds out 1,034 hospitals (20%) and leaves 4,138 in the
training group. Membership is deterministic: hospitals are ordered by a hash of their
identifier and seed 42. Holdout hospitals never contribute to fitting or early stopping,
including during their training-period weeks. Their own past observations remain
available as forecast inputs. The roster is retrospective, so this evaluates unseen
hospital identities with observed history, not hospitals with no history at all.

We use chronological splits to test performance on later weeks and avoid random mixing
of past and future. The hospital split separately tests generalization across facilities.
The sample's period is determined by its **target date**, including at split boundaries.
See [config.py](src/smartops/config.py) and [features.py](src/smartops/features.py).

### Why predict changes around persistence?

Persistence predicts `next_week = beds_lag1`. It is a strong baseline because occupancy
usually changes less from one week to the next than it differs between hospitals.
Seasonal naive, which predicts `beds_lag52`, was also checked and was substantially worse
on the rows shared by the two baselines; see `data/processed/baselines.json`.

We therefore train the ladder on `change = y - beds_lag1`, then reconstruct
`prediction = max(0, beds_lag1 + predicted_change)`. This asks the model to learn a
correction to a strong baseline, reducing the need to explain hospital size through the
absolute target. It is a modeling choice, not a proven causal explanation of the gains.
The same reconstruction is applied to each of the MLP's 20 change quantiles.

### Features actually used

The shared table contains occupancy lags 1, 2, 3, 4 and 52, lagged capacity, lagged
COVID/flu measures, state and target-week calendar information. The official linear,
LightGBM and MLP models use the **seven engineered numeric features below plus state**;
they do not use every raw column in the table. Momentum uses only the recent change.

| Feature | Construction | Reason for including it |
|---|---|---|
| Momentum | `lag1 - lag2` | Capture recent movement or reversal |
| Four-week slope | `(3*lag1 + lag2 - lag3 - 3*lag4) / 10` | Describe the recent trend across several weeks |
| Eight-week mean-reversion distance | `lag1 - trailing_8_week_mean` | Measure departure from the hospital's recent level |
| Origin occupancy rate | `lag1 / capacity_lag1` | Represent demand relative to reported capacity |
| Holiday-week flag | Known holiday calendar for the target week | Allow recurring calendar effects |
| Week sine and cosine | Cyclic encoding of target ISO week using a 52-week period | Represent seasonality without a large year-end discontinuity |
| State | Origin-time state label | Allow shared geographic differences |

The eight-week mean ends at the forecast origin and requires eight observed weekly
values. Missing history and zero-capacity ratios remain missing until preprocessing.
Calendar information about the target week is known in advance; target-week occupancy,
capacity, suppression labels and quality flags are not model inputs. Engineered features
are computed in the shared [feature loader](src/smartops/features.py).

### The official model ladder

We increase model flexibility while keeping the target, split, input population
and scoring rules fixed. This lets us test whether additional complexity improves
on simple corrections to persistence.

| Model | Implementation | Decision rationale |
|---|---|---|
| Momentum | One no-intercept least-squares coefficient: `predicted_change = phi * momentum` | A simple, interpretable check of whether recent movement predicts next week's change |
| Linear regression | Ordinary least squares on the seven numeric features and one-hot state | Test whether several signals help without nonlinear interactions; this is not ridge regression |
| Ladder LightGBM | Boosted trees with quantile objective at alpha 0.5 | Test nonlinear interactions with an objective aligned with median/absolute-error prediction |
| Quantile MLP | PyTorch network with state embeddings and 20 quantile outputs (5th to 95th percentile in steps of 5, plus 71.4%) | Learn nonlinear relationships and conditional uncertainty for capacity planning |

We fill missing numeric values with medians learned from training rows. Linear and
MLP numeric inputs are also standardized using training statistics. Linear and LightGBM
use one-hot state encoding with unseen categories ignored; the MLP uses an eight-dimensional
state embedding with a reserved unknown-state code. Embeddings let the network learn a
compact state representation; no state similarity is assumed or claimed in advance.
Momentum falls back to a zero change when its input is missing. Its fitted coefficient
is approximately **-0.152**, indicating mild reversal in this fit.

LightGBM uses a learning rate of 0.03, 31 leaves, at least 100 samples per child, a
3,000-tree ceiling, and validation early stopping after 100 non-improving iterations.
It predicts a median only; the official tree model does not provide uncertainty bands.

The MLP has hidden layers of 64 and 32 units with ReLU activations, dropout 0.1 after
the first layer, and 20 outputs, one per staffing level.

- **The levels:** the 5th to 95th percentile in steps of 5, plus 71.4%. That last one is the
  newsvendor staffing level when an agency nurse costs 2.5 times a regular one.
- **The list is shared:** it lives in `STAFFING_LEVELS` in
  [staffing.py](src/smartops/staffing.py), so the model and the cost analysis can never
  disagree about which levels exist.
- **Quantiles cannot cross:** the median output is used as is; each level above it is the
  level below plus a positive softplus step, and each level below is the level above minus
  one. With three levels this is exactly the original p10/p50/p90 construction, which a test
  checks. The MLP started with p10/p50/p90 and was extended in place to 20 levels on
  2026-11-15, so that every staffing level is predicted, never interpolated.

We train the MLP to minimize mean **pinball loss** across all 20 quantile levels. For
residual `e = actual - prediction`, the quantile loss is `max(q*e, (q-1)*e)`:
underprediction is penalized more at high quantiles, so p90 can represent an upper demand
estimate. The pinball loss at level q is the newsvendor cost at critical ratio q, so training
and the staffing decision use the same yardstick.
AdamW uses learning rate 0.001, weight decay 0.00001, batch size 1,024 and gradient
clipping at 5. Training runs for at most 60 epochs, stops after eight epochs without
validation improvement, and restores the best validation-pinball checkpoint.
Early stopping, dropout and weight decay limit overfitting; these settings are a fixed
experiment configuration, not the result of an exhaustive hyperparameter search.

All official fits use seed 42 and training hospitals' training weeks. The final-test
command repeats that fitting/selection procedure and then freezes preprocessing and
weights. There is **no train-plus-validation refit** in the official ladder. Test
forecasts may use observations from earlier test weeks, but never update fitted weights
from test targets. This is rolling one-week forecasting, not a single multi-week forecast.
Implementation: [ladder_models.py](src/smartops/ladder_models.py).

### Scoring and success criteria

The [shared scorer](src/smartops/evaluate.py) aligns predictions by hospital and target
week, validates saved targets, rejects duplicate keys, and uses identical finite rows
for every model in a comparison. Official models must predict every row with a known
target and persistence input; missing model predictions fail evaluation rather than
silently making the test easier. Row counts, exclusions and SHA256 fingerprints are saved.

- **MAE in beds:** mean absolute error across eligible hospital-weeks; lower is better.
- **Skill:** `100 * (1 - model_MAE / persistence_MAE)` on the same rows.
- **Hospital win share:** fraction of hospitals with lower mean MAE than persistence.
  This supplements pooled MAE, whose error magnitude can be dominated by large facilities.
- **Uncertainty:** quantile pinball loss, p10-to-p90 interval coverage and mean width.
- **Staffing cost** ([staffing.py](src/smartops/staffing.py)), which replaced the original
  p90 shortfall-rate check:
    - **Mistakes and their prices:** each hospital-week can run short (an agency nurse fills
      the gap) or leave beds idle (a regular nurse is paid for an empty bed). An idle
      bed-week costs 1 unit; a short one costs the cost ratio.
    - **The staffing rule:** the newsvendor rule says to staff to the forecast quantile
      ratio / (ratio + 1). We score every plan at 20 levels, from 1 : 1 to 19 : 1.
    - **Three sourced scenarios on that range:** overtime 1.5 : 1 (FLSA); agency 2.5 : 1
      (Ban & Rudin, 2019); and a patient-safety stance at 9 : 1. Intermediate ratios such as
      3 : 1 are ordinary grid points, not prices we claim a source for: published travel-nurse
      pay is about 2–2.5x staff pay, which is the agency scenario already.
    - **Dollars:** about $1,590 per bed-week (168 hours ÷ 5 patients per nurse × $47.32 BLS
      RN wage). This changes the units, never the ranking.
- **Comparators and calibration:**
    - **Comparators:** persistence + margin and LightGBM + margin, where the margin is
      k × √(last week's beds), the square-root staffing rule (Halfin & Whitt, 1981). It was
      the strongest simple rule we tested. Size-band margins are a robustness check.
    - **Calibrating the MLP:** each quantile gets a conformal correction (Romano et al.,
      2019), learned per hospital-size band.
    - **Where these are learned:** on validation, from a hash-chosen half of the training
      hospitals, with all plans scored on the other half and on unseen hospitals. For test,
      from all of validation.
    - Sources and the reason for every number:
      [docs/sources-and-rationale.md](docs/sources-and-rationale.md).

The implemented proposal checks require at least 3% point skill, positive skill on unseen
hospitals, and beating persistence for more than half of training hospitals. The 80%
interval should cover 77-83% of targets. These are descriptive thresholds; no confidence
intervals or significance tests are reported.

The original staffing check ("lower p90 shortfall frequency than persistence + 7.3 beds")
is still computed in [evaluate.py](src/smartops/evaluate.py) but no longer used as the
verdict. Both rules aim at about 10% shortfalls, so comparing shortfall frequency was close
to a coin flip and ignored how large each shortfall was and how many beds sat idle.

## Official validation results

These are the final committed models (commit `fbb4a5f`): the 20-level MLP, after the
holiday-flag fix. Scoring uses the shared harness in [evaluate.py](src/smartops/evaluate.py).
Every official model and persistence use **100,151 identical validation rows** from training
hospitals and **25,278** from held-out hospitals. Fits use only training weeks and training
hospitals; validation selects iterations and epochs.

| Model | Val rows | Val MAE (beds) | Skill vs. persistence | Unseen-hospital skill |
|---|---:|---:|---:|---:|
| Persistence | 100,151 | 4.748 | 0.0% | 0.0% |
| Monthly baseline (last 4 weeks' average) | 99,187 | 4.922 | -3.0% | -1.8% |
| Momentum | 100,151 | 4.632 | 2.4% | 2.5% |
| Linear | 100,151 | 4.555 | 4.1% | 4.4% |
| LightGBM check | 100,151 | 4.381 | 7.7% | 8.0% |
| Quantile MLP median | 100,151 | 4.409 | 7.2% | 7.4% |

The monthly baseline has no fitted parameters and needs four finite prior weeks. Its
skill uses persistence MAE **4.779 on the same 99,187 validation rows**; on 25,050
unseen-hospital validation rows, monthly MAE is **4.790** against persistence **4.706**.
The current baseline command scores monthly on validation only. An earlier run scored
this baseline on test before the validation-only spec was supplied; no ladder model was
retrained or retested. We do not use or report that test score in the comparison. Run
`uv run smartops baselines` to reproduce the validation result in
`data/processed/baselines.json`.

The MLP's 80% interval covers 80.4% of training-hospital validation targets and 80.4% for
held-out hospitals, within the proposed 77–83% band. Extending the MLP from 3 to 20
quantiles also improved its median (MAE 4.443 → 4.409).

Validation staffing results (agency level, 2.5 : 1; scored half of training hospitals):

| Plan | Cost saving vs baseline |
|---|---:|
| Calibrated MLP | 11.3% |
| LightGBM + margin | 10.0% |

After calibration, every staffing level from 50% to 95% holds within 0.6 points of its target,
and within about 1.5 points in every hospital-size band.

One pre-test experiment was **reverted under a rule fixed in advance**: adding hospital size
as an input improved LightGBM slightly but worsened the MLP's MAE by 0.7%. Details are in
[docs/qc-and-business-implications.md](docs/qc-and-business-implications.md).

### Validation artifacts and tracking

The ladder saves `data/processed/ladder_predictions.parquet` and
`data/processed/ladder_metrics.json`. It starts an MLflow parent run before
loading inputs, starts a child run before each model fit, and links each validation
score run to its fit. Runs include parameters, seed, source snapshots, package
versions, feature-file SHA256, row fingerprints, group metrics and output artifacts.
Exceptions produce an actual `FAILED` run and a traceback artifact. The same lifecycle
wrapper also covers the baseline entry point.

Engineered features are shared in [features.py](src/smartops/features.py). Imputers,
scalers, state encoders and category vocabularies are fitted using training rows.
By default the official loader filters out test rows and limits clean history to validation
origins. The explicit `final-test` command opens test rows only after fitting and selection.

### Saving and reusing fitted models

We save the selected models before scoring, under
`models/<parent-run-id>/` at the project root, outside the ignored data directory.
Each fit gets its own directory, and MLflow
stores the same bundle under the parent run's `models` artifacts. The metrics JSON
records `models_path`, so we can connect predictions to the exact fitted objects.

The bundle contains:

- `mlp_weights.pt`: the MLP checkpoint selected by validation pinball loss.
- `preprocessors.pkl`: the fitted linear pipeline and the fitted LightGBM and MLP
  preprocessors, including training medians, scaling and category encodings.
- `lightgbm.txt`: the native tree model at its selected iteration.
- `manifest.json`: the MLP state-to-index map and architecture, momentum coefficient,
  feature order, quantiles, training residual p90, fit run IDs, source/input hashes,
  package versions and checksums for the saved files.

Loading does not train models, start an MLflow run, or open test data. Use the locked
environment and load only our trusted bundles: the sklearn objects use Python pickle.
Checksums detect accidental file damage; they do not establish who created a bundle.
The feature table and cleaned history must match the fit, because saved preprocessors
do not replace the shared feature-generation code.

**The evaluated bundle** is `models/658490bf033d4f8ba606a115240e5231/`, from MLflow parent
run `658490bf033d4f8ba606a115240e5231` (the single `final-test` run of 2026-11-15). It holds
the 20-level MLP.

It is the only bundle kept in Git; `.gitignore` excludes every other run folder. An earlier
3-level bundle (`1ba4b8f0…`, 2026-11-14) was removed, because the current code refuses to load
a bundle whose quantile levels differ. Reloading the evaluated bundle reproduces all 125,429
evaluated validation predictions exactly.

We can use a saved bundle directly, without another fit:

```bash
uv run python - <<'PY'
from pathlib import Path

from smartops.features import load_model_rows
from smartops.ladder_models import load_ladder_models

processed = Path("data/processed")
models = load_ladder_models(Path("models/658490bf033d4f8ba606a115240e5231"))
rows = load_model_rows(processed / "features.parquet")  # excludes test by default
validation = rows.loc[
    rows["period"].eq("val") & rows["y"].notna() & rows["beds_lag1"].notna()
]
predictions = models.predict(validation)
predictions.to_parquet(processed / "reloaded_validation_predictions.parquet", index=False)
PY
```

`predict()` preserves input order and hospital groups and returns all four point
forecasts plus the MLP's 20 quantile levels (columns `quantile_mlp_p5` … `quantile_mlp_p95`,
including `quantile_mlp_p71.4`). It only needs engineered inputs and finite `beds_lag1`;
labels are optional. Missing numeric features use saved training medians, and unseen
states keep the reserved MLP code. After moving a bundle to another machine, pass its
new directory to `load_ladder_models()` instead of the old absolute `models_path`.
For future `ladder` runs, read `models_path` from `data/processed/ladder_metrics.json`
to select that run's bundle. We keep the fitted bundles in [models/](models/) so they
can be committed to GitHub and loaded by teammates without refitting. Generated data
and local MLflow logs remain excluded from Git.

Older runs saved predictions and metrics but not fitted weights. We cannot recover
those weights from predictions. A new fit creates a new bundle and run ID; it does not
retroactively add models to an earlier evaluation.

All current bundles and scores use the corrected cross-year holiday flag. The loader
checks each day's calendar year, so a week starting 2023-12-31 includes New Year's Day 2024.

## Final test results

We scored the test period (**2023-07-02 through 2024-04-21**) **once**, on 2026-11-15, from
commit `fbb4a5f`, after a pre-flight check. The procedure:

- Models are fitted on training weeks from training hospitals only, with iterations and
  checkpoints selected on validation.
- There is no train-plus-validation refit, and no weight is updated from test targets.
- Each forecast is one week ahead and may use observations from earlier test weeks as
  origin-time history.
- The refit inside `final-test` reproduced the validation MAEs exactly (4.381 / 4.409), so the
  scored models are the validated ones.

Every official model uses the same **165,195 test rows from training hospitals** and
**41,844 test rows from unseen hospitals**. Missing targets or persistence inputs exclude
2,247 and 479 rows respectively; no model drops any further eligible rows.

| Model | Training-hospital test MAE | Skill | Hospitals beaten | Unseen-hospital test MAE | Skill | Hospitals beaten |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 4.859 | — | — | 4.734 | — | — |
| Momentum | 4.747 | 2.3% | 74% | 4.629 | 2.2% | 74% |
| Linear | 4.668 | 3.9% | 66% | 4.548 | 3.9% | 67% |
| **LightGBM check** | **4.398** | **9.5%** | 82% | **4.296** | **9.3%** | 82% |
| Quantile MLP median | 4.469 | 8.0% | 84% | 4.363 | 7.8% | 84% |

Linear, LightGBM and the MLP pass the proposed point-accuracy and generalization checks.
Momentum falls below the proposed 3% skill threshold. Its coefficient (φ ≈ −0.15) shows
mild **reversal**: a hospital that rose by 10 beds tends to give back about 1.5 the next
week.

| MLP uncertainty | Training hospitals | Unseen hospitals |
|---|---:|---:|
| 80% interval coverage | 80.2% | 80.1% |
| Mean 80% interval width (beds) | 13.31 | 12.98 |
| Pinball loss p10 / p50 / p90 | 1.130 / 2.235 / 1.067 | 1.100 / 2.182 / 1.070 |

**Staffing cost on test.** The table shows the saving vs persistence + square-root margin.
Margins and the MLP's calibration were learned on validation only.

| Cost scenario (short : idle) | Staff to | LightGBM + margin | Calibrated MLP | Unseen hospitals, calibrated MLP |
|---|---|---:|---:|---:|
| Equal costs (1 : 1) | 50% | **9.5%** | 8.0% | 7.9% |
| Overtime (1.5 : 1) | 60% | 10.4% | 10.3% | 9.6% |
| **Agency (2.5 : 1)** | **71.4%** | 11.5% | **12.6%** | **11.5%** |
| 3 : 1 (grid point) | 75% | 11.9% | **13.3%** | 12.0% |
| Safety stance (9 : 1) | 90% | 13.3% | **17.2%** | 15.4% |

- **In dollars:** at the agency ratio, the calibrated MLP avoids about **$79k a year of
  staffing-mismatch cost for an average hospital** ($71k at unseen hospitals). At 9 : 1 it
  is about $181k. These use the cited cost assumptions; they are a proxy, not audited savings.
- **Calibration on test:** after calibration, every level from 50% to 95% holds within
  +1.3 points of its promise, erring slightly toward over-staffing. The raw MLP was up to
  1.9 points short.
- **Test matches or exceeds validation** on every headline number, including the winter
  2023–24 season.

Full outputs:

- `data/processed/ladder_test_metrics.json` and `data/processed/ladder_test_predictions.parquet`
- `data/processed/final_test/` (selection predictions, `evaluation.json`, `metrics.csv`,
  `evaluation_rows.parquet`)
- `data/processed/staffing/test/` (`staffing_costs.csv`, `calibration.csv`,
  `cost_saving.png`, `reliability.png`)

MLflow parent run: `658490bf033d4f8ba606a115240e5231` (`ladder-final-test`), with
`test-persistence`, `test-momentum`, `test-linear`, `test-lightgbm` and `test-quantile_mlp`
score runs.

**For the team: do not re-score test after any change.** The test period has been used once,
on frozen code. Graders can run `final-test` on this commit to *reproduce* the numbers above;
any change to models, features, calibration or cost assumptions followed by a test run would be
tuning on test, and would have to be reported as post-hoc.

Charts from this run (also in [docs/figures/](docs/figures/)):

![Staffing cost saving vs cost ratio, test period](docs/figures/test_cost_saving.png)

![Calibration gap per MLP level, test period](docs/figures/test_calibration.png)

**How the committed figures are produced.** `smartops staffing` writes both charts beside the
CSVs they are drawn from, under `data/processed/staffing/<run>/`; `data/processed/` is
git-ignored, so the copies used by the report and the deck are committed to `docs/figures/`
under run-prefixed names. Regenerating a chart means rerunning the staffing command and copying
the result across:

| Generated by `smartops staffing` | Committed as |
|---|---|
| `data/processed/staffing/validation/cost_saving.png` | `docs/figures/validation_cost_saving.png` |
| `data/processed/staffing/validation/reliability.png` | `docs/figures/validation_calibration.png` |
| `data/processed/staffing/test/cost_saving.png` | `docs/figures/test_cost_saving.png` |
| `data/processed/staffing/test/reliability.png` | `docs/figures/test_calibration.png` |

Redrawing reads only those CSVs, so it never retrains a model:

```bash
uv run python -c "from smartops.staffing_charts import staffing_charts; staffing_charts('data/processed/staffing/test', 'Test period (Jul 2023 - Apr 2024)')"
```

`docs/figures/data_beds_weekly.png` is separate: it is built by
[docs/figures/make_data_figure.py](docs/figures/make_data_figure.py) from the cleaned tables.

## Completed audits

`smartops audit` produces these machine-readable reports in `data/processed/audit/`:

- `data/processed/audit/evaluation.json`: common-row scores, row counts,
  exclusions, row SHA256s and the proposal's pass/fail checks.
- `data/processed/audit/evaluation_rows.parquet`: exact rows and
  predictions behind each comparison. Missing official predictions fail the audit.
- `data/processed/audit/leakage_audit.json`: 17 checks over all 968,688
  feature rows; zero mismatches in lags, next-week labels, dates, split membership,
  calendar values or origin-time state/subtype attributes.
- `data/processed/audit/mlflow_audit.json`: run inventory, artifacts,
  provenance, lifecycle status and historical repairs/imports.

Our leakage review corrected a latent code path: the cleaner now carries
attributes forward from reports available at each week instead of copying the last
report backward. Ladder preprocessing and state vocabularies use training rows only.
The supplied state and subtype values already match their as-of values, so the
feature table did not need to be rebuilt. Tests perturb future attributes, targets
and history and verify that earlier inputs remain unchanged. Publication/revision
timestamps are absent, so the audit cannot certify real-time source availability.
The hospital holdout roster is fixed retrospectively for this evaluation.

Test-set history (also stated at the top):

- the test period was scored before the final evaluation as a pipeline check, and in one
  earlier official run of a previous model version;
- no choice was made because of those numbers;
- the final models were scored on test once (2026-11-15).

Current validation and test reports compare only the ladder models and persistence,
retaining the full eligible population.

Our historical MLflow audit corrected one run explicitly tagged `FAILED` but
incorrectly marked `FINISHED`. Saved experiment bundles were imported as
`legacy_artifact_import` runs, with unknown original run times and no claim of
reproduced training. Original artifacts are preserved in those runs. Unlogged
historical attempts without surviving artifacts cannot be reconstructed.

To repeat the idempotent historical repair/import:

```bash
uv run smartops audit --repair-tracking --backfill
```

Backfill now considers the saved ladder bundle only.
Existing MLflow records remain historical evidence of past runs, including retired
experiments; they are not part of the active model roster or current comparisons.
Newly changed artifact bundles receive new imports; existing signatures are skipped.
MLflow uses `data/processed/mlflow.db` by default. Test runs
use temporary tracking databases and do not enter the project experiment inventory.

## Reproducing the pipeline and preparing a submission

### Rebuilding generated data

**We can rebuild the data and rerun validation with the commands below, provided
the environment and source download are available.**
Running only [ladder_models.py](src/smartops/ladder_models.py) is not an end-to-end entry
point: it defines model functions and has no script entry point. Use the `smartops` CLI
from the project root.

A full rebuild on a fresh clone, with a fresh dependency install and source download, was
verified on 2026-11-16 (macOS, Apple silicon): every reported number reproduced, with the small
MLP differences described in [For graders: run it locally](#for-graders-run-it-locally). The
recorded final evaluation itself used the existing data. A new machine's installation or the
external download can still fail; if the download drops, rerun `uv run smartops data`.

After deleting generated files, run `data` and `ladder` before `audit`: the audit
requires cleaned history, features and ladder validation predictions. `final-test`
fits the ladder, generates its own test predictions and rescores those predictions.
Neither command requires prediction files from any separate model experiment.

### Data and validation command order

Use Python 3.12, as specified by [.python-version](.python-version), and
[uv](https://docs.astral.sh/uv/). Preserve [pyproject.toml](pyproject.toml) and
[uv.lock](uv.lock); the lock file records the resolved dependency versions.
The download requires internet access and approximately 481 MB for the raw CSV alone;
allow additional space for the environment, derived tables, models and MLflow artifacts.

**On macOS:** LightGBM needs the OpenMP runtime, so run `brew install libomp` once before
`uv sync`. (Mac users also hit a deadlock between LightGBM's and PyTorch's OpenMP libraries;
the code now avoids it by running PyTorch single-threaded on macOS, so no workaround is
needed.)

Run each command from the project root and proceed only after it succeeds:

```bash
uv sync --locked
uv run smartops info
uv run smartops data        # download, verify, ingest, clean, features (~5 min)
uv run smartops ladder      # fit the ladder, score validation (~1.5 min)
uv run smartops staffing    # staffing cost + calibration + charts on validation
uv run smartops audit
```

The final test sequence was run once by the team, on frozen code (see
[Final test results](#final-test-results)). To reproduce those numbers on a fresh copy:

```bash
uv run smartops final-test        # refit, score test once, refresh the audit
uv run smartops staffing --test   # staffing cost + calibration + charts on test
```

`data` performs download/verification, ingestion, cleaning and feature generation in
order and creates missing output directories. `ladder` creates the validation artifacts
required by `audit`, including the retained ladder LightGBM, and saves the fitted models.
The separate `baselines` command also scores test data, so it is kept out of the
validation sequence. `final-test` repeats the fixed
training/validation procedure, scores test, writes the comparison and refreshes the
MLflow inventory. Fresh fits create new run IDs and may differ across package/hardware
environments; no fresh-run duration is guaranteed.

For verification after setup:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

At the final evaluation (commit `fbb4a5f`), all 60 automated tests passed, along with lint
and formatting. The suite has grown since (it now also covers the LLM interface: 184 tests
pass on `main`). The tests include:

- saving and loading the full ladder with synthetic data, unseen states and missing numeric
  inputs, plus rejection of damaged bundles;
- leakage perturbation tests;
- non-crossing of the 20 MLP quantiles;
- the newsvendor cost math, checked against 200,000 simulated weeks;
- calibration within each hospital-size band;
- a guard that refuses test rows in staffing calibration.

They use temporary tracking databases.

Historical `audit --repair-tracking --backfill` is for preserving/importing old artifacts;
it is not needed to log a newly executed full pipeline.

### What to preserve before removing generated data

For a submission rebuild, use a separate copy rather than erase the only evaluated copy.
Keep the code, tests, documentation, dependency files and **[data/raw/SHA256SUMS](data/raw/SHA256SUMS)**.
The reference raw-data SHA256 is:

```text
b3ef37e7e8d9888ff241caab83ec43be7e26be3c592a5a4e120acbf541edea7f
```

Deleting the whole data directory also deletes that reference checksum. The downloader
will then record the newly downloaded file's checksum, which verifies that download
against itself rather than proving it matches the evaluated snapshot. Keep the original
checksum when omitting the large CSV from the submission. If the CSV already exists
but its checksum file is missing, verification fails.

Back up `data/processed/` (including `mlflow.db`), [models/](models/) and `mlruns/`
to retain the submitted run evidence. Deleting the database loses the old run
metadata; retraining creates new runs and does not reconstruct historical failures.
Artifact locations can contain absolute paths, so copying the database alone is not a
portable MLflow archive. Close a running local MLflow server before moving its database.

### Viewing MLflow experiments

From the project root:

```bash
uv run mlflow ui --backend-store-uri sqlite:///data/processed/mlflow.db --port 5000
```

Open `http://127.0.0.1:5000`, select **Model training**, and open
**smartops-model-ladder**. The GenAI trace overview is not the model-run table.
Parameters, metrics and run status are stored in `data/processed/mlflow.db`;
local artifacts for the recorded experiment are under `mlruns/`.
This is local tracking; an online tracking service has not been configured.

## Repository guide

| Location | Purpose |
|---|---|
| [src/smartops/data](src/smartops/data/) | Download, ingestion and cleaning |
| [features.py](src/smartops/features.py) | Shared target, lag table and causal engineered features |
| [ladder_models.py](src/smartops/ladder_models.py) | Official momentum, linear, LightGBM and 20-level quantile MLP fitting/scoring |
| [staffing.py](src/smartops/staffing.py) / [staffing_charts.py](src/smartops/staffing_charts.py) | Newsvendor staffing cost, square-root margins, conformal calibration, slide charts |
| [evaluate.py](src/smartops/evaluate.py) / [audit.py](src/smartops/audit.py) | Shared metrics, prediction alignment, leakage and tracking audits |
| [tracking.py](src/smartops/tracking.py) | MLflow run lifecycle and provenance |
| [cli.py](src/smartops/cli.py) | Commands for reproducing the pipeline |
| [scripts/reproduce.py](scripts/reproduce.py) | One command that runs the pipeline and checks every number quoted in the talk and report |
| [tests](tests/) | Automated tests, including leakage, scoring and frozen test evaluation |
| `data/processed/` | Generated features, predictions, metrics and tracking database |
| [models/](models/) | The evaluated model bundle (fitted preprocessors, state maps, weights); other run folders are git-ignored |
| [docs/steps/02-data.md](docs/steps/02-data.md) | Earlier data-stage decisions and handoff; this README describes the final modeling protocol |
| [docs/steps/04-uncertainty.md](docs/steps/04-uncertainty.md) | Staffing and uncertainty work: decisions, progress and final test results |
| [docs/sources-and-rationale.md](docs/sources-and-rationale.md) | Every outside number and method: source, why we used it, how it helps; citations to verify |
| [docs/qc-and-business-implications.md](docs/qc-and-business-implications.md) | Pre-test quality check, the reverted experiment, and what the results mean for hospitals |
| [docs/figures/](docs/figures/) | Slide charts from the validation and test runs (staffing cost saving, calibration gap) |
| [docs/final-report.md](docs/final-report.md) | **The graded written report**: question, data, method, results, limitations, systems and toolchains, contributions, references |
| [docs/llm-interface-spec.md](docs/llm-interface-spec.md) | Build spec for the LLM explanation interface (facts, number check, replay log, 30-case evaluation) |
| [docs/monthly-baseline-spec.md](docs/monthly-baseline-spec.md) | Build spec for the monthly-mean baseline the TA asked for, and why it is scored on validation only |

## LLM explanation interface

**The job.** A coordinator sees "staff for 514 beds next week" and asks *why*. The interface
turns the facts behind that one recommendation into 3–5 plain sentences a non-technical reader
can act on. It is the project's **downstream extension** in the course's "LLM as an interface"
pattern.

**The design, in one line: code computes, the LLM only explains.**

1. `facts.py` builds a flat `dict` of the numbers behind one recommendation (last-week beds, the
   20 MLP quantile levels, the staffing plan at the chosen cost ratio, the simple-rule plan, the
   recent trend). This is deterministic and uses no LLM.
2. `explain.py` sends the facts to Claude and asks for 3–5 sentences, with a system prompt that
   forbids inventing numbers.
3. `numbers.py` extracts every number from the reply and rejects any that is not in the facts.
4. If the check fails, one retry with the offending numbers quoted back; if it still fails, the
   deterministic `template.py` explanation is used as a fallback, and the case is labelled
   `template_fallback` in the results.

**Replay without an API key.** Every live call is logged to `llm/calls.jsonl` with its prompt,
provider, model, raw response, usage, timestamp and a SHA-256 request key. The default mode is
**replay**: with no key, the answers come from the log. `uv run smartops llm-eval --human-summary`
shows the committed scores; `uv run smartops llm-eval --force` replays all 30 calls but rewrites
`llm/eval/results.csv` and blanks its human scores, so back that file up first. The team used Claude Opus 5.5 (Anthropic) for the one live run.

```bash
uv run smartops llm-eval --human-summary   # tally the committed scores (no key needed)
uv run smartops llm-eval --force           # replay the 30 cases; overwrites results.csv human scores
uv run smartops explain --hospital 040114 --week 2023-05-21 --ratio 2.5
```

**Evaluation on 30 hand-labelled cases.** Cases are picked deterministically (seed 42),
stratified by hospital size × forecast direction × recent trend, so every stratum has at least
one case. Each case's facts are frozen in `llm/eval/facts.jsonl` before anyone sees an LLM
output. Two labellers (Suhani plus one teammate) wrote the expected direction, main driver and
plan-vs-last-week **before** the live run, working from `llm/eval/labelling_sheet.md`, which
shows facts only.

Scoring:

- **Automatic:** every explanation must pass the number check (both first try and final); the
  forecast direction detected in the text must match the label.
- **Human (Step 7d):** two reviewers score `direction_confirmed`, `driver_correct`,
  `unsupported_claim` (y/n), and rate clarity 1–3 for **both** the LLM and template text, side
  by side with the source hidden. `uv run smartops llm-eval --human-summary` tallies the result.

**Deletion test.** The deterministic template explanation is kept and rated alongside the LLM
one. If the template is just as clear, the LLM adds no value and we say so. If the LLM reads
better (shorter sentences, a clear driver in words rather than a template slot), it passes the
course's deletion test and we say what specifically is gained.

**Example output** (one case, replayed from `llm/calls.jsonl`):

```
Hospital 040114, target week 2023-05-21, cost ratio 2.5x.
Last week this hospital had 506.9 occupied beds, and the recent trend is stable. The forecast
for next week is 508.4 beds, with an 80% range of 499.9 to 518.0 beds. Because running short
costs 2.5x as much as an idle bed, the plan is 514.0 beds (about 102.8 nurses on duty), above
the forecast and aimed at covering demand 71.4% of weeks. That is 0.6 beds fewer than the
simple rule of last week's census plus a square-root safety margin.
```

**Scope and refusals.** The interface only explains recommendations the code has already
produced on validation rows. It does **not** take questions outside that scope (what-if
scenarios, clinical advice, hospitals or weeks not in `llm/eval/facts.jsonl`), and does not
touch test predictions. Spec: [docs/llm-interface-spec.md](docs/llm-interface-spec.md).

**Results** (30 cases, one live run with Claude Opus 5.5; scores in
[llm/eval/results.csv](llm/eval/results.csv)):

| Check | Result |
|---|---:|
| Number check passed, first try (no retry, no template fallback) | 30 / 30 |
| Forecast direction confirmed by the human reviewer | 7 / 30 |
| Main driver correct | 8 / 30 |
| Unsupported claim flagged | 5 / 30 |
| Clarity, LLM explanation (1–3) | 2.07 |
| Clarity, deterministic template (1–3) | 2.27 |

- **The guardrail works:** no explanation contained a number that was not in the facts, so the
  number check never had to retry or fall back.
- **The explanation quality does not:** the automatic direction detector found a clear
  direction in only 4 of 30 texts, and reviewers confirmed the direction in 7 and the main
  driver in 8. The LLM tends to restate the numbers rather than say plainly whether next week
  is up, down or flat, and why.
- **Deletion test: the LLM does not pass it on clarity.** The template was rated as clear in 24
  cases and clearer in 6; the LLM was never rated clearer. On these 30 cases, the deterministic
  template gives the coordinator the same information at least as clearly, with no API cost.
  A next step would be a prompt that must open with the direction and the main driver.

## Credits and AI assistance

The data source is the US HHS facility-level hospital-capacity dataset linked above.
We used AI coding assistance for implementation, audits and documentation. Reported
metrics come from executed experiments and saved evaluation artifacts; methodological
limitations and unsuccessful checks are included alongside the improvements.

Full credits are in [CREDITS.md](CREDITS.md): the data source, every cited paper, the
software, and **which AI assistant each team member used and for what**.
