# SmartOps-Health

**Forecasting next week's hospital bed occupancy, and staffing for the uncertainty.**

06-763 Systems and Toolchains for AI Engineers · final project

Can a probabilistic forecast of a hospital's occupied inpatient beds one week ahead beat
"next week looks like this week" on weeks and hospitals it never saw? And does staffing to its
upper quantile reduce shortfalls? The users are hospital capacity managers and nurse staffing
coordinators, who set next week's schedule before demand is known.

> 🚧 Under active development.

## Data

US HHS, *COVID-19 Reported Patient Impact and Hospital Capacity by Facility*
([healthdata.gov `anag-cw7u`](https://healthdata.gov/d/anag-cw7u)), public domain as a U.S.
Government work. Data is never committed; download scripts rebuild `data/` from source.

```bash
uv run smartops data        # download (481 MB, checked against SHA256SUMS) → ingest → clean → features
uv run smartops baselines   # persistence and seasonal naive MAE on val and test
uv run smartops ladder      # Stage 1 momentum/linear + Stage 2 quantile MLP/LightGBM check
```

This writes `data/clean/beds_weekly.parquet` (one row per hospital per week),
`data/clean/counts.json` (every count we report), and `data/processed/features.parquet`
(the shared model inputs and next-week target). Decisions and numbers:
[docs/steps/02-data.md](docs/steps/02-data.md).

## Results

Validation-only results from `data/processed/ladder_metrics.json` (test remains unopened):

| Model | Val MAE (beds) | Skill vs. persistence | Unseen-hospital skill |
|---|---:|---:|---:|
| Momentum | 4.63 | 2.4% | 2.5% |
| Linear | 4.57 | 3.8% | 4.2% |
| LightGBM check | 4.42 | 6.9% | 7.3% |
| Quantile MLP median | 4.46 | 6.1% | 6.4% |

The quantile MLP's 80% interval covered 80.2% of validation targets (within the proposed
77–83% band). Its p90 staffing shortfall rate was 10.0%, above the persistence-plus-error-range
comparison at 9.2%, while mean shortfall and idle beds were lower (0.41 vs. 0.81 beds and 7.01
vs. 8.13 beds). It does not pass the proposed staffing check because the shortfall rate is higher.
These are validation findings; do not treat them as final test results.

## Model ladder (validation only)

`uv run smartops ladder` fits the Stage 1 momentum and linear models and the Stage 2 quantile MLP
and LightGBM comparison. It scores validation rows for both training and held-out hospitals,
records model runs in MLflow, and writes `data/processed/ladder_predictions.parquet` and
`data/processed/ladder_metrics.json`. The command does not read test rows; reserve those for the
team's final evaluation.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install locked dependencies
uv run smartops info    # check install and data paths
uv run pytest           # run tests
```

## Repository layout

```
src/smartops/     installable package: one subpackage per pipeline stage
tests/            unit tests (run in CI)
notebooks/        narrative analysis; imports from src/, holds no core logic
data/             downloaded and cleaned data (git-ignored, rebuilt by scripts)
```

## Team

_Names and the lead for each part._

## Credits and AI use

See `CREDITS.md`.
