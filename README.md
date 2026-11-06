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
```

This writes `data/clean/beds_weekly.parquet` (one row per hospital per week),
`data/clean/counts.json` (every count we report), and `data/processed/features.parquet`
(the shared model inputs and next-week target). Decisions and numbers:
[docs/steps/02-data.md](docs/steps/02-data.md).

## Results

_Filled in as the project progresses: baseline vs model on held-out data, interval coverage,
staffing shortfall, and a documented failure case._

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
