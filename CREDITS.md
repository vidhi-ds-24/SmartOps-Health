# Credits

## Data

- **US Department of Health and Human Services**, *COVID-19 Reported Patient Impact and Hospital
  Capacity by Facility* ([healthdata.gov `anag-cw7u`](https://healthdata.gov/d/anag-cw7u)).
  Public domain as a U.S. Government work. Snapshot verified by the SHA256 in
  [data/raw/SHA256SUMS](data/raw/SHA256SUMS).

## Methods and numbers from the literature

Full list, with what each source was used for and how it was checked:
[docs/sources-and-rationale.md](docs/sources-and-rationale.md).

- Ban, G.-Y., & Rudin, C. (2019). The Big Data Newsvendor: Practical Insights from Machine
  Learning. *Operations Research*, 67(1). Source of the 2.5 : 1 agency-nurse cost ratio and the
  1 : 5 nurse-to-patient ratio.
- Halfin, S., & Whitt, W. (1981). Heavy-Traffic Limits for Queues with Many Exponential Servers.
  *Operations Research*, 29(3), 567–588. Basis for the square-root safety margin.
- Koenker, R., & Bassett, G. (1978). Regression Quantiles. *Econometrica*, 46(1), 33–50. The
  pinball (quantile) loss.
- Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized Quantile Regression.
  arXiv:1905.03222. The calibration step.
- Needleman, J., et al. (2011). Nurse Staffing and Inpatient Hospital Mortality. *New England
  Journal of Medicine*. Context for the patient-safety cost scenario.
- U.S. Fair Labor Standards Act, 29 U.S.C. § 207. The 1.5x overtime rate.
- U.S. Bureau of Labor Statistics (2025). *Occupational Employment and Wages – May 2024*
  (news release). Registered-nurse mean wage, $47.32/hour.
- Travel-nurse pay figures: CEPR and Advisory Board (industry reports, not peer reviewed).

## Software

uv, Python 3.12, DuckDB, pandas, PyArrow, NumPy, scikit-learn, LightGBM, PyTorch, MLflow,
matplotlib, pytest, ruff and GitHub Actions. Exact versions are in [uv.lock](uv.lock).

## AI assistance

Generative AI was used as an engineering tool, as the course allows. Every modeling, data and
reporting decision was made by the team. Each member reviewed, ran and can explain the code
they are credited with, and the team takes responsibility for all of the project's code,
results and claims.

**Coding assistants are not the project's LLM component.** The LLM component (the
explanation interface, if included) is documented separately in the README, with every call
logged in `llm/calls.jsonl`.

| Member | Assistant(s) used | What for |
| --- | --- | --- |
| Vidhi Kothari | Claude Code (Anthropic, Claude Opus models) | Project planning and decision options; drafting code for the uncertainty and staffing work (quantile-ladder extension, conformal calibration, newsvendor cost evaluation, charts) and its tests; diagnosing the macOS OpenMP deadlock; pre-merge and pre-test quality checks; literature search and citation checking; drafting documentation (README sections, `docs/`). Vidhi made every decision and reviewed, ran and committed all of the code. |
| Madhav Agrawal | Codex (OpenAI) | Assistance implementing code for the model ladder, evaluation harness, monthly-mean baseline and audits. Madhav reviewed, ran and committed the code and retained responsibility for implementation decisions. |
| Jiyao Wang | Claude Code (Anthropic, Claude Opus models) | Drafting code and tests for the data pipeline (download and checksum, ingestion, cleaning, recovery of suppressed values, the complete weekly grid, the shared feature table); the clean-machine reproduction test and the "For graders" README section; building and checking the submission zip; the data slides and speaker notes. Jiyao made every data decision and reviewed, ran and committed the code. |
| Suhani Ingle | Claude Code (Anthropic) | Drafting code and tests for the LLM interface, numerical verification, replay logging, debugging, and documentation. Suhani made every implementation decision and reviewed, ran, and committed the code. |