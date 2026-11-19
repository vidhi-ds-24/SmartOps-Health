"""Step 7 of the LLM interface: the 30-case evaluation (spec section 4, Step 7).

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code).
Original work for SmartOps-Health.

Two stages, matching the order the spec requires
------------------------------------------------
1. PREPARE (`smartops llm-eval --prepare`, Step 7a). Needs the data and the frozen model.
   - Pick 30 cases, deterministically (seed 42), stratified (see select_cases()).
   - Freeze their facts in llm/eval/facts.jsonl. Evaluation reads these frozen facts, so a
     grader whose rerun differs in the last decimal still replays exactly the same prompts.
   - Write llm/eval/labels.csv as a BLANK template. Two people fill it in from the facts,
     BEFORE anyone looks at an LLM explanation (Step 7b). Nothing here ever fills a label.
2. RUN (`smartops llm-eval`, Steps 7c/7d). Needs no data, no model and, in the default replay
   mode, no API key: it reads only the frozen files and llm/calls.jsonl.
   - Refuses to run while any label is blank, so the explanations cannot be seen before
     labelling (override: --allow-unlabelled, e.g. for a dry run by someone who is not a
     labeller).
   - Explains every case (LLM, number check, retry, template fallback), also writes the
     template text for the deletion test, and fills the AUTOMATIC scores in results.csv.
   - Human-scored columns are left blank for Step 7d, and an existing results.csv that
     already has human scores is never overwritten.

Only explainable validation rows are ever used: FactsBuilder exposes the two evaluation
groups (training hospitals' scored half, unseen hospitals), never the calibration half, and it
never loads test rows.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from smartops.config import PROJECT_ROOT
from smartops.llm.explain import explain
from smartops.llm.numbers import number_check
from smartops.llm.template import template_explanation

EVAL_DIR = PROJECT_ROOT / "llm" / "eval"
N_CASES = 30
SEED = 42
EVAL_COST_RATIO = 2.5  # the headline agency scenario (staffing level 71.4%)

# Spec strata: hospital size band (beds last week) x forecast direction x trend.
SIZE_BANDS = (("small", 50.0), ("medium", 200.0), ("large", float("inf")))  # <=50, 50-200, >200
GROUPS = ("train_hospitals_eval_half", "unseen_hospitals")

CASE_COLUMNS = (
    "case_id",
    "hospital_pk",
    "target_week",
    "evaluation_group",
    "size_band",
    "forecast_direction",
    "trend",
    "stratum",
    "cost_ratio",
)
# The hand labels (spec Step 7b). Allowed values are listed so labellers stay consistent.
LABEL_COLUMNS = (
    "case_id",
    "expected_direction",
    "main_driver",
    "plan_vs_last_week",
    "labeler",
    "notes",
)
LABEL_VALUES = {
    "expected_direction": {"up", "down", "flat"},
    "main_driver": {
        "rising trend",
        "falling trend",
        "returning to normal",
        "holiday or season",
        "stable",
    },
    "plan_vs_last_week": {"above", "below"},
}
# Scored by a person in Step 7d. Left blank by the automatic run.
HUMAN_COLUMNS = (
    "direction_confirmed",
    "driver_correct",
    "unsupported_claim",
    "clarity_llm",
    "clarity_template",
)
RESULT_COLUMNS = (
    "case_id",
    "hospital_pk",
    "target_week",
    "stratum",
    "evaluation_group",
    "source",
    "attempts",
    "number_check_pass_first_try",
    "number_check_pass_final",
    "offending_first_try",
    "error",
    "expected_direction",
    "direction_detected",
    "direction_auto_correct",
    *HUMAN_COLUMNS,
    "explanation",
    "template_explanation",
)


# =======================================================================================
# Stage 1: prepare (needs pandas, the data and the frozen model)
# =======================================================================================


def size_band(beds_last_week: float) -> str:
    for name, upper in SIZE_BANDS:
        if beds_last_week <= upper:
            return name
    raise ValueError(beds_last_week)  # pragma: no cover - inf is the last upper bound


def add_strata(rows):
    """Add size_band, forecast_direction, trend and stratum to FactsBuilder.explainable_rows().

    Uses only what is known at decision time: last week's beds, the model's median forecast
    and the 4-week slope. Never the actual outcome `y`.
    """
    # Imported here: facts.py loads pandas, which the run stage below does not need.
    from smartops.llm.facts import trend_label

    rows = rows.copy()
    rows["size_band"] = rows["beds_lag1"].map(size_band)
    # Direction of the forecast relative to last week (median above -> "up").
    rows["forecast_direction"] = (rows["quantile_mlp_p50"] > rows["beds_lag1"]).map(
        {True: "up", False: "down"}
    )
    rows["trend"] = rows["slope_4w"].map(trend_label)
    rows["stratum"] = rows["size_band"] + "/" + rows["forecast_direction"] + "/" + rows["trend"]
    return rows


def select_cases(rows, n_cases: int = N_CASES, seed: int = SEED):
    """Pick `n_cases` explainable rows, stratified, deterministic for a given seed.

    How:
    1. Drop rows whose trend is "unknown" (0.75% of rows, missing history): the spec's strata
       use rising / falling / stable only.
    2. Sort the rows (so the input order never matters), then shuffle each stratum's rows with
       numpy's generator seeded at 42.
    3. Round-robin over the strata, one case per stratum per pass, until there are n_cases.
       - First pass: the strata with the FEWEST eligible hospitals go first (ties by name).
         Because no hospital may be used twice, a rare stratum served last could find all its
         hospitals already taken; serving it first is what makes full coverage reliable.
       - Later passes: a seeded random order, so which strata get a 2nd case is up to seed 42.
       Each pick prefers the evaluation group with fewer cases so far (training hospitals'
       scored half vs unseen hospitals), and never reuses a hospital, so the 30 cases are 30
       different hospitals.
    4. Strata that still got no case are listed in cases.attrs["uncovered_strata"] (reported by
       prepare()), never silently dropped from the design.

    DEVIATION FROM THE SPEC: the spec asks for "2-3 per stratum", but 3 sizes x 2 directions x
    3 trends = 18 strata, and 2 per stratum would already be 36 > 30. With 30 cases, every
    non-empty stratum gets 1 case and 12 of them (chosen by the seed) get a 2nd.
    """
    import numpy as np

    rows = add_strata(rows)
    rows = rows.loc[rows["trend"].ne("unknown")]
    rows = rows.sort_values(["hospital_pk", "target_week"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    strata = sorted(rows["stratum"].unique())
    queues = {s: list(rng.permutation(rows.index[rows["stratum"].eq(s)])) for s in strata}

    # Rarest strata first in pass 1 (fewest distinct eligible hospitals).
    n_hospitals = rows.groupby("stratum")["hospital_pk"].nunique()
    first_pass_order = sorted(strata, key=lambda s: (n_hospitals[s], s))

    chosen: list[int] = []
    used_hospitals: set[str] = set()
    group_counts = Counter({g: 0 for g in GROUPS})
    first_pass = True
    while len(chosen) < n_cases:
        progress = False
        order = first_pass_order if first_pass else rng.permutation(strata)
        first_pass = False
        for stratum in order:
            if len(chosen) == n_cases:
                break
            preferred = min(GROUPS, key=lambda g: (group_counts[g], GROUPS.index(g)))
            candidates = [
                i for i in queues[stratum] if rows.at[i, "hospital_pk"] not in used_hospitals
            ]
            if not candidates:
                continue
            same_group = [i for i in candidates if rows.at[i, "evaluation_group"] == preferred]
            pick = (same_group or candidates)[0]
            queues[stratum].remove(pick)
            chosen.append(pick)
            used_hospitals.add(rows.at[pick, "hospital_pk"])
            group_counts[rows.at[pick, "evaluation_group"]] += 1
            progress = True
        if not progress:
            raise ValueError(
                f"only {len(chosen)} distinct-hospital cases available, need {n_cases}"
            )

    cases = rows.loc[chosen].reset_index(drop=True)
    cases.insert(0, "case_id", [f"C{i + 1:02d}" for i in range(len(cases))])
    cases["cost_ratio"] = EVAL_COST_RATIO
    cases["target_week"] = cases["target_week"].dt.date.map(lambda d: d.isoformat())
    cases = cases[list(CASE_COLUMNS)].copy()
    cases.attrs["eligible_strata"] = strata
    cases.attrs["uncovered_strata"] = sorted(set(strata) - set(cases["stratum"]))
    return cases


def prepare(
    builder, eval_dir: Path = EVAL_DIR, force: bool = False, n_cases: int = N_CASES
) -> dict:
    """Write cases.csv, facts.jsonl and (only if absent) a blank labels.csv.

    The frozen files are never overwritten silently: pass force=True to re-select. labels.csv
    is NEVER overwritten, even with force, because it holds human work.
    """
    eval_dir = Path(eval_dir)
    cases_path, facts_path, labels_path = (
        eval_dir / "cases.csv",
        eval_dir / "facts.jsonl",
        eval_dir / "labels.csv",
    )
    if not force and (cases_path.exists() or facts_path.exists()):
        raise FileExistsError(
            f"{cases_path} or {facts_path} already exists (the cases are frozen). "
            "Use --force to re-select them; labels.csv is never overwritten."
        )
    cases = select_cases(builder.explainable_rows(), n_cases=n_cases)
    eval_dir.mkdir(parents=True, exist_ok=True)
    cases.to_csv(cases_path, index=False)
    with facts_path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in cases.itertuples():
            facts = builder.build(case.hospital_pk, case.target_week, case.cost_ratio).facts
            stream.write(json.dumps({"case_id": case.case_id, "facts": facts}) + "\n")
    wrote_labels = False
    if not labels_path.exists():
        with labels_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(LABEL_COLUMNS)
            for case_id in cases["case_id"]:
                writer.writerow([case_id] + [""] * (len(LABEL_COLUMNS) - 1))
        wrote_labels = True
    return {
        "cases": str(cases_path),
        "facts": str(facts_path),
        "labels": str(labels_path) + ("" if wrote_labels else " (kept existing file)"),
        "n_cases": len(cases),
        "by_group": dict(Counter(cases["evaluation_group"])),
        "strata_covered": int(cases["stratum"].nunique()),
        "strata_eligible": len(cases.attrs["eligible_strata"]),
        "uncovered_strata": cases.attrs["uncovered_strata"],
        "cases_per_stratum": dict(sorted(Counter(cases["stratum"]).items())),
    }


# =======================================================================================
# Stage 2: run and score (no pandas, no data, no model; replay needs no API key)
# =======================================================================================


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_frozen(eval_dir: Path = EVAL_DIR) -> tuple[list[dict], dict[str, dict], list[dict]]:
    """(cases, {case_id: facts}, labels), checked to describe the same case ids."""
    eval_dir = Path(eval_dir)
    cases = _read_csv(eval_dir / "cases.csv")
    with (eval_dir / "facts.jsonl").open(encoding="utf-8") as stream:
        facts = {e["case_id"]: e["facts"] for e in map(json.loads, filter(str.strip, stream))}
    labels = _read_csv(eval_dir / "labels.csv")
    ids = [c["case_id"] for c in cases]
    if set(facts) != set(ids) or [lab["case_id"] for lab in labels] != ids:
        raise ValueError("cases.csv, facts.jsonl and labels.csv list different case ids")
    return cases, facts, labels


def label_problems(labels: list[dict]) -> list[str]:
    """Blank or invalid labels, as readable messages. Empty list = labelling is complete."""
    problems = []
    for row in labels:
        for column, allowed in LABEL_VALUES.items():
            value = (row.get(column) or "").strip().lower()
            if not value:
                problems.append(f"{row['case_id']}: {column} is blank")
            elif value not in allowed:
                problems.append(f"{row['case_id']}: {column}={value!r} not in {sorted(allowed)}")
    return problems


# Keyword check for "direction correct" (spec: automatic check, then a human confirms).
_DIRECTION_WORDS = {
    "up": r"increases?|increasing|rises?|rising|higher|above|up|grows?|growing|climbs?|climbing",
    "down": (
        r"decreases?|decreasing|falls?|falling|lower|below|down|drops?|dropping|declines?|"
        r"declining|fewer"
    ),
    "flat": r"stable|steady|flat|similar|unchanged|same",
}


def detect_direction(text: str) -> str:
    """Direction the text gives the FORECAST: 'up', 'down', 'flat' or 'unclear'.

    Looks only at the first sentence that mentions the forecast (other sentences talk about the
    trend or the plan, which would confuse a keyword match). Exactly one direction family must
    appear, otherwise 'unclear' and the human decides. Deliberately crude: it is a first pass.
    """
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if "forecast" in sentence.lower():
            found = [
                name
                for name, words in _DIRECTION_WORDS.items()
                if re.search(rf"\b(?:{words})\b", sentence, re.IGNORECASE)
            ]
            return found[0] if len(found) == 1 else "unclear"
    return "unclear"


def _has_human_scores(path: Path) -> bool:
    if not path.exists():
        return False
    return any((row.get(c) or "").strip() for row in _read_csv(path) for c in HUMAN_COLUMNS)


def run_eval(
    client,
    eval_dir: Path = EVAL_DIR,
    allow_unlabelled: bool = False,
    force: bool = False,
) -> dict:
    """Explain the 30 frozen cases, write results.csv with the automatic scores, return a summary.

    Args:
        client: an LLMClient (replay by default) or a fake with complete(system, user).
        allow_unlabelled: run although labels.csv is incomplete (outputs become visible!).
        force: overwrite a results.csv that already contains human scores.
    """
    eval_dir = Path(eval_dir)
    cases, facts_by_case, labels = read_frozen(eval_dir)
    problems = label_problems(labels)
    if problems and not allow_unlabelled:
        raise RuntimeError(
            f"labels.csv is not complete ({len(problems)} problems, e.g. {problems[0]}). The "
            "labels must be written BEFORE looking at any explanation (spec Step 7b). Use "
            "--allow-unlabelled only for a dry run by someone who is not a labeller."
        )
    results_path = eval_dir / "results.csv"
    if _has_human_scores(results_path) and not force:
        raise FileExistsError(f"{results_path} already has human scores; use --force to replace")

    label_by_case = {row["case_id"]: row for row in labels}
    rows = []
    for case in cases:
        facts = facts_by_case[case["case_id"]]
        result = explain(facts, client)
        expected = (label_by_case[case["case_id"]].get("expected_direction") or "").strip()
        detected = detect_direction(result.text)
        rows.append(
            {
                "case_id": case["case_id"],
                "hospital_pk": case["hospital_pk"],
                "target_week": case["target_week"],
                "stratum": case["stratum"],
                "evaluation_group": case["evaluation_group"],
                "source": result.source,
                "attempts": result.attempts,
                # First try passed <=> the first answer was used as-is.
                "number_check_pass_first_try": int(result.source == "llm"),
                # Final <=> the LLM's text was used in the end (first try or retry).
                "number_check_pass_final": int(result.source != "template_fallback"),
                "offending_first_try": ";".join(result.offending_first_try),
                "error": result.error or "",
                "expected_direction": expected,
                "direction_detected": detected,
                "direction_auto_correct": int(bool(expected) and detected == expected.lower()),
                **{column: "" for column in HUMAN_COLUMNS},
                "explanation": result.text,
                # The deletion-test baseline, rated side by side in Step 7d.
                "template_explanation": template_explanation(facts),
            }
        )
        # Defensive: whatever the source, the shown text must pass the number check.
        if not number_check(result.text, facts)[0]:
            raise RuntimeError(f"{case['case_id']}: final text failed the number check")

    eval_dir.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return summarize(rows, labelled=not problems)


def summarize(rows: list[dict], labelled: bool = True) -> dict:
    sources = Counter(row["source"] for row in rows)
    return {
        "cases": len(rows),
        "number_check_pass_first_try": sum(r["number_check_pass_first_try"] for r in rows),
        "number_check_pass_final": sum(r["number_check_pass_final"] for r in rows),
        "source_llm": sources["llm"],
        "source_llm_retry": sources["llm_retry"],
        "source_template_fallback": sources["template_fallback"],
        "direction_auto_correct": (
            sum(r["direction_auto_correct"] for r in rows) if labelled else "labels incomplete"
        ),
        "human_scores": "pending (Step 7d: fill the blank columns in llm/eval/results.csv)",
    }


def human_summary(eval_dir: Path = EVAL_DIR) -> dict:
    """Tally the Step 7d human scores in results.csv: the numbers for the README and slide.

    Yes/no columns count "y"/"yes"; clarity columns (1-3) are averaged. Cases with a blank
    score are counted as "missing" rather than silently dropped, so an incomplete scoring
    pass is visible. clarity_llm vs clarity_template is the deletion-test comparison: what a
    reader gains from the LLM over the deterministic template on the same 30 cases.
    """
    rows = _read_csv(Path(eval_dir) / "results.csv")

    def yes(column: str) -> tuple[int, int]:
        values = [(row.get(column) or "").strip().lower() for row in rows]
        return sum(v in {"y", "yes", "1", "true"} for v in values), sum(not v for v in values)

    def mean(column: str) -> tuple[float | None, int]:
        values = [(row.get(column) or "").strip() for row in rows]
        numbers = [float(v) for v in values if v]
        return (round(sum(numbers) / len(numbers), 2) if numbers else None), values.count("")

    summary = {"cases": len(rows)}
    for column in ("direction_confirmed", "driver_correct", "unsupported_claim"):
        count, missing = yes(column)
        summary[f"{column}_yes"] = count
        summary[f"{column}_missing"] = missing
    for column in ("clarity_llm", "clarity_template"):
        average, missing = mean(column)
        summary[f"{column}_mean"] = average
        summary[f"{column}_missing"] = missing
    return summary


def format_summary(summary: dict) -> str:
    width = max(map(len, summary))
    return "\n".join(f"{key:<{width}}  {value}" for key, value in summary.items())
