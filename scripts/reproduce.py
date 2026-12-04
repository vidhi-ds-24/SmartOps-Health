"""Regenerate every number and figure quoted in the SmartOps-Health talk and report.

Run from the repository root:

    uv run python scripts/reproduce.py

It runs the pipeline in order, then prints each headline claim beside the value just
regenerated and marks it OK or MISMATCH. Nothing here fits or tunes a model: the steps call
the same `smartops` commands the README documents, and the expected values are the ones
published in the talk and in docs/final-report.md.

Options:
    --skip-data     reuse data/clean and data/processed/features.parquet if already built
    --no-test       stop after validation; skip the single final-test reproduction
    --llm-only      only re-check the LLM evaluation (replays llm/calls.jsonl, no API key)

The LLM steps always replay from llm/calls.jsonl, so no API key is needed at any point.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

# Tolerances: LightGBM, linear and momentum are deterministic to three decimals; the PyTorch
# MLP moves slightly between machines (see "What can differ on your machine" in the README).
EXACT = 0.0005
MLP = 0.05
PCT = 0.5


def run(step: str, *args: str) -> None:
    print(f"\n=== {step} ===", flush=True)
    env = {**os.environ, "SMARTOPS_LLM_MODE": "replay"}
    result = subprocess.run(["uv", "run", "smartops", *args], cwd=ROOT, env=env)
    if result.returncode != 0:
        sys.exit(f"step failed: smartops {' '.join(args)}")


def load(path: Path):
    if not path.exists():
        sys.exit(f"missing {path.relative_to(ROOT)}; run without --skip-data")
    return json.loads(path.read_text())


def src_is_dirty() -> bool:
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", "src"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return bool(out.stdout.strip())


def staffing_saving(results_dir: Path, group: str, plan: str, level: float) -> float | None:
    path = results_dir / "staffing_costs.csv"
    if not path.exists():
        return None
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if (
                row["group"] == group
                and row["plan"] == plan
                and abs(float(row["level"]) - level) < 1e-6
            ):
                return float(row["saving_vs_baseline_pct"])
    return None


def llm_scores() -> dict[str, float]:
    path = ROOT / "llm" / "eval" / "results.csv"
    if not path.exists():
        return {}
    rows = list(csv.DictReader(path.open()))

    def yes(column: str) -> int:
        return sum(1 for r in rows if r.get(column, "").strip().lower() == "y")

    def mean(column: str) -> float | None:
        vals = [float(r[column]) for r in rows if r.get(column, "").strip()]
        return sum(vals) / len(vals) if vals else None

    return {
        "cases": len(rows),
        "direction": yes("direction_confirmed"),
        "driver": yes("driver_correct"),
        "unsupported": yes("unsupported_claim"),
        "clarity_llm": mean("clarity_llm"),
        "clarity_template": mean("clarity_template"),
    }


def collect(with_test: bool) -> list[tuple[str, float | int | None, float | int, float]]:
    """(claim, regenerated value, value published in the talk, tolerance)."""
    checks: list[tuple[str, float | int | None, float | int, float]] = []

    counts = load(ROOT / "data" / "clean" / "counts.json")
    arrived = next(s["rows"] for s in counts["waterfall"] if s["step"] == "rows arrived")
    checks += [
        ("Data: weekly reports arrived", arrived, 1_045_406, 0),
        ("Data: hospitals held out", counts["splits"]["hospitals"]["holdout"], 1034, 0),
        ("Data: training hospitals", counts["splits"]["hospitals"]["train"], 4138, 0),
        ("Data: empty weeks inserted", counts["grid"]["unreported_weeks_inserted"], 9221, 0),
        ("Data: hospitals with gaps", counts["grid"]["hospitals_with_gaps"], 1501, 0),
    ]

    base = load(PROCESSED / "baselines.json")["val/train_hospitals"]
    checks += [
        ("Baseline: seasonal naive MAE", base["common_rows"]["seasonal_naive_mae"], 12.399, EXACT),
        ("Baseline: four-week mean MAE", base["monthly_rows"]["monthly_mae"], 4.922, EXACT),
        (
            "Baseline: persistence on the same rows",
            base["monthly_rows"]["persistence_mae"],
            4.779,
            EXACT,
        ),
    ]

    ladder = load(PROCESSED / "ladder_metrics.json")
    val = ladder["groups"]["val/train_hospitals"]
    checks += [
        ("Ladder: momentum phi", ladder["momentum_phi"], -0.15, 0.01),
        ("Validation: persistence MAE", val["persistence"]["mae"], 4.748, EXACT),
        ("Validation: LightGBM MAE", val["lightgbm"]["mae"], 4.381, EXACT),
        ("Validation: quantile MLP MAE", val["quantile_mlp"]["mae"], 4.409, MLP),
    ]
    momentum_passed = ladder["checks"]["momentum"]["point_skill_at_least_3_percent"]
    checks.append(("Momentum below the 3% skill bar", int(not momentum_passed), 1, 0))

    if with_test:
        test = load(PROCESSED / "ladder_test_metrics.json")["groups"]
        for group, label, expected in (
            ("test/train_hospitals", "training", (4.859, 4.747, 4.668, 4.398, 4.469)),
            ("test/holdout_hospitals", "unseen", (4.734, 4.629, 4.548, 4.296, 4.363)),
        ):
            rows = test[group]
            names = ("persistence", "momentum", "linear", "lightgbm", "quantile_mlp")
            for name, want in zip(names, expected, strict=True):
                tol = MLP if name == "quantile_mlp" else EXACT
                checks.append((f"Test {label}: {name} MAE", rows[name]["mae"], want, tol))

        agency = 2.5 / 3.5
        for group, label, want in (
            ("train_hospitals", "training", 12.6),
            ("unseen_hospitals", "unseen", 11.5),
        ):
            got = staffing_saving(
                PROCESSED / "staffing" / "test", group, "quantile_mlp_calibrated", agency
            )
            checks.append((f"Staffing {label}: agency-level saving %", got, want, PCT))

    llm = llm_scores()
    if llm:
        checks += [
            ("LLM: hand-labelled cases", llm["cases"], 30, 0),
            ("LLM: direction confirmed", llm["direction"], 7, 0),
            ("LLM: driver correct", llm["driver"], 8, 0),
            ("LLM: unsupported claims flagged", llm["unsupported"], 5, 0),
            ("LLM: clarity, LLM", llm["clarity_llm"], 2.07, 0.01),
            ("LLM: clarity, template", llm["clarity_template"], 2.27, 0.01),
        ]
    return checks


def report(checks) -> int:
    print("\n" + "=" * 78)
    print("CLAIM".ljust(44) + "REGENERATED".rjust(14) + "IN TALK".rjust(12) + "   ")
    print("=" * 78)
    failures = 0
    for claim, got, want, tol in checks:
        if got is None:
            print(f"{claim:<44}{'not found':>14}{want:>12}   SKIPPED")
            continue
        ok = abs(float(got) - float(want)) <= tol
        failures += not ok
        shown = f"{got:.3f}" if isinstance(got, float) else f"{got:,}"
        target = f"{want:.3f}" if isinstance(want, float) else f"{want:,}"
        print(f"{claim:<44}{shown:>14}{target:>12}   {'OK' if ok else 'MISMATCH'}")
    print("=" * 78)
    if failures:
        print(f"\n{failures} value(s) differ from the published numbers.")
        print("Small MLP differences between machines are expected and documented in the README.")
    else:
        print("\nEvery published number regenerated.")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-data", action="store_true", help="reuse the built data")
    parser.add_argument("--no-test", action="store_true", help="skip the final-test step")
    parser.add_argument("--llm-only", action="store_true", help="only re-check the LLM scores")
    args = parser.parse_args()

    if args.llm_only:
        return report(
            [(k, v, w, t) for k, v, w, t in collect(with_test=False) if k.startswith("LLM")]
        )

    if not args.skip_data:
        run("Download, clean and build features (about 5 minutes)", "data")
    run("Trivial baselines: persistence, seasonal naive, four-week mean", "baselines")
    run("Model ladder, scored on validation", "ladder")
    run("Staffing cost, calibration and charts (validation)", "staffing")
    run("Leakage and tracking audit", "audit")

    with_test = not args.no_test
    if with_test:
        if src_is_dirty():
            print("\n" + "!" * 78)
            print("src/ has uncommitted changes.")
            print("Re-scoring the test period after a change to models, features, calibration")
            print("or cost assumptions is tuning on test, and any number it produces would have")
            print("to be reported as post-hoc. On unchanged code this step only reproduces the")
            print("recorded run. Re-run with --no-test if you did not mean to score test.")
            print("!" * 78)
        run("Final test, reproducing the single recorded run", "final-test")
        run("Staffing cost and calibration on test", "staffing", "--test")

    run("LLM evaluation, replayed from llm/calls.jsonl", "llm-eval", "--human-summary")

    print("\nFigures written beside their CSVs under data/processed/staffing/<run>/.")
    print("The committed copies in docs/figures/ are listed in the README.")
    return report(collect(with_test=with_test))


if __name__ == "__main__":
    raise SystemExit(main())
