"""Slide charts for the staffing results (Stage 4b).

AI-assisted: drafted with Claude, reviewed by Vidhi Kothari.

Where this sits in the pipeline:
    data/processed/staffing/<period>/{calibration,staffing_costs}.csv  ->  two PNGs for slides

    reliability.png  - is the MLP's uncertainty honest? (each level vs how often it held)
    cost_saving.png  - what is it worth? (% cost saving vs the cost ratio, sourced scenarios)

matplotlib is a dev dependency, so it is imported inside the function: the pipeline itself
never needs it. Static PNGs, light background: these are for slides, not an interactive page.
Colors: the first three slots of a color-vision-validated categorical palette (blue, orange,
aqua; dataviz validator, all pairs: worst CVD Delta E 9.2). Aqua is below 3:1 contrast on the
light surface, so every series is also direct-labeled: identity never depends on color alone.
Color follows the entity across both charts: blue = calibrated MLP, orange = LightGBM + margin,
aqua = raw (uncalibrated) MLP.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from smartops.staffing import cost_ratio_for_level

# Palette (light mode). Text uses ink colors, never a series color.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
# Cost chart: the calibrated MLP (team decision b) vs the best margin comparator. The raw MLP
# is within 0.2 points of the calibrated one on cost, so it stays in the CSV, not the chart.
SERIES = {"quantile_mlp_calibrated": "#2a78d6", "lightgbm_plus_sqrt_margin": "#eb6834"}
LABELS = {
    "quantile_mlp_calibrated": "Quantile MLP (calibrated)",
    "lightgbm_plus_sqrt_margin": "LightGBM + margin",
}
# Reliability chart: raw vs calibrated MLP.
VERSIONS = {"calibrated": ("#2a78d6", "Calibrated"), "raw": ("#1baf7a", "Raw")}
GROUPS = {
    "train_hospitals_eval_half": "Training hospitals (scored half)",  # validation runs
    "train_hospitals": "Training hospitals",  # final test run (all training hospitals)
    "unseen_hospitals": "Unseen hospitals",
}

# The three sourced cost scenarios (docs/sources-and-rationale.md), as short:idle ratios.
# A "Travel" hairline at 3.0 was dropped on 2026-12-04: reported travel-nurse pay is about
# 2-2.5x staff pay, which is the Agency scenario already, so 3.0 was never independently
# sourced. It remains in the sweep as an ordinary grid point (the 75th percentile).
SCENARIOS = {1.5: "Overtime", 2.5: "Agency", 9.0: "Safety"}


def _style(ax) -> None:
    """Recessive axes: hairline grid, no top/right frame, muted tick labels."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)


def cost_saving_chart(costs: pd.DataFrame, out_path: Path, period_label: str) -> Path:
    """% cost saving vs the square-root persistence baseline, across cost ratios.

    One panel per hospital group (same y-axis, so they compare directly). x is the
    short:idle cost ratio on a log scale (1:1 to 19:1 = staffing levels 50% to 95%);
    levels below 50% (idle costlier than short) are left out as unrealistic for staffing.
    The zero line is the baseline: above it a plan is cheaper. Vertical hairlines mark
    the three sourced scenarios.
    """
    import matplotlib.pyplot as plt

    data = costs.loc[costs["level"].ge(0.5) & costs["plan"].isin(SERIES)].copy()
    data["ratio"] = data["level"].map(cost_ratio_for_level)
    groups = [g for g in GROUPS if g in set(data["group"])]

    fig, axes = plt.subplots(1, len(groups), figsize=(11, 4.8), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, group in zip(axes[0], groups, strict=True):
        _style(ax)
        ax.set_xscale("log")
        ax.axhline(0, color=INK_2, linewidth=1)  # the baseline itself
        for ratio, name in SCENARIOS.items():
            ax.axvline(ratio, color=GRID, linewidth=1, zorder=0)
            # Rotated labels inside the plot: the x-axis is log-scaled and crowded at the
            # left, so horizontal labels would collide with the tick labels.
            ax.annotate(
                name,
                (ratio, 0.03),
                xycoords=("data", "axes fraction"),
                xytext=(-3, 0),
                textcoords="offset points",
                rotation=90,
                ha="right",
                va="bottom",
                fontsize=8,
                color=MUTED,
            )
        part = data.loc[data["group"].eq(group)]
        for plan, color in SERIES.items():
            series = part.loc[part["plan"].eq(plan)].sort_values("ratio")
            if series.empty:
                continue
            # A line implies values between the points. Today's MLP has only 2 levels in this
            # range (50%, 90%), so it is drawn as markers only until the full ladder exists.
            linestyle = "-" if len(series) >= 3 else "none"
            ax.plot(
                series["ratio"],
                series["saving_vs_baseline_pct"],
                color=color,
                linewidth=2,
                linestyle=linestyle,
                marker="o",
                markersize=7,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
            last = series.iloc[-1]
            ax.annotate(
                f"{LABELS[plan]}  {last['saving_vs_baseline_pct']:.0f}%",
                (last["ratio"], last["saving_vs_baseline_pct"]),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        ticks = [1, 1.5, 2.5, 9, 19]  # 3:1 is marked by its scenario line instead
        ax.set_xticks(ticks, [f"{t:g}:1" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.9, 45)  # room on the right for the direct labels
        ax.set_title(GROUPS[group], fontsize=10, color=INK_2, loc="left")
        ax.set_xlabel("Cost of one short bed : one idle bed", fontsize=9, color=INK_2)
    axes[0][0].set_ylabel("Cost saving vs baseline (%)", fontsize=9, color=INK_2)
    fig.suptitle(
        "The costlier a shortage, the more the MLP's uncertainty saves",
        x=0.01,
        y=0.98,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.01,
        0.885,
        f"Baseline: persistence + square-root margin. Higher is cheaper. {period_label}.",
        ha="left",
        fontsize=9,
        color=INK_2,
    )
    fig.legend(
        [plt.Line2D([], [], color=c, linewidth=2, marker="o") for c in SERIES.values()],
        list(LABELS.values()),
        loc="upper right",
        bbox_to_anchor=(0.99, 0.93),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def reliability_chart(calibration: pd.DataFrame, out_path: Path, period_label: str) -> Path:
    """Calibration gap per MLP level, raw vs calibrated: does each level hold as promised?

    y = observed share of weeks at or below the plan, minus the level it was meant to be,
    in percentage points. 0 is perfect; below 0 the plan runs short more often than promised,
    above 0 it over-staffs. A gap chart, not the usual diagonal: on a 0-100 diagonal a
    3-point miss is invisible, and 3 points is exactly what calibration fixes here.
    One panel per hospital group, same y-axis.
    """
    import matplotlib.pyplot as plt

    groups = [g for g in GROUPS if g in set(calibration["group"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(11, 4.4), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, group in zip(axes[0], groups, strict=True):
        _style(ax)
        ax.axhline(0, color=INK_2, linewidth=1)  # perfect calibration
        # Shade the levels a staffing plan can actually use (cost ratio 1:1 and up).
        ax.axvspan(50, 100, color=GRID, alpha=0.35, linewidth=0, zorder=0)
        ax.annotate(
            "staffing range",
            (51, 0.97),
            xycoords=("data", "axes fraction"),
            fontsize=8,
            color=MUTED,
            va="top",
        )
        part = calibration.loc[calibration["group"].eq(group)]
        for version, (color, label) in VERSIONS.items():
            series = part.loc[part["version"].eq(version)].sort_values("level")
            if series.empty:
                continue
            linestyle = "-" if len(series) >= 5 else "none"  # few levels: points, not a curve
            ax.plot(
                100 * series["level"],
                series["gap_points"],
                color=color,
                linewidth=2,
                linestyle=linestyle,
                marker="o",
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
            # Direct label at the worst point INSIDE the staffing range (50-95%): levels below
            # 50% mean idle beds cost more than shortages, which no hospital plans for.
            staffing = series.loc[series["level"].ge(0.5)]
            worst = staffing.loc[staffing["gap_points"].abs().idxmax()]
            ax.annotate(
                f"{label}: {worst['gap_points']:+.1f} pts",
                (100 * worst["level"], worst["gap_points"]),
                xytext=(9, -4),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=9,
                color=INK,
            )
        ax.set_xlim(0, 100)
        ax.set_title(GROUPS[group], fontsize=10, color=INK_2, loc="left")
        ax.set_xlabel("MLP quantile level (%)", fontsize=9, color=INK_2)
    # Headroom below the lowest point so its direct label never sits on the x-axis.
    lowest = float(calibration["gap_points"].min())
    axes[0][0].set_ylim(bottom=lowest - 0.5)
    axes[0][0].set_ylabel("Observed minus intended coverage (points)", fontsize=9, color=INK_2)
    fig.suptitle(
        "After calibration, every staffing level holds within about 1 point of its promise",
        x=0.01,
        y=0.98,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.01,
        0.925,
        f"0 = each level holds exactly as often as promised; below 0 = runs short, above 0 = "
        f"over-staffs.\nLabels: worst level in the staffing range. {period_label}.",
        ha="left",
        va="top",
        fontsize=9,
        color=INK_2,
    )
    fig.legend(
        [plt.Line2D([], [], color=c, linewidth=2, marker="o") for c, _ in VERSIONS.values()],
        [label for _, label in VERSIONS.values()],
        loc="upper left",
        bbox_to_anchor=(0.005, 0.845),  # under the two-line subtitle, never on top of it
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def staffing_charts(results_dir: Path, period_label: str = "Validation, preliminary") -> list[Path]:
    """Draw both charts from the CSVs that run_staffing() wrote into `results_dir`."""
    results_dir = Path(results_dir)
    costs = pd.read_csv(results_dir / "staffing_costs.csv")
    calibration = pd.read_csv(results_dir / "calibration.csv")
    return [
        cost_saving_chart(costs, results_dir / "cost_saving.png", period_label),
        reliability_chart(calibration, results_dir / "reliability.png", period_label),
    ]
