"""Slide charts for the staffing results (Stage 4b).

AI-assisted: drafted with Claude, reviewed by Vidhi Kothari.

Where this sits in the pipeline:
    data/processed/staffing/<period>/{calibration,staffing_costs}.csv  ->  two PNGs for slides

    reliability.png  - is the MLP's uncertainty honest? (each level vs how often it held)
    cost_saving.png  - what is it worth? (% cost saving vs the cost ratio, sourced scenarios)

matplotlib is a dev dependency, so it is imported inside the function: the pipeline itself
never needs it. Static PNGs, light background: these are for slides, not an interactive page.
Colors: the first two slots of a color-vision-validated categorical palette (blue, orange;
checked with the dataviz validator: CVD Delta E 24.7, contrast >= 3:1). Every series is also
direct-labeled, so identity never depends on color alone.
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
SERIES = {"quantile_mlp": "#2a78d6", "lightgbm_plus_sqrt_margin": "#eb6834"}
LABELS = {"quantile_mlp": "Quantile MLP", "lightgbm_plus_sqrt_margin": "LightGBM + margin"}
GROUPS = {
    "train_hospitals_eval_half": "Training hospitals (scored half)",
    "unseen_hospitals": "Unseen hospitals",
}

# The four sourced cost scenarios (docs/sources-and-rationale.md), as short:idle ratios.
SCENARIOS = {1.5: "Overtime", 2.5: "Agency", 3.0: "Travel", 9.0: "Safety"}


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
    the four sourced scenarios.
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
            # Rotated labels inside the plot: Agency (2.5) and Travel (3) sit too close
            # together for horizontal labels.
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
        "Both forecasts staff more cheaply than the baseline at every cost ratio tested",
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
    """Each MLP level vs how often the actual census fell at or below it.

    The dashed diagonal is perfect calibration. Points above it: the level is too high
    (over-staffing); below it: too low (running short). One color per hospital group.
    """
    import matplotlib.pyplot as plt

    colors = dict(zip(GROUPS, SERIES.values(), strict=True))
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("perfect calibration", (78, 70), fontsize=8, color=MUTED, rotation=45)
    for group, label in GROUPS.items():
        part = calibration.loc[calibration["group"].eq(group)].sort_values("level")
        if part.empty:
            continue
        linestyle = "-" if len(part) >= 5 else "none"  # few levels: points, not a curve
        ax.plot(
            100 * part["level"],
            100 * part["observed_share_below"],
            color=colors[group],
            linewidth=2,
            linestyle=linestyle,
            marker="o",
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=label,
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("MLP quantile level (%)", fontsize=9, color=INK_2)
    ax.set_ylabel("Actual census at or below it (%)", fontsize=9, color=INK_2)
    ax.set_title(
        f"The MLP's uncertainty is well calibrated\n{period_label}; the two groups overlap",
        fontsize=11,
        color=INK,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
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
