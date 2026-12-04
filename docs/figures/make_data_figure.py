"""Draw docs/figures/data_beds_weekly.png (Figure 1 of docs/final-report.md).

Run after `uv run smartops data`:
    uv run python docs/figures/make_data_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "clean" / "beds_weekly.parquet"
OUT = ROOT / "docs" / "figures" / "data_beds_weekly.png"


def main() -> None:
    d = pd.read_parquet(SRC, columns=["week", "beds_used", "covid_beds"])
    d["week"] = pd.to_datetime(d["week"])
    d = d[d["week"] >= "2020-08-02"]
    g = d.groupby("week")[["beds_used", "covid_beds"]].sum() / 1000

    fig, ax = plt.subplots(figsize=(6.5, 1.85), dpi=300)
    ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-06-25"), color="#EEEEEE", lw=0)
    ax.axvspan(pd.Timestamp("2023-07-02"), pd.Timestamp("2024-04-21"), color="#DDDDDD", lw=0)
    ax.plot(
        g.index,
        g["beds_used"],
        color="#C41430",
        lw=1.6,
        label="All-cause occupied beds (the target)",
    )
    ax.plot(g.index, g["covid_beds"], color="#6D6E71", lw=1.6, label="COVID-19 occupied beds")
    for x, label in [("2021-10-01", "Train"), ("2023-03-25", "Val"), ("2023-11-25", "Test")]:
        ax.text(pd.Timestamp(x), 590, label, ha="center", fontsize=8, color="#444444")
    ax.set_ylim(0, 650)
    ax.set_ylabel("Beds, all hospitals (thousands)", fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(g.index.min(), g.index.max())
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center left", frameon=False, fontsize=8, bbox_to_anchor=(0, 0.55))
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
