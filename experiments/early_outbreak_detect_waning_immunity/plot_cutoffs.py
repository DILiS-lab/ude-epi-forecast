"""
Plots the datasets of the waning immunity experiment with their training cut-offs
(the two synthetic curves share a panel).

Run from the repo root:
    uv run python experiments/early_outbreak_detect_waning_immunity/plot_cutoffs.py

Writes figures/fig1_training_cutoffs.png (next to this script).
The cut-offs are the ones in waning_immunity_run.sh and waning_fulton_run.sh: change them in both places.
"""
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LONG_CUTOFFS = [56, 112, 168, 224, 280, 336, 392]

# title, {label: (csv, column of the observations, column of the days or None = one row per day)}, cut-offs (days),
# date of day 0 (None = no calendar dates), y label
DATASETS = [
    ("COVID-19 Germany, wave 1",
     {"cases": ("data/covid/small_covid_data.csv", "new_cases", None)},
     [12, 25, 37, 50, 62, 74, 87], date(2020, 2, 20), "new cases per day"),
    ("Ebola (simulated)",
     {"cases": ("data/phase0/ebola_cases_daily_17501710.csv", "observation", None)},
     LONG_CUTOFFS, None, "new cases per day"),
    ("Influenza inpatients (simulated)",
     {"cases": ("data/phase0/influenza_inpatients_weekly_60000000.csv", "observation", "day")},
     [35, 70, 105, 140, 175, 210, 245], None, "new inpatients\n(weekly data)"),
    ("Synthetic, with and without waning immunity",
     {"with waning\nimmunity": ("data/simbaml_synthetic/waning_exp_sirs.csv", "new_infections", None),
      "without waning\nimmunity": ("data/simbaml_synthetic/waning_exp_sir.csv", "new_infections", None)},
     LONG_CUTOFFS, None, "new cases per day"),
    ("Influenza A in wastewater, Fulton",
     {"cases": ("data/wastewater/wastewater_infA_fulton.csv", "conc", "date_diff")},
     [19, 37, 56, 74, 93, 112, 130], None, "copies/g"),
]

# one colour per cut-off, in order
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#8b5fd0", "#b8860b", "#c23b3b"]
GREY = "#666666"
# first curve of a panel, second curve
CURVE_STYLES = [{"color": "#1a1a1a", "ls": "-"}, {"color": "#7a7a7a", "ls": (0, (5, 1.5))}]
# where the names of the two synthetic curves are written (day, cases)
NAME_POSITIONS = {"with waning\nimmunity": (228, 1130), "without waning\nimmunity": (171, 60)}


def plot_dataset(ax, title, curves, cutoffs, day_zero, ylabel):
    """
    One panel: the observations and a dotted line at every training cut-off.

    Returns:
        None - draws on ax

    Args:
        ax       - matplotlib axis
        title    - panel title
        curves   - {label: (csv from the repo root, column of the observations, column of the days or None)};
                   the labels are written next to the curves if there is more than one
        cutoffs  - last training day of every cut-off (day 0 = first row)
        day_zero - calendar date of day 0, or None
        ylabel   - what the data count
    """
    n_days, highest = 0, 0
    for (label, (csv, column, day_column)), style in zip(curves.items(), CURVE_STYLES):
        data = pd.read_csv(REPO / csv)
        cases = data[column].to_numpy()
        days = data.index if day_column is None else data[day_column]
        ax.plot(days, cases, lw=1.8, **style)
        n_days, highest = max(n_days, int(days.max()) + 1), max(highest, cases.max())
        if len(curves) > 1:
            ax.text(*NAME_POSITIONS[label], label, color=style["color"], fontsize=11)

    top = highest * 1.25              # room for the labels above the curve
    for day, colour in zip(cutoffs, COLOURS):
        ax.axvline(day, color=colour, lw=1.4, ls=(0, (2, 2)))
        label = f"day {day}"
        if day_zero is not None:
            when = day_zero + timedelta(days=day)
            label += f"\n{when.day} {when:%b}"
        ax.text(day + 0.006 * n_days, top * 0.97, label, color=colour, fontsize=10, va="top")

    ax.set_title(title, loc="left", fontsize=13)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, n_days - 1)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color="#e3e3e3", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)


def main():
    """
    Returns:
        None - writes figures/fig1_training_cutoffs.png
    """
    fig, axes = plt.subplots(len(DATASETS), 1, figsize=(12, 15.5), layout="constrained")
    for ax, dataset in zip(axes, DATASETS):
        plot_dataset(ax, *dataset)
    axes[-1].set_xlabel("day (0 = first day of the data)")

    out = HERE / "figures" / "fig1_training_cutoffs.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
