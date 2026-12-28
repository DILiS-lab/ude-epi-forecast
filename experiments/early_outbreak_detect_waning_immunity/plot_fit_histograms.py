"""
Figure 8: histogram of the training R^2 of all runs, with and without waning, one panel per dataset.

Run from the repo root, one folder with runs.csv for the main run, influenza and Fulton:
    A=multirun/early_outbreak_detect_waning_immunity
    uv run python experiments/early_outbreak_detect_waning_immunity/plot_fit_histograms.py \
        $A/<main run>/analysis $A/<influenza>/analysis $A/<fulton>/analysis

Writes figures/fig8_training_r2.png. Only models that exist with and without waning (the network corrects infection, or
no network). Fulton: R^2 on the log scale, all four settings together.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))        # analyze.py imports from src

from analyze import GOOD_FIT, GOOD_FIT_LOG, WITH, WITHOUT

PANELS = {"covid": "COVID-19", "ebola": "Ebola", "influenza": "Influenza", "synthetic_waning": "Synthetic, with waning",
          "synthetic_no_waning": "Synthetic, without waning", "fulton": "Wastewater, Fulton (log scale)"}


def share_per_bin(r2: pd.Series) -> np.ndarray:
    """
    Share of runs per bar, in %.

    Returns:
        share - 11 values: below 0 or crashed, 0 to 0.1, ..., 0.9 to 1

    Args:
        r2 - training R^2 per run, NaN if the run crashed
    """
    # 1e-9: 0.8 belongs to the bar on its right, despite rounding
    bins = np.where(r2.isna() | (r2 < 0), 0, 1 + np.floor(10 * r2.clip(0, 0.999) + 1e-9)).astype(int)
    return 100 * np.bincount(bins, minlength=11) / len(r2)


if __name__ == "__main__":
    runs = pd.concat([pd.read_csv(Path(folder) / "runs.csv") for folder in sys.argv[1:]])
    runs = runs[runs.corrects != "waning"]
    fulton = runs.dataset.str.startswith("fulton")
    runs["r2"] = runs.train_r2_log.where(fulton, runs.train_r2)
    runs["panel"] = runs.dataset.mask(fulton, "fulton")

    positions = np.array([-0.8, *range(1, 11)])     # a gap after the bar for everything below 0
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, sharey=True, layout="constrained")
    for ax, (dataset, title) in zip(axes.flat, PANELS.items()):
        part = runs[runs.panel == dataset]
        for waning, colour, label, shift in ((True, WITH, "with waning immunity", -0.21),
                                             (False, WITHOUT, "without waning immunity", 0.21)):
            r2 = part.r2[part.waning == waning]
            ax.bar(positions + shift, share_per_bin(r2), width=0.38, color=colour, label=label)
            print(f"{dataset:20} waning={waning!s:5} {len(r2)} runs, % per bar: {share_per_bin(r2).round(1)}")
        threshold = GOOD_FIT_LOG if dataset == "fulton" else GOOD_FIT
        ax.axvline(0.5 + 10 * threshold, color="0.35", lw=1, ls="--")
        ax.text(0.4 + 10 * threshold, 0.96, f"good fit: ≥ {threshold}", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=9, color="0.25")
        ax.set_title(f"{title}, {len(part) // 2:,} runs each", fontsize=11, loc="left")
        # tick labels at the edges of the bars; the first bar holds everything below 0
        ax.set_xticks([-0.8, 0.5, 2.5, 4.5, 6.5, 8.5, 10.5], ["< 0", "0", "0.2", "0.4", "0.6", "0.8", "1"])
        ax.tick_params(length=0, labelbottom=True)
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of runs")
    for ax in axes[1]:
        ax.set_xlabel("training R²  (< 0: also crashed runs)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    out = HERE / "figures" / "fig8_training_r2.png"
    fig.savefig(out, dpi=150)
    print(out)
