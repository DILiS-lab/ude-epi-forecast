"""
Analysis of TODO name of the experiment (how it is measured: experiment_design.md).

Run from the repo root, <results> = multirun/<folder>/<stamp>:

    # 1. where the results are (run.sh does this by itself): reads every run, writes <results>/analysis
    uv run python experiments/<folder>/analyze.py load <results>

    # 2. anywhere, with a copy of the analysis folder: tables/
    uv run python experiments/<folder>/analyze.py tables <results>/analysis

    # 3. anywhere: figures/
    uv run python experiments/<folder>/analyze.py figures <results>/analysis

Extra runs (another dataset, another loss): add --name <extra> to 2 and 3. They then go to tables/<extra>/ and
figures/<extra>/ and don't overwrite the main run.

Contents:
    load_runs        - one row per run: training R^2, MAE / persistence MAE, fitted parameters
    summarise        - per variant: how many runs fit, and how good their forecasts are
    compare          - two variants start by start (only for the pairs in COMPARISONS)
    plot_overview    - one table-like figure for all variants and datasets; the one to use for a scan
    plot_scores      - the data, and MAE / persistence MAE against cut-off, one line per variant
    plot_forecasts   - the forecasts from every cut-off, one panel per variant
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.post_run_analysis import r2_coefficient_of_determination, scaler_performance

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- settings: TODO change these

# Override key -> short name, for a variant that sweeps over settings: {"nn.width_size": "width", "nn.depth": "depth"}.
# Every combination becomes its own variant, called "width=64, depth=2" (the folder name "scan" is left out).
# {"architecture": ""} compares the models with each other, and the variants are called like the models.
SCAN = {}
# Labels for the figures, if the name in run.sh is not clear enough
LABELS = {"standard": "standard training", "curriculum": "curriculum training"}
# Pairs to compare start by start, new variant -> the one it is compared with. {} = no pairs
COMPARISONS = {"curriculum": "standard"}
# At most 8 variants for plot_scores and plot_forecasts, [] = all. The overview always shows all
SHOW = []

TITLES = {"covid": "COVID-19 Germany, wave 1", "synthetic": "Synthetic SEIR"}
COUNTS = {}                             # what the data count, if not new cases per day: {"influenza": "new inpatients"}
DAY_ZERO = {"covid": "2020-02-20"}      # adds dates to the forecast figures; simulated data have none

GOOD_FIT = 0.8      # training R^2 from which a run counts as fitted
MIN_RUNS = 5        # medians are only shown for at least this many good fits
MARGIN = 0.05       # compare: scores that differ by less than this count as a tie

PARAMETERS = ("beta", "gamma", "sigma", "omega")    # fitted values to keep in runs.csv, if the model has them

# one per variant, and one per cut-off. Neighbours also differ for red-green colour-blind readers, so keep the order
VARIANT_COLOURS = ["#2a78d6", "#eb6834", "#e87ba4", "#008300", "#1baf7a", "#8a5a3c", "#4a3aa7", "#e34948"]
CUTOFF_COLOURS = ["#00a887", "#7a55c7", "#5fae2e", "#8a5a3c", "#e0609a", "#d99a00", "#c93a3a"]


# ---------------------------------------------------------------- load

def score_run(y: np.ndarray, preds: np.ndarray, n_train: int) -> dict[str, float]:
    """
    Training fit and forecast error of one run.

    Returns:
        scores - train_r2, forecast_mae, persistence_mae, mae_ratio (below 1 beats persistence)

    Args:
        y - observed values, training window and then forecast window
        preds - predictions on the same days
        n_train - number of training points
    """
    y_forecast = y[n_train:]
    # persistence: every forecast day is like the last training day
    persistence = np.full_like(y_forecast, y[n_train - 1])
    mae = scaler_performance(y_forecast, preds[n_train:], prefix="model")["model/mae"]
    persistence_mae = scaler_performance(y_forecast, persistence, prefix="persistence")["persistence/mae"]
    return {
        "train_r2": float(r2_coefficient_of_determination(y[:n_train], preds[:n_train])),
        "forecast_mae": mae, "persistence_mae": persistence_mae, "mae_ratio": mae / persistence_mae,
    }


def variant_name(folder: str, overrides: dict[str, str]) -> str:
    """
    Name of a variant: its folder, plus the settings of a scan.

    Example (SCAN = {"nn.width_size": "width"}):
        variant_name("scan", {"nn.width_size": "64"}) -> "width=64"
        variant_name("curriculum", {"nn.width_size": "64"}) -> "curriculum, width=64"
    """
    settings = [f"{name}={overrides[key]}" if name else overrides[key] for key, name in SCAN.items() if key in overrides]
    return ", ".join(([] if folder == "scan" and settings else [folder]) + settings)


def load_one(run_dir: Path) -> tuple[dict, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Read one run folder <results>/<dataset>/<variant>/<number>.

    Returns:
        row - settings and scores; a failed run has finished = False and no scores
        y, preds, days - observed and predicted values, and their days (None for a failed run)
    """
    dataset, folder, number = run_dir.parts[-3:]
    lines = (run_dir / "hydra_config" / "overrides.yaml").read_text().splitlines()
    overrides = dict(line.removeprefix("- ").split("=", 1) for line in lines if "=" in line)
    row = {
        "dataset": dataset, "variant": variant_name(folder, overrides), "number": int(number),
        # if the models are compared with each other, they are the variants
        "model": "all models" if "architecture" in SCAN else overrides["architecture"],
        "cutoff": int(overrides["experiments.train_end"]), "start": int(overrides["ode_init.row"]),
        "finished": False,
    }
    files = list(run_dir.glob("*_results.npz"))
    if not files:
        return row, None, None, None

    with np.load(files[0], allow_pickle=True) as d:
        y, preds, days = np.ravel(d["y_raw"]), np.ravel(d["preds_raw"]), np.ravel(d["ts_raw"])
        row.update(score_run(y, preds, int(d["window/n_train"])), finished=True)
        row.update({name: float(d[f"model/{name}"][-1]) for name in PARAMETERS if f"model/{name}" in d.files})
    return row, y, preds, days


def load_runs(results: Path, out: Path) -> pd.DataFrame:
    """
    Read all runs and write them to two files, so everything after this works without the run folders.

    Returns:
        runs - one row per run, also saved as runs.csv. good_fit = training R^2 of at least GOOD_FIT;
               failed runs are kept, with good_fit = False

    Args:
        results - folder of one launch of run.sh
        out - folder for runs.csv and curves.npz. curves.npz holds <dataset>/y (observed), <dataset>/days and
              <dataset>/preds (one line per run of that dataset, in the order of runs.csv, NaN = no value)
    """
    # runs are the numbered folders; the chunk_<n> folders next to them belong to the Slurm jobs
    run_dirs = sorted(p.parent for p in results.glob("*/*/*/hydra_config") if p.parent.name.isdigit())
    if not run_dirs:
        raise FileNotFoundError(f"no runs in {results}, look at the .log files there")
    # mostly waiting for the disk, so threads are enough
    with ThreadPoolExecutor(16) as pool:
        loaded = list(pool.map(load_one, run_dirs))

    runs = pd.DataFrame([row for row, *_ in loaded])
    if not runs.finished.any():
        raise RuntimeError(f"no run in {results} finished, look at the .log files there")
    runs["good_fit"] = runs["train_r2"] >= GOOD_FIT       # NaN >= 0.8 is False

    curves = {}
    for dataset, index in runs.groupby("dataset").indices.items():
        finished = [i for i in index if loaded[i][1] is not None]
        if not finished:
            print(f"no finished run on {dataset}")
            continue
        _, longest, _, days = max((loaded[i] for i in finished), key=lambda run: len(run[1]))
        preds = np.full((len(index), len(longest)), np.nan, dtype=np.float32)
        for line, i in enumerate(index):
            if loaded[i][2] is not None:
                preds[line, :len(loaded[i][2])] = loaded[i][2]
        curves |= {f"{dataset}/y": longest, f"{dataset}/days": days, f"{dataset}/preds": preds}

    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    np.savez_compressed(out / "curves.npz", **curves)
    print(f"{len(runs)} runs, {(~runs.finished).sum()} failed, {runs.good_fit.sum()} good fits -> {out}")
    return runs


# ---------------------------------------------------------------- tables

def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """
    How often each variant fits, and how good its forecasts are.

    Returns:
        summary - one row per dataset, model, variant and cut-off:
            runs, failed, good_fits, good_fits_% - failed runs count as not fitted
            score_median, score_q25, score_q75 - MAE / persistence MAE over the good fits (below 1 beats persistence)
            score_best_r2 - the same for the run with the highest training R^2
    """
    rows = []
    for key, group in runs.groupby(["dataset", "model", "variant", "cutoff"]):
        good = group[group.good_fit]
        low, mid, high = good.mae_ratio.quantile([0.25, 0.5, 0.75])
        rows.append(dict(zip(["dataset", "model", "variant", "cutoff"], key)) | {
            "runs": len(group), "failed": (~group.finished).sum(),
            "good_fits": len(good), "good_fits_%": 100 * len(good) / len(group),
            "score_median": mid, "score_q25": low, "score_q75": high,
            "score_best_r2": good.mae_ratio[good.train_r2.idxmax()] if len(good) else np.nan,
        })
    return pd.DataFrame(rows)


def compare(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Compare two variants start by start, for the pairs in COMPARISONS.

    Only starts where both variants fit the training window are scored. The difference is the score (MAE /
    persistence MAE) of the variant minus the score of the one it is compared with, so negative = the variant is better.

    Returns:
        comparisons - one row per pair, dataset, model and cut-off:
            both_fit - number of starts where both fit
            score, score_compared_with, difference - medians over these starts
            starts_better_%, starts_worse_% - single starts that change by more than MARGIN. A median difference
                of 0 can hide that many starts change
            result - better, worse or tie, or "too few fits" (fewer than MIN_RUNS)
    """
    keys = ["dataset", "model", "cutoff", "start"]
    rows = []
    for variant, other in COMPARISONS.items():
        columns = keys + ["good_fit", "mae_ratio"]
        pairs = runs.loc[runs.variant == variant, columns].merge(
            runs.loc[runs.variant == other, columns], on=keys, suffixes=("", "_other"), validate="one_to_one")
        for key, group in pairs.groupby(keys[:-1]):
            both = group[group.good_fit & group.good_fit_other]
            difference = both.mae_ratio - both.mae_ratio_other
            if len(both) < MIN_RUNS:
                result = "too few fits"
            elif abs(difference.median()) <= MARGIN:
                result = "tie"
            else:
                result = "better" if difference.median() < 0 else "worse"
            rows.append({"variant": variant, "compared_with": other} | dict(zip(keys, key)) | {
                "both_fit": len(both), "score": both.mae_ratio.median(),
                "score_compared_with": both.mae_ratio_other.median(), "difference": difference.median(),
                "starts_better_%": 100 * (difference < -MARGIN).mean(),
                "starts_worse_%": 100 * (difference > MARGIN).mean(), "result": result,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def label(variant: str) -> str:
    """Label of a variant in the figures: from LABELS, otherwise its name."""
    return LABELS.get(variant, variant)


def in_order(variants) -> list[str]:
    """The variants in the order of LABELS, then all others by name, with numbers sorted as numbers (16, 64, 128)."""
    def key(variant):
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", variant)]
    labelled = [variant for variant in LABELS if variant in set(variants)]
    return labelled + sorted(set(variants) - set(labelled), key=key)


def plot_overview(runs: pd.DataFrame, save_path: Path) -> None:
    """
    All variants (rows) and datasets (columns) at a glance. Left: share of runs that fit well. Right: median score
    of the good fits (MAE / persistence MAE), blue = better than persistence, red = worse.

    Both are first computed per cut-off, then averaged over the cut-offs (left: mean, right: median). Small numbers on the
    right: cut-offs with at least MIN_RUNS good fits.

    Args:
        runs - from load_runs
        save_path - PNG to write
    """
    summary = summarise(runs)
    summary["score_median"] = summary.score_median.where(summary.good_fits >= MIN_RUNS)
    models, variants = list(runs.model.unique()), in_order(runs.variant)
    names = {(m, v): f"{m}: {label(v)}" if len(models) > 1 else label(v) for m in models for v in variants}
    summary["row"] = [names[key] for key in zip(summary.model, summary.variant)]
    order = [name for name in names.values() if name in set(summary.row)]
    datasets = [dataset for dataset in TITLES if dataset in set(summary.dataset)]
    cells = summary.groupby(["row", "dataset"])
    share = cells["good_fits_%"].mean().unstack().reindex(index=order, columns=datasets)
    score = cells.score_median.median().unstack().reindex(index=order, columns=datasets)
    valid = cells.score_median.count().unstack().reindex(index=order, columns=datasets)
    total = cells.size().unstack().reindex(index=order, columns=datasets)

    fig, axes = plt.subplots(1, 2, figsize=(max(3.5 + 2.6 * len(datasets), 8.5), 1.8 + 0.42 * len(order)), sharey=True)
    axes[0].imshow(share, cmap="Greens", vmin=0, vmax=130, aspect="auto")
    # log scale, so half and double the persistence error are equally strong
    axes[1].imshow(np.log2(score), cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
    for i, j in np.ndindex(share.shape):
        axes[0].text(j, i, f"{share.iat[i, j]:.0f} %", ha="center", va="center", fontsize=9)
        text = f"{score.iat[i, j]:.2g}" if valid.iat[i, j] else "–"
        dark = valid.iat[i, j] and abs(np.log2(score.iat[i, j])) > 2.6
        axes[1].text(j, i, f"{text}  ({valid.iat[i, j]:.0f}/{total.iat[i, j]:.0f})", ha="center", va="center", fontsize=9,
                     color="white" if dark else "black")
    for ax, title in zip(axes, ("runs that fit well", "median score (cut-offs with enough fits)")):
        ax.set_xticks(range(len(datasets)), [TITLES[d] for d in datasets], fontsize=9)
        ax.set_yticks(range(len(order)), order, fontsize=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=10)
    fig.text(0.99, 0.01, f"Fit well: training R² ≥ {GOOD_FIT}. Score: MAE / persistence MAE, below 1 (blue) beats "
             "persistence.", ha="right", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_scores(runs: pd.DataFrame, curves: dict[str, np.ndarray], variants: list[str], save_path: Path) -> None:
    """
    One column per dataset. Top row: the data. Below, one row per model: MAE / persistence MAE against cut-off, one
    line per variant. Line = median of the good fits, band = middle 50 %.

    Args:
        runs, curves - from load_runs
        variants - which ones to draw, at most 8
        save_path - PNG to write
    """
    summary = summarise(runs)
    summary = summary[summary.good_fits >= MIN_RUNS]
    models = list(runs.model.unique())
    datasets = [dataset for dataset in TITLES if f"{dataset}/y" in curves]
    fig, axes = plt.subplots(1 + len(models), len(datasets), sharex="col", squeeze=False,
                             figsize=(1 + max(3.5 * len(datasets), 6), 0.9 + 2.7 * (1 + len(models))))
    for ax, dataset in zip(axes[0], datasets):
        cutoffs = sorted(runs[runs.dataset == dataset].cutoff.unique())
        ax.plot(curves[f"{dataset}/days"], curves[f"{dataset}/y"], color="black", lw=1.2)
        for cutoff in cutoffs:
            ax.axvline(cutoff, color="#999999", lw=0.8, ls=":")
        ax.set_ylim(bottom=0)
        ax.set_xticks(cutoffs)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.set_title(TITLES[dataset], fontsize=10)
    axes[0, 0].set_ylabel(f"data\n{COUNTS.get(datasets[0], 'new cases per day')}")

    for model, row in zip(models, axes[1:]):
        for ax, dataset in zip(row, datasets):
            for variant, colour, style in zip(variants, VARIANT_COLOURS, cycle(["-", "--", "-.", ":"])):
                line = summary[(summary.dataset == dataset) & (summary.model == model) & (summary.variant == variant)]
                ax.fill_between(line.cutoff, line.score_q25, line.score_q75, color=colour, alpha=0.15, lw=0)
                ax.plot(line.cutoff, line.score_median, color=colour, lw=2, ls=style, marker="o", ms=5, label=label(variant))
            ax.axhline(1, color="#666666", lw=1, ls=":", label="persistence")
            ax.set_yscale("log")
        name = "" if "architecture" in SCAN else f"{model}\n"
        row[0].set_ylabel(f"{name}MAE / persistence MAE", linespacing=1.5)
    # all scores on one scale: the widest range of all panels
    low, high = np.array([ax.get_ylim() for ax in axes[1:].flat]).T
    for ax in axes[1:].flat:
        ax.set_ylim(low.min(), high.max())
        ax.tick_params(labelleft=ax in axes[:, 0])
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    fig.supxlabel("day (dots and dotted lines: training cut-offs)")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper center", ncols=min(len(variants) + 1, 5),
               frameon=False, fontsize=9)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_forecasts(runs: pd.DataFrame, curves: dict[str, np.ndarray], variants: list[str],
                   dataset: str, model: str, save_path: Path) -> None:
    """
    The forecasts from every cut-off on one time axis, one panel per variant.

    Line = median forecast of the good fits, dark band = middle 50 % of them, light band = middle 90 %. The bands
    show how much the starts disagree, they are not uncertainty intervals of the forecast. The training fits are
    not shown. Above each forecast: number of good fits.

    Args:
        runs, curves - from load_runs
        variants - which ones to draw
        dataset, model - e.g. "covid", "parameter_additive"
        save_path - PNG to write
    """
    of_dataset = runs[runs.dataset == dataset].reset_index(drop=True)   # row = line in preds
    y, preds, days = (curves[f"{dataset}/{name}"] for name in ("y", "preds", "days"))
    cutoffs = sorted(of_dataset.cutoff.unique())
    top = 1.6 * y.max()     # from the data only: a forecast that explodes would flatten it

    fig, axes = plt.subplots(len(variants), 1, figsize=(13, 1 + 3.75 * len(variants)), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[:, 0]
    for ax, variant in zip(axes, variants):
        in_panel = of_dataset[(of_dataset.variant == variant) & (of_dataset.model == model)]
        ax.plot(days, y, color="black", lw=1.6 if len(y) < 200 else 0.7, zorder=3)
        for cutoff, colour in zip(cutoffs, cycle(CUTOFF_COLOURS)):
            at_cutoff = in_panel[in_panel.cutoff == cutoff]
            lines = preds[at_cutoff.index[at_cutoff.good_fit]]
            ax.axvline(cutoff, color=colour, lw=1.2, ls=":")
            ax.annotate(f"{len(lines)} of {len(at_cutoff)} fit well", (cutoff, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, 3), textcoords="offset points", fontsize=9, color="#444444")
            if len(lines) == 0:
                continue
            window = np.flatnonzero((days > cutoff) & ~np.isnan(lines).all(axis=0))
            low90, low50, mid, high50, high90 = np.nanpercentile(lines[:, window], [5, 25, 50, 75, 95], axis=0)
            ax.fill_between(days[window], low90, high90, color=colour, alpha=0.18, lw=0)
            ax.fill_between(days[window], low50, high50, color=colour, alpha=0.35, lw=0)
            ax.plot(days[window], mid, color=colour, lw=2.6, zorder=4)
        ax.set_ylim(0, top)
        ax.margins(x=0.01)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(label(variant), loc="left", fontsize=11, pad=20)

    ticks = [f"{cutoff}" for cutoff in cutoffs]
    if dataset in DAY_ZERO:
        dates = pd.Timestamp(DAY_ZERO[dataset]) + pd.to_timedelta(cutoffs, unit="D")
        ticks = [f"{tick}\n{date.day} {date:%b}" for tick, date in zip(ticks, dates)]
    axes[-1].set_xticks(cutoffs, ticks)
    axes[-1].set_xlabel("day (training cut-offs)")
    axes[0].legend(handles=[
        plt.Line2D([], [], color="black", lw=1.6, label="data"),
        plt.Line2D([], [], color="#777777", lw=2.6, label="median forecast"),
        plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=0.5, lw=0, label="middle 50 % of the runs that fit well"),
        plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=0.18, lw=0, label="middle 90 % of the runs that fit well"),
    ], loc="upper right", fontsize=9, framealpha=0.9, edgecolor="none")
    name = "" if "architecture" in SCAN else f", {model}"
    fig.suptitle(f"{TITLES[dataset]}: forecasts from each training cut-off{name}")
    fig.supylabel(COUNTS.get(dataset, "new cases per day"))
    fig.text(0.99, 0.005, f"Fit well: training R² ≥ {GOOD_FIT}. y-axis capped at {top:,.0f}.",
             ha="right", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- command line

def main() -> None:
    """Runs one of the three steps at the top of this file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["load", "tables", "figures"])
    parser.add_argument("folder", type=Path, help="load: <results>; tables, figures: <results>/analysis")
    parser.add_argument("--name", default="", help="extra run: write to tables/<name>/ and figures/<name>/")
    args = parser.parse_args()

    if args.step == "load":
        load_runs(args.folder, args.folder / "analysis")
        return

    runs = pd.read_csv(args.folder / "runs.csv")
    if unknown := set(runs.dataset) - set(TITLES):
        raise SystemExit(f"add to TITLES at the top of analyze.py: {', '.join(sorted(unknown))}")

    if args.step == "tables":
        out = HERE / "tables" / args.name
        out.mkdir(parents=True, exist_ok=True)
        summary = summarise(runs)
        summary.round(3).to_csv(out / "summary.csv", index=False)
        print(summary.round(2).to_string(index=False))
        comparisons = compare(runs)
        if len(comparisons):
            comparisons.round(3).to_csv(out / "comparisons.csv", index=False)
            counts = comparisons.groupby(["variant", "compared_with", "dataset", "result"]).size().unstack(fill_value=0)
            print(f"\nstart by start, number of cut-offs\n{counts.to_string()}")
        print(f"\ntables -> {out}")
        return

    with np.load(args.folder / "curves.npz") as f:
        curves = dict(f)
    out = HERE / "figures" / args.name
    plot_overview(runs, out / "overview.png")
    variants = SHOW or in_order(runs.variant)
    if len(variants) > len(VARIANT_COLOURS):
        print(f"{len(variants)} variants: only the overview is drawn. Choose up to {len(VARIANT_COLOURS)} in SHOW")
    else:
        plot_scores(runs, curves, variants, out / "scores.png")
        for dataset, model in runs[["dataset", "model"]].drop_duplicates().itertuples(index=False):
            if f"{dataset}/y" in curves:
                plot_forecasts(runs, curves, variants, dataset, model,
                               out / "forecasts" / f"{dataset}_{model.replace(' ', '_')}.png")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
