"""
Analysis of the waning immunity experiment (scores and decision rule: waning_experiment_design.md).

Run from the repo root, <results> = multirun/early_outbreak_detect_waning_immunity/<stamp>:

    # 1. where the results are (allegro): reads every run, writes runs.csv and curves.npz
    uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py load <results>

    # 2. anywhere: needs only those two files
    uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py figures <folder with runs.csv>

Contents:
    load_runs           - one row per run: training R^2, MAE / persistence MAE, fitted omega
    plot_trajectories   - rolling origin: fits and forecasts with and without waning, one panel per cut-off
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.post_run_analysis import r2_coefficient_of_determination, scaler_performance

HERE = Path(__file__).resolve().parent

GOOD_FIT = 0.8      # training R^2 from which a run counts as fitted

# launch -> (waning in the model?, flow the network corrects); pure_prior has no network
LAUNCHES = {
    "waning_on":      (True, "infection"),
    "waning_off":     (False, "infection"),
    "correct_waning": (True, "waning"),
}
TITLES = {
    "covid": "COVID-19 Germany, wave 1",
    "ebola": "Ebola (simulated)",
    "synthetic_waning": "Synthetic, with waning",
    "synthetic_no_waning": "Synthetic, without waning",
}
WITH, WITHOUT = "#eb6834", "#2a78d6"


# ---------------------------------------------------------------- load

def score_run(y: np.ndarray, preds: np.ndarray, n_train: int) -> dict[str, float]:
    """
    Training fit and forecast error of one run, raw and on the log scale (log(1 + cases)).

    Returns:
        scores - train_r2, forecast_mae, persistence_mae, mae_ratio, and train_r2_log, mae_ratio_log

    Args:
        y - observed new cases, training window and then forecast window
        preds - predictions on the same days
        n_train - number of training days
    """
    scores = {}
    for suffix, f in (("", lambda x: x), ("_log", lambda x: np.log1p(np.clip(x, 0, None)))):
        obs, pred = f(y), f(preds)
        obs_fore = obs[n_train:]
        # persistence: every forecast day is like the last training day
        persistence = np.full_like(obs_fore, obs[n_train - 1])
        mae = scaler_performance(obs_fore, pred[n_train:], prefix="model")["model/mae"]
        persistence_mae = scaler_performance(obs_fore, persistence, prefix="persistence")["persistence/mae"]

        scores[f"train_r2{suffix}"] = float(r2_coefficient_of_determination(obs[:n_train], pred[:n_train]))
        scores[f"mae_ratio{suffix}"] = mae / persistence_mae
        if not suffix:
            scores.update(forecast_mae=mae, persistence_mae=persistence_mae)
    return scores


def load_one(run_dir: Path) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """
    Read one run folder <results>/<dataset>/<launch>/<number>.

    Returns:
        row - settings and scores; a failed run has finished = False and no scores
        y, preds - observed and predicted cases (None for a failed run)
    """
    dataset, launch, number = run_dir.parts[-3:]
    lines = (run_dir / "hydra_config" / "overrides.yaml").read_text().splitlines()
    overrides = dict(line.removeprefix("- ").split("=", 1) for line in lines if "=" in line)
    model = overrides["architecture"]
    waning, corrects = LAUNCHES[launch]
    row = {
        "dataset": dataset, "launch": launch, "number": int(number), "model": model,
        "waning": waning, "corrects": "nothing" if model == "pure_prior" else corrects,
        "cutoff": int(overrides["experiments.train_end"]), "start": int(overrides["ode_init.row"]),
        "finished": False,
    }
    files = list(run_dir.glob("*_results.npz"))
    if not files:
        return row, None, None

    with np.load(files[0], allow_pickle=True) as d:
        y, preds = np.ravel(d["y_raw"]), np.ravel(d["preds_raw"])
        row.update(score_run(y, preds, int(d["window/n_train"])), finished=True)
        for name in ("beta", "gamma", "omega"):
            row[name] = float(d[f"model/{name}"][-1])
    summary = run_dir / "run_summary.csv"
    if summary.exists():
        starts = pd.read_csv(summary).iloc[0]
        for name in ("beta", "gamma", "omega"):
            row[f"start_{name}"] = float(starts[f"start_{name}"])
    return row, y, preds


def load_runs(results: Path, out: Path) -> pd.DataFrame:
    """
    Read all runs and write them to two files, so everything after this works without the run folders.

    Returns:
        runs - one row per run, also saved as runs.csv. good_fit = training R^2 of at least GOOD_FIT;
               failed runs are kept, with good_fit = False

    Args:
        results - folder of one launch of waning_immunity_run.sh
        out - folder for runs.csv and curves.npz. curves.npz holds <dataset>/y (observed cases) and
              <dataset>/preds (one line per run of that dataset, in the order of runs.csv, NaN = no value)
    """
    # runs are the numbered folders; the chunk_<n> folders next to them belong to the Slurm jobs
    run_dirs = sorted(p.parent for p in results.glob("*/*/*/hydra_config") if p.parent.name.isdigit())
    if not run_dirs:
        raise FileNotFoundError(f"no runs in {results}")
    # mostly waiting for the disk, so threads are enough
    with ThreadPoolExecutor(16) as pool:
        loaded = list(pool.map(load_one, run_dirs))

    runs = pd.DataFrame([row for row, _, _ in loaded])
    runs["good_fit"] = runs["train_r2"] >= GOOD_FIT       # NaN >= 0.8 is False

    curves = {}
    for dataset, index in runs.groupby("dataset").indices.items():
        ys = [loaded[i][1] for i in index if loaded[i][1] is not None]
        longest = max(ys, key=len)
        preds = np.full((len(index), len(longest)), np.nan, dtype=np.float32)
        for line, i in enumerate(index):
            if loaded[i][2] is not None:
                preds[line, :len(loaded[i][2])] = loaded[i][2]
        curves[f"{dataset}/y"], curves[f"{dataset}/preds"] = longest, preds

    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    np.savez_compressed(out / "curves.npz", **curves)
    print(f"{len(runs)} runs, {(~runs.finished).sum()} failed, {runs.good_fit.sum()} good fits -> {out}")
    return runs


# ---------------------------------------------------------------- figures

def plot_trajectories(runs: pd.DataFrame, curves: dict[str, np.ndarray],
                      dataset: str, model: str, corrects: str, save_path: Path) -> None:
    """
    Rolling origin trajectories: one panel per cut-off, with waning against without.

    Line = median of the good fits, band = middle 50 % of them. The band shows how much the starts
    disagree, it is not an uncertainty interval of the forecast. Every panel has its own axes and ends with
    its forecast window.

    Args:
        runs, curves - from load_runs
        dataset, model - e.g. "ebola", "pure_prior"
        corrects - "nothing" (pure_prior), "infection" or "waning". Models that correct waning are compared
                   with the infection correction of the model without waning
        save_path - PNG to write
    """
    of_dataset = runs[runs.dataset == dataset].reset_index(drop=True)   # row = line in preds
    y, preds = curves[f"{dataset}/y"], curves[f"{dataset}/preds"]
    of_model = of_dataset[of_dataset.model == model]
    without_corrects = "infection" if corrects == "waning" else corrects
    arms = [
        ("with waning", WITH, "-", of_model[of_model.waning & (of_model.corrects == corrects)]),
        ("without waning", WITHOUT, "--", of_model[~of_model.waning & (of_model.corrects == without_corrects)]),
    ]
    cutoffs = sorted(of_model.cutoff.unique())
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    axes = axes.ravel()

    for ax, cutoff in zip(axes, cutoffs):
        counts = []
        end = np.flatnonzero(~np.isnan(preds[of_model.index[of_model.cutoff == cutoff]]).all(axis=0)).max()
        for label, colour, style, arm in arms:
            at_cutoff = arm[arm.cutoff == cutoff]
            good = at_cutoff.index[at_cutoff.good_fit]
            counts.append(f"{label.split()[0]} {len(good)}/{len(at_cutoff)}")
            if len(good) == 0:
                continue
            lines = preds[good]
            days = np.flatnonzero(~np.isnan(lines).all(axis=0))
            low, mid, high = np.percentile(lines[:, days], [25, 50, 75], axis=0)
            ax.fill_between(days, low, high, color=colour, alpha=0.25, lw=0)
            ax.plot(days, mid, color=colour, lw=2, ls=style)
        ax.plot(np.arange(end + 1), y[:end + 1], ".", color="black", ms=2.5, zorder=1)
        ax.axvline(cutoff, color="#666666", lw=1, ls=":")
        # from the data only: a forecast that explodes would flatten it
        ax.set_ylim(0, 1.6 * np.nanmax(y[:end + 1]))
        ax.set_title(f"trained to day {cutoff}\ngood fits: {', '.join(counts)}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[len(cutoffs):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=colour, lw=2, ls=style, label=label)
               for label, colour, style, _ in arms]
    handles += [plt.Line2D([], [], color="black", ls="", marker=".", label="data"),
                plt.Line2D([], [], color="#666666", lw=1, ls=":", label="training cut-off")]
    axes[-1].legend(handles=handles, loc="center", frameon=False,
                    title="line: median of the good fits\nband: middle 50 % of the good fits")
    network = "no network" if corrects == "nothing" else f"network corrects {corrects}"
    fig.suptitle(f"{TITLES[dataset]}: {model}, {network}")
    fig.supxlabel("day")
    fig.supylabel("new cases")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def make_figures(runs: pd.DataFrame, curves: dict[str, np.ndarray], out: Path) -> None:
    """One trajectory figure per dataset, model and corrected flow."""
    combinations = runs[runs.waning][["dataset", "model", "corrects"]].drop_duplicates()
    for dataset, model, corrects in combinations.itertuples(index=False):
        name = f"trajectories_{dataset}_{model}" + ("" if corrects == "nothing" else f"_{corrects}")
        plot_trajectories(runs, curves, dataset, model, corrects, out / f"{name}.png")
    print(f"{len(combinations)} figures -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["load", "figures"])
    parser.add_argument("folder", type=Path, help="load: <results>; figures: folder with runs.csv")
    parser.add_argument("--out", type=Path, help="default: <results>/analysis for load, figures/ here for figures")
    args = parser.parse_args()

    if args.step == "load":
        load_runs(args.folder, args.out or args.folder / "analysis")
    else:
        runs = pd.read_csv(args.folder / "runs.csv")
        with np.load(args.folder / "curves.npz") as f:
            curves = dict(f)
        make_figures(runs, curves, args.out or HERE / "figures")
