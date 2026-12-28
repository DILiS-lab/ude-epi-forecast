"""
Analysis of the construction equivalence experiment (design and rule: README.md).

Run from the repo root. run.sh does this by itself after the last run:

    .venv/bin/python experiments/construction_equivalence/analyze.py <results>

<results> = multirun/construction_equivalence/<stamp>. Writes into <results>/analysis:
    runs.csv            one row per run: training R^2, MAE / persistence MAE
    comparisons.csv     one row per pair of models, dataset and cut-off, with the verdict
    summary.csv         one row per pair of models: number of cells per verdict
    fig1_distances.png  how far apart the forecasts are, against the yardstick
    fig2_forecasts.png  median fit and forecast of each construction

Contents:
    load_run       - scores and curves of one run
    beta_effective - the infection rate a run implies, beta(t), whatever the construction corrects
    compare        - one pair of models on one dataset and cut-off, same start against same start
    plot_distances, plot_forecasts
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MARGIN = 0.05       # same margin as in the waning immunity experiment
MIN_PAIRS = 10      # a cell counts with at least this many starts that fit in both models
MIN_CELLS = 8       # a pair gets a result if at least this many of the 12 cells count ...
MIN_SHARE = 0.8     # ... and at least this share of them has the same verdict
FIT_GAP = 0.10      # "equivalent" also needs fit rates (all runs) within 10 percentage points
# training R^2 from which a run counts as fitted. Fulton: on the log scale, where it is trained;
# the data are noisy, and in the pilot (parameter_perturbative only) every run reached 0.63 to 0.81
GOOD_FIT = {"covid": 0.8, "covid_seir": 0.8, "ebola": 0.8, "scarlet": 0.8, "fulton": 0.5}

RESEED = "reseed"   # parameter_perturbative with other network weights
PAIRS = [
    ("parameter_perturbative", RESEED),
    ("parameter_perturbative", "parameter_additive"),
    ("parameter_perturbative", "process_perturbative"),
    ("process_perturbative", "process_replacement"),
]
TITLES = {"covid": "COVID-19 Germany", "covid_seir": "COVID-19, SEIR, lr 2e-2",
          "fulton": "Fulton, influenza A wastewater",
          "ebola": "Ebola (simulated)", "scarlet": "Scarlet fever (simulated)"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
# parameter_additive shares the blue of parameter_perturbative and is told apart by its dashes
STYLES = {"parameter_perturbative": (BLUE, "-", 2.6), "parameter_additive": ("#0e3d7e", (0, (2, 2)), 1.6),
          "process_perturbative": (ORANGE, "-", 1.6), "process_replacement": (GREEN, "-", 1.6)}


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    """R^2 = 1 - sum of squared errors / total sum of squares."""
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def beta_effective(d, model: str) -> np.ndarray:
    """
    The infection rate this run implies on every grid day of the training window.

    Parameter constructions correct beta itself. Process constructions correct or replace the infection
    flow F, so beta = F * N / (S * I). Comparing beta(t) shows whether two constructions learned the same thing.

    Returns:
        beta - per day, shape (training days,)

    Args:
        d - the run's results npz
        model - the construction
    """
    corrected = np.ravel(d["base_values_traj"] + d["correction_traj"])
    z = d["compartments_raw"]
    if not model.startswith("parameter"):
        S, I = z[:, 0], z[:, -2]     # SIR or SEIR: I comes just before R
        corrected = corrected * float(d["y_scale"]) * z[0].sum() / (S * I)   # flows are saved scaled
    last_train_day = np.ravel(d["ts_raw"])[int(d["window/n_train"]) - 1]
    return corrected[np.ravel(d["grid_ts_raw"]) <= last_train_day + 1e-3]


def load_run(run_dir: Path) -> tuple[dict, dict | None]:
    """
    Read one run folder <results>/<dataset>/<launch>/<number>.

    Returns:
        row - settings and scores; a failed run has fitted = False and no scores
        curves - y, preds, days, n_train and beta (beta_effective), None for a failed run
    """
    dataset, launch = run_dir.parts[-3:-1]
    lines = (run_dir / "hydra_config" / "overrides.yaml").read_text().splitlines()
    overrides = dict(line.removeprefix("- ").strip("'").split("=", 1) for line in lines if "=" in line)
    construction = overrides["architecture"]
    row = {"dataset": dataset, "model": RESEED if launch == RESEED else construction,
           "cutoff": int(overrides["experiments.train_end"]), "start": int(overrides["ode_init.row"]),
           "fitted": False}
    files = list(run_dir.glob("*_results.npz"))
    if not files:
        return row, None

    with np.load(files[0], allow_pickle=True) as d:
        y, preds = np.ravel(d["y_raw"]), np.ravel(d["preds_raw"])
        n = int(d["window/n_train"])
        curves = {"y": y, "preds": preds, "days": np.ravel(d["ts_raw"]), "n_train": n,
                  "beta": beta_effective(d, construction)}
    f = (lambda x: np.log(np.maximum(x, 1e-6))) if dataset == "fulton" else (lambda x: x)
    persistence_mae = np.mean(np.abs(y[n:] - y[n - 1]))
    row["train_r2"] = r2(f(y[:n]), f(preds[:n]))
    row["persistence_mae"] = persistence_mae
    row["mae_ratio"] = np.mean(np.abs(y[n:] - preds[n:])) / persistence_mae
    row["fitted"] = bool(np.isfinite(preds).all() and row["train_r2"] >= GOOD_FIT[dataset])
    return row, curves


def compare(runs: pd.DataFrame, curves: dict, a: str, b: str, dataset: str, cutoff: int) -> dict:
    """
    One pair of models on one dataset and cut-off, over the starts where both fit.

    Returns:
        row - fits_a, fits_b (starts that fit), n_pairs and the medians over the pairs of
            forecast_distance: mean |forecast a - forecast b| / persistence MAE
            score_difference:  (MAE / persistence MAE) of b minus that of a
            train_distance:    mean |fit a - fit b| / mean observed value
            beta_factor:       typical factor between the two beta(t), 1 = identical
    """
    cell = runs[(runs.dataset == dataset) & (runs.cutoff == cutoff) & runs.fitted]
    one, two = (cell[cell.model == m].set_index("start") for m in (a, b))
    starts = one.index.intersection(two.index)
    row = {"model_a": a, "model_b": b, "dataset": dataset, "cutoff": cutoff,
           "fits_a": len(one), "fits_b": len(two), "n_pairs": len(starts)}
    values = []
    for start in starts:
        ca, cb = curves[dataset, cutoff, a, start], curves[dataset, cutoff, b, start]
        n = ca["n_train"]
        gap = np.abs(ca["preds"] - cb["preds"])
        ratio = np.abs(np.log(np.maximum(ca["beta"], 1e-12) / np.maximum(cb["beta"], 1e-12)))
        values.append((gap[n:].mean() / one.persistence_mae[start], two.mae_ratio[start] - one.mae_ratio[start],
                       gap[:n].mean() / ca["y"][:n].mean(), np.exp(np.median(ratio))))
    names = ["forecast_distance", "score_difference", "train_distance", "beta_factor"]
    row.update(zip(names, np.median(values, axis=0) if values else [np.nan] * 4))
    return row


def add_verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """The rule of the README, per cell: same, different, unclear, or not counted."""
    yardstick = table[table.model_b == RESEED].set_index(["dataset", "cutoff"])

    def verdict(row):
        ref = yardstick.loc[(row.dataset, row.cutoff)]
        if min(row.n_pairs, ref.n_pairs) < MIN_PAIRS:
            return "too few fits"
        if abs(ref.score_difference) > MARGIN:
            return "too noisy"
        if row.model_b == RESEED:
            return "yardstick"
        limit = max(MARGIN, ref.forecast_distance)
        if row.forecast_distance <= limit and abs(row.score_difference) <= MARGIN:
            return "same"
        return "different" if row.forecast_distance > 2 * limit else "unclear"

    return table.assign(verdict=table.apply(verdict, axis=1))


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)


def plot_distances(table: pd.DataFrame, out: Path) -> None:
    """One panel per dataset, one row per pair of models, one dot per cut-off (darker = later)."""
    datasets = [d for d in TITLES if d in set(table.dataset)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3 * len(datasets) + 2, 3.2), sharey=True, sharex=True,
                             squeeze=False)
    names = {RESEED: "yardstick: other network weights"}
    for ax, dataset in zip(axes[0], datasets):
        cutoffs = sorted(table[table.dataset == dataset].cutoff.unique())
        for i, (a, b) in enumerate(PAIRS):
            rows = table[(table.dataset == dataset) & (table.model_a == a) & (table.model_b == b)]
            for r in rows.itertuples():
                k = cutoffs.index(r.cutoff)
                shades = ["#c9c8c3", "#97958f", "#5c5b56"] if b == RESEED else ["#84b9f3", BLUE, "#0e3d7e"]
                counted = r.verdict not in ("too few fits", "too noisy")
                ax.plot(max(r.forecast_distance, 1e-3), i + 0.18 * (k - 1), "o", ms=8, mew=1.4,
                        mec=shades[k % 3], mfc=shades[k % 3] if counted else "white", zorder=3)
        ax.axvline(MARGIN, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_xscale("log")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(f"{TITLES[dataset]}\ncut-offs {', '.join(map(str, cutoffs))}", fontsize=9, color=INK, loc="left")
        ax.set_yticks(range(len(PAIRS)),
                      [names.get(b, f"{a}\nvs {b}") for a, b in PAIRS])
        ax.set_ylim(len(PAIRS) - 0.5, -0.5)
        _clean(ax)
    fig.supxlabel("distance between the two forecasts / persistence MAE (median over starts, log scale)\n"
                  "darker = later cut-off, hollow = cell not counted, dashed line = margin 0.05", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_forecasts(runs: pd.DataFrame, curves: dict, out: Path) -> None:
    """One panel per dataset and cut-off: data, and the median over the fitted starts of each construction."""
    datasets = [d for d in TITLES if d in set(runs.dataset)]
    n_col = max(runs[runs.dataset == d].cutoff.nunique() for d in datasets)
    fig, axes = plt.subplots(len(datasets), n_col, figsize=(3.6 * n_col, 2.3 * len(datasets)), squeeze=False)
    for i, dataset in enumerate(datasets):
        for j in range(n_col):
            ax = axes[i, j]
            _clean(ax)
            cutoffs = sorted(runs[runs.dataset == dataset].cutoff.unique())
            if j >= len(cutoffs):
                ax.axis("off")
                continue
            cell = [(k[2], c) for k, c in curves.items() if k[:2] == (dataset, cutoffs[j])]
            fitted = set(map(tuple, runs[runs.fitted][["dataset", "cutoff", "model", "start"]].values))
            if cell:
                c = cell[0][1]
                ax.plot(c["days"], c["y"], "o", ms=3, color="#b9b8b2", label="data")
                ax.axvspan(c["days"][c["n_train"] - 1], c["days"][-1], color="#f4f3ef", zorder=0)
                ax.set_ylim(0, 1.6 * c["y"].max())
            for model, (color, dash, width) in STYLES.items():
                preds = [c["preds"] for k, c in curves.items() if k[:3] == (dataset, cutoffs[j], model) and k in fitted]
                if preds:
                    ax.plot(c["days"], np.median(preds, axis=0), color=color, ls=dash, lw=width, label=model)
            ax.set_title(f"{TITLES[dataset]}, cut-off {cutoffs[j]}", fontsize=8.5, color=INK, loc="left")
    handles = {}
    for ax in axes.ravel():
        handles.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.supylabel("new cases, or concentration for Fulton (shaded = forecast window)", fontsize=8, color=MUTED)
    fig.supxlabel("day\n\n", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    """Load every run, compare the pairs, apply the rule, write tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    results = parser.parse_args().results
    out = results / "analysis"
    out.mkdir(exist_ok=True)

    rows, curves = [], {}
    # runs are the numbered folders; the chunk_<n> folders next to them belong to the jobs
    for run_dir in sorted(p.parent for p in results.glob("*/*/*/hydra_config") if p.parent.name.isdigit()):
        row, run_curves = load_run(run_dir)
        rows.append(row)
        if run_curves is not None:
            curves[row["dataset"], row["cutoff"], row["model"], row["start"]] = run_curves
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)

    cells = sorted(set(zip(runs.dataset, runs.cutoff)))
    table = add_verdicts(pd.DataFrame([compare(runs, curves, a, b, *cell) for a, b in PAIRS for cell in cells]))
    table.round(4).to_csv(out / "comparisons.csv", index=False)

    summary = table[table.model_b != RESEED].groupby(["model_a", "model_b"], sort=False).verdict.value_counts()
    summary = summary.unstack(fill_value=0).reindex(
        columns=["same", "different", "unclear", "too noisy", "too few fits"], fill_value=0)
    fit_rate = runs.groupby("model").fitted.mean()
    summary["fit_rate_a"] = [fit_rate[a] for a, _ in summary.index]
    summary["fit_rate_b"] = [fit_rate[b] for _, b in summary.index]
    counted = summary[["same", "different", "unclear"]].sum(axis=1)
    mostly = {v: (counted >= MIN_CELLS) & (summary[v] >= MIN_SHARE * counted) for v in ("same", "different")}
    close = (summary.fit_rate_a - summary.fit_rate_b).abs() <= FIT_GAP
    summary["result"] = np.select([mostly["same"] & close, mostly["same"], mostly["different"]],
                                  ["equivalent in practice", "same forecasts, different fit rate", "different"],
                                  "not settled")
    summary.to_csv(out / "summary.csv")
    plot_distances(table, out / "fig1_distances.png")
    plot_forecasts(runs, curves, out / "fig2_forecasts.png")

    print("fitted runs:\n", runs.pivot_table(index=["dataset", "cutoff"], columns="model", values="fitted",
                                             aggfunc="sum").to_string())
    print("\n", table.round(3).to_string(index=False), "\n\n", summary.to_string(), f"\n\nwritten to {out}")


if __name__ == "__main__":
    main()
