"""
Analysis of the waning immunity experiment (scores and decision rule: waning_experiment_design.md).

Run from the repo root, <results> = multirun/early_outbreak_detect_waning_immunity/<stamp>:

    # 1. where the results are (allegro): reads every run, writes runs.csv and curves.npz
    uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py load <results>

    # 2. anywhere: with and without waning compared, decision rule. Writes tables/ next to this script
    uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py compare <folder with runs.csv>
    #    second opinion (UQ=1 runs, no decision rule): add --out experiments/early_outbreak_detect_waning_immunity/tables/uq_pilot

    # 3. anywhere: figures/ next to this script, and all trajectories next to runs.csv
    uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py figures <folder with runs.csv>

    # 4. anywhere: figures/forecasts/, one figure per case dataset and model. The file names contain the model, so the
    #    main run, the third UDE and influenza can share the folder (not the UQ=1 runs, they have the same models)
    uv run python experiments/early_outbreak_detect_waning_immunity/analyze.py forecasts <folder with runs.csv>

Contents:
    load_runs           - one row per run: training R^2, MAE / persistence MAE, fitted omega
    compare_pairs       - win / tie / loss for waning, per dataset, model and cut-off
    apply_rule          - the three conditions of the design document
    best_by_training    - second view: the best-trained UDE with waning against the best without
    plot_scores         - the data, and MAE / persistence MAE against cut-off, with and without waning
    plot_trajectories   - rolling origin: fits and forecasts with and without waning, one panel per cut-off
    plot_forecasts      - the forecasts from all cut-offs on one time axis, one panel without waning and one with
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
GOOD_FIT_LOG = 0.5  # the same for wastewater (datasets named fulton_...), on the log scale: single samples scatter a lot
MARGIN = 0.05       # a win or loss is a median difference in MAE ratio beyond this
MIN_PAIRS = 5       # a comparison is valid with at least this many pairs where both fit

# launch -> (waning in the model?, flow the network corrects); pure_prior has no network
LAUNCHES = {
    "waning_on":      (True, "infection"),
    "waning_off":     (False, "infection"),
    "correct_waning": (True, "waning"),
}
TITLES = {
    "covid": "COVID-19 Germany, wave 1",
    "ebola": "Ebola (simulated)",
    "synthetic_waning": "Synthetic, with waning immunity",
    "synthetic_no_waning": "Synthetic, without waning immunity",
    "influenza": "Influenza inpatients (simulated)",
    # waning_fulton_run.sh: start of the shedding rate, and gamma fixed or trained
    "fulton_rate300_gamma_fixed": "Influenza A in wastewater, Fulton (shedding rate from 300, γ fixed)",
    "fulton_rate300_gamma_trained": "Influenza A in wastewater, Fulton (shedding rate from 300, γ trained)",
    "fulton_rate10_gamma_fixed": "Influenza A in wastewater, Fulton (shedding rate from 10, γ fixed)",
    "fulton_rate10_gamma_trained": "Influenza A in wastewater, Fulton (shedding rate from 10, γ trained)",
}
# what the data count, if not new cases per day
COUNTS = {"influenza": "new inpatients (weekly data)"} | {
    dataset: "virus concentration (copies/g)" for dataset in TITLES if dataset.startswith("fulton")}
# the datasets of the decision rule; influenza is not part of it
RULE_DATASETS = {"covid", "ebola", "synthetic_waning", "synthetic_no_waning"}
WITH, WITHOUT = "#eb6834", "#2a78d6"
# plot_forecasts: one colour per cut-off, without the two above because they mean with / without waning
CUTOFF_COLOURS = ["#00a887", "#7a55c7", "#5fae2e", "#8a5a3c", "#e0609a", "#d99a00", "#c93a3a"]
DAY_ZERO = {"covid": "2020-02-20"}      # the simulated datasets have no dates


def corrected_quantity(model: str, corrects: str) -> str:
    """
    What the network changes, for the figures: a rate in the parameter UDEs, a flow in the process UDEs.

    Example:
        corrected_quantity("parameter_additive", "infection") -> "β"
        corrected_quantity("process_perturbative", "waning") -> "the R → S flow"
    """
    if model.startswith("parameter"):
        return {"infection": "β", "waning": "ω (waning immunity)"}[corrects]
    return {"infection": "the S → I flow", "waning": "the R → S flow (waning immunity)"}[corrects]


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


def load_one(run_dir: Path) -> tuple[dict, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Read one run folder <results>/<dataset>/<launch>/<number>.

    Returns:
        row - settings and scores; a failed run has finished = False and no scores
        y, preds, days - observed and predicted cases, and their days (None for a failed run)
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
        return row, None, None, None

    with np.load(files[0], allow_pickle=True) as d:
        y, preds, days = np.ravel(d["y_raw"]), np.ravel(d["preds_raw"]), np.ravel(d["ts_raw"])
        row.update(score_run(y, preds, int(d["window/n_train"])), finished=True)
        for name in ("beta", "gamma", "omega"):
            # a fixed parameter (gamma in some Fulton runs) is not saved
            row[name] = float(d[f"model/{name}"][-1]) if f"model/{name}" in d.files else np.nan
    summary = run_dir / "run_summary.csv"
    if summary.exists():
        starts = pd.read_csv(summary).iloc[0]
        for name in ("beta", "gamma", "omega"):
            row[f"start_{name}"] = float(starts.get(f"start_{name}", np.nan))
    return row, y, preds, days


def load_runs(results: Path, out: Path) -> pd.DataFrame:
    """
    Read all runs and write them to two files, so everything after this works without the run folders.

    Returns:
        runs - one row per run, also saved as runs.csv. good_fit = training R^2 of at least GOOD_FIT
               (wastewater: GOOD_FIT_LOG, on the log scale);
               failed runs are kept, with good_fit = False

    Args:
        results - folder of one launch of waning_immunity_run.sh
        out - folder for runs.csv and curves.npz. curves.npz holds <dataset>/y (observed cases), <dataset>/days and
              <dataset>/preds (one line per run of that dataset, in the order of runs.csv, NaN = no value)
    """
    # runs are the numbered folders; the chunk_<n> folders next to them belong to the Slurm jobs
    run_dirs = sorted(p.parent for p in results.glob("*/*/*/hydra_config") if p.parent.name.isdigit())
    if not run_dirs:
        raise FileNotFoundError(f"no runs in {results}")
    # mostly waiting for the disk, so threads are enough
    with ThreadPoolExecutor(16) as pool:
        loaded = list(pool.map(load_one, run_dirs))

    runs = pd.DataFrame([row for row, *_ in loaded])
    wastewater = runs.dataset.str.startswith("fulton")
    runs["good_fit"] = np.where(wastewater, runs.train_r2_log >= GOOD_FIT_LOG, runs.train_r2 >= GOOD_FIT)  # NaN: False

    curves = {}
    for dataset, index in runs.groupby("dataset").indices.items():
        longest, days = max(((loaded[i][1], loaded[i][3]) for i in index if loaded[i][1] is not None),
                            key=lambda curve: len(curve[0]))
        preds = np.full((len(index), len(longest)), np.nan, dtype=np.float32)
        for line, i in enumerate(index):
            if loaded[i][2] is not None:
                preds[line, :len(loaded[i][2])] = loaded[i][2]
        curves[f"{dataset}/y"], curves[f"{dataset}/preds"] = longest, preds
        curves[f"{dataset}/days"] = days

    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    np.savez_compressed(out / "curves.npz", **curves)
    print(f"{len(runs)} runs, {(~runs.finished).sum()} failed, {runs.good_fit.sum()} good fits -> {out}")
    return runs


# ---------------------------------------------------------------- compare

def compare_pairs(runs: pd.DataFrame, waning_twin: str = "infection") -> pd.DataFrame:
    """
    Compare every start with waning to the same start without it.

    Only pairs where both runs fit the training window are scored. The difference is
    MAE ratio with waning - MAE ratio without, so negative = waning helps.

    Returns:
        comparisons - one row per dataset, model, corrected flow and cut-off:
            both_fit, only_with, only_without, neither - number of starts
            difference, difference_log - median over the pairs where both fit (log = log-scale MAE ratio)
            ratio_with, ratio_without - median MAE ratio over the same pairs (below 1 beats persistence)
            result - win, tie or loss for waning, or "too few fits"

    Args:
        runs - table from load_runs
        waning_twin - what models that correct waning are compared with, always without waning:
            "infection"  = same construction, network on infection. Changes two things at once: waning, and what the network corrects
            "pure_prior" = no network. Beta is constant on both sides, so only the waning differs. This is the one
                           used in waning_results.md

    Example:
        differences -0.10, -0.02, -0.08, -0.09, -0.07 -> median -0.08 -> win
    """
    keys = ["dataset", "model", "corrects", "cutoff", "start"]
    columns = keys + ["good_fit", "mae_ratio", "mae_ratio_log"]
    with_waning = runs.loc[runs.waning, columns]
    without = runs.loc[~runs.waning, columns]
    # models that correct waning don't exist without waning, so another model stands in
    if waning_twin == "infection":
        twin = without[without.corrects == "infection"].assign(corrects="waning")
    elif waning_twin == "pure_prior":
        no_network = without[without.model == "pure_prior"].assign(corrects="waning")
        models = with_waning.loc[with_waning.corrects == "waning", "model"].unique()
        twin = pd.concat([no_network.iloc[:0]] + [no_network.assign(model=model) for model in models])
    else:
        raise ValueError(f"unknown waning_twin: {waning_twin}")
    pairs = with_waning.merge(pd.concat([without, twin]), on=keys, suffixes=("_with", "_without"),
                              validate="one_to_one")
    assert len(pairs) == len(with_waning), "some starts have no partner without waning"

    rows = []
    for key, group in pairs.groupby(keys[:-1]):
        fit_with, fit_without = group.good_fit_with, group.good_fit_without
        both = group[fit_with & fit_without]
        difference = (both.mae_ratio_with - both.mae_ratio_without).median()
        if len(both) < MIN_PAIRS:
            result = "too few fits"
        elif difference < -MARGIN:
            result = "win"
        elif difference > MARGIN:
            result = "loss"
        else:
            result = "tie"
        rows.append(dict(zip(keys[:-1], key)) | {
            "both_fit": len(both),
            "only_with": (fit_with & ~fit_without).sum(),
            "only_without": (~fit_with & fit_without).sum(),
            "neither": (~fit_with & ~fit_without).sum(),
            "difference": difference,
            "difference_log": (both.mae_ratio_log_with - both.mae_ratio_log_without).median(),
            "ratio_with": both.mae_ratio_with.median(),
            "ratio_without": both.mae_ratio_without.median(),
            "result": result,
        })
    return pd.DataFrame(rows)


def apply_rule(runs: pd.DataFrame, comparisons: pd.DataFrame) -> str:
    """
    The decision rule of waning_experiment_design.md ("When to drop waning").

    Returns:
        report - one line per condition with its numbers, then the outcome

    Args:
        runs - table from load_runs (for the fit rates)
        comparisons - table from compare_pairs
    """
    def late(table):        # cut-offs 4 to 7
        return table[table.cutoff.isin(sorted(table.cutoff.unique())[3:])]

    def mark(met):
        return "yes" if met else "NO "

    case_data = comparisons[comparisons.dataset.isin(["covid", "ebola"])]
    valid = case_data[case_data.result != "too few fits"]
    if len(valid) < 35:
        return f"only {len(valid)} of {len(case_data)} comparisons are valid: no conclusion"
    wins = (valid.result == "win").sum()
    few_wins = wins <= 0.1 * len(valid)

    ebola = late(case_data[case_data.dataset == "ebola"])
    late_wins = (ebola.result == "win").groupby([ebola.model, ebola.corrects]).sum()
    not_consistent = late_wins.max() <= 2

    detects = late(comparisons[comparisons.dataset == "synthetic_waning"]).result == "win"
    can_detect = detects.sum() > len(detects) / 2

    control = comparisons[(comparisons.dataset == "synthetic_no_waning") & (comparisons.cutoff <= 280)]
    false_wins = (control.result == "win").sum()

    # models that exist with and without waning, all starts and cut-offs
    both_arms = runs[runs.corrects != "waning"]
    rates = both_arms.groupby(["dataset", "waning"]).good_fit.mean().unstack()
    gain = 100 * (rates[True] - rates[False])[["covid", "ebola"]]
    fits_alike = gain.max() < 10

    drop = few_wins and not_consistent and can_detect and fits_alike
    return "\n".join([
        f"{mark(few_wins)} 1. waning wins at most 10 % on COVID and ebola: {wins} of {len(valid)} valid "
        f"comparisons = {100 * wins / len(valid):.0f} %",
        f"{mark(not_consistent)} 2. no model wins at most of the late cut-offs on ebola: at best {late_wins.max()} of 4",
        f"{mark(can_detect)} 3. waning wins on the synthetic curve with waning, late: {detects.sum()} of {len(detects)}",
        f"{mark(fits_alike)} fit rate with waning less than 10 points higher: "
        f"COVID {gain['covid']:+.1f}, ebola {gain['ebola']:+.1f}",
        f"{mark(false_wins == 0)} control, waning doesn't win on the curve without waning (up to day 280): "
        f"{false_wins} of {len(control)} are wins",
        f"-> {'drop waning' if drop else 'the rule does not allow dropping waning'}",
    ])


def best_by_training(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Second view: the UDE with the best training fit, with waning against without.

    Returns:
        best - one row per dataset and cut-off: MAE ratio of both, and the difference (negative = waning helps)
    """
    udes = runs[runs.good_fit & (runs.model != "pure_prior")]
    # within one dataset and cut-off, the highest training R^2 is the lowest training loss (MSE)
    index = udes.groupby(["dataset", "cutoff", "waning"]).train_r2.idxmax()
    best = udes.loc[index].pivot(index=["dataset", "cutoff"], columns="waning", values="mae_ratio")
    best = best.reindex(columns=[False, True])      # NaN where one of the two has no good fit
    best.columns = ["ratio_without", "ratio_with"]
    return best.assign(difference=best.ratio_with - best.ratio_without).reset_index()


# ---------------------------------------------------------------- figures

def plot_scores(runs: pd.DataFrame, curves: dict[str, np.ndarray], save_path: Path) -> None:
    """
    Main figure: one column per dataset. Top row: the data. Below: MAE / persistence MAE against cut-off, with and
    without waning, for pure_prior, the network on infection and the network on waning (parameter_additive if it was
    run). A network on waning doesn't exist without waning, so pure_prior without waning stands in.

    Line = median, band = middle 50 %, over the starts that fit both with and without waning.

    Args:
        runs, curves - from load_runs
        save_path - PNG to write
    """
    # parameter_additive, or the UDE that was run instead of it
    udes = [model for model in runs.model.unique() if model != "pure_prior"]
    ude = "parameter_additive" if "parameter_additive" in udes else udes[0]
    # (model, what its network corrects, label)
    rows = [("pure_prior", "nothing", "pure_prior"),
            (ude, "infection", f"network corrects {corrected_quantity(ude, 'infection')}"),
            (ude, "waning", f"network corrects {corrected_quantity(ude, 'waning').split(' (')[0]}\n(blue: pure_prior)")]
    titles = {dataset: title for dataset, title in TITLES.items() if dataset in set(runs.dataset)}
    fig, axes = plt.subplots(1 + len(rows), len(titles), figsize=(1 + 3.5 * len(titles), 0.4 + 2.7 * (1 + len(rows))),
                             sharex="col", squeeze=False)
    for ax, (dataset, title) in zip(axes[0], titles.items()):
        y = curves[f"{dataset}/y"]
        ax.plot(curves.get(f"{dataset}/days", np.arange(len(y))), y, color="black", lw=1.2)
        for cutoff in sorted(runs[runs.dataset == dataset].cutoff.unique()):
            ax.axvline(cutoff, color="#999999", lw=0.8, ls=":")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10)
    axes[0, 0].set_ylabel(f"data\n{COUNTS.get(next(iter(titles)), 'new cases per day')}")

    for line, (model, corrects, network) in enumerate(rows, start=1):
        for ax, dataset in zip(axes[line], titles):
            of_dataset = runs[runs.dataset == dataset]
            table = of_dataset[(of_dataset.model == model) & (of_dataset.corrects == corrects)]
            if corrects == "waning":
                table = pd.concat([table, of_dataset[(of_dataset.model == "pure_prior") & ~of_dataset.waning]])
            both_fit = table.groupby(["cutoff", "start"]).good_fit.transform("all")
            for label, colour, style, waning in (("with waning immunity", WITH, "-", True),
                                                 ("without waning immunity", WITHOUT, "--", False)):
                group = table[both_fit & (table.waning == waning)].groupby("cutoff").mae_ratio
                ratio = group.quantile([0.25, 0.5, 0.75]).unstack()[group.size() >= MIN_PAIRS]
                ax.fill_between(ratio.index, ratio[0.25], ratio[0.75], color=colour, alpha=0.2, lw=0)
                ax.plot(ratio.index, ratio[0.5], color=colour, lw=2, ls=style, marker="o", ms=5, label=label)
            ax.axhline(1, color="#666666", lw=1, ls=":", label="persistence")
            ax.set_yscale("log")
            ax.set_xticks(sorted(table.cutoff.unique()))
            ax.tick_params(axis="x", labelsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        axes[line, 0].set_ylabel(f"{network}\nMAE / persistence MAE", linespacing=1.5)
    # all scores on one scale: the widest range of all panels
    low, high = np.array([ax.get_ylim() for ax in axes[1:].flat]).T
    for ax in axes[1:].flat:
        ax.set_ylim(low.min(), high.max())
        ax.tick_params(labelleft=ax in axes[:, 0])
    axes[1, 0].legend(frameon=False, fontsize=9, loc="upper right", handlelength=1.6, borderaxespad=0)
    fig.supxlabel("day (dots and dotted lines: training cut-offs)")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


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
                   with pure_prior without waning
        save_path - PNG to write
    """
    of_dataset = runs[runs.dataset == dataset].reset_index(drop=True)   # row = line in preds
    y, preds = curves[f"{dataset}/y"], curves[f"{dataset}/preds"]
    all_days = curves.get(f"{dataset}/days", np.arange(len(y)))     # older files have daily data and no days
    of_model = of_dataset[of_dataset.model == model]
    # models that correct waning don't exist without waning: pure_prior stands in
    twin = of_dataset[of_dataset.model == "pure_prior"] if corrects == "waning" else of_model[of_model.corrects == corrects]
    arms = [
        ("with waning immunity", WITH, "-", of_model[of_model.waning & (of_model.corrects == corrects)]),
        ("without waning immunity", WITHOUT, "--", twin[~twin.waning]),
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
            points = np.flatnonzero(~np.isnan(lines).all(axis=0))
            low, mid, high = np.percentile(lines[:, points], [25, 50, 75], axis=0)
            days = all_days[points]
            ax.fill_between(days, low, high, color=colour, alpha=0.25, lw=0)
            ax.plot(days, mid, color=colour, lw=2, ls=style)
        ax.plot(all_days[:end + 1], y[:end + 1], ".", color="black", ms=2.5, zorder=1)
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
    network = "" if corrects == "nothing" else f", network corrects {corrected_quantity(model, corrects)}"
    fig.suptitle(f"{TITLES[dataset]}: {model}{network}")
    fig.supxlabel("day")
    fig.supylabel(COUNTS.get(dataset, "new cases per day"))
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_forecasts(runs: pd.DataFrame, curves: dict[str, np.ndarray],
                   dataset: str, model: str, corrects: str, save_path: Path) -> None:
    """
    The forecasts from every cut-off on one time axis. Top panel: without waning, bottom panel: with waning.

    Line = median forecast of the good fits, dark band = middle 50 % of them, light band = middle 90 %. The bands
    show how much the starts disagree, they are not uncertainty intervals of the forecast. The training fits are
    not shown. Above each forecast: number of good fits.

    Args:
        runs, curves - from load_runs
        dataset, model - e.g. "ebola", "parameter_additive"
        corrects - "nothing" (pure_prior), "infection" or "waning". Models that correct waning are compared with pure_prior without waning
        save_path - PNG to write
    """
    of_dataset = runs[runs.dataset == dataset].reset_index(drop=True)   # row = line in preds
    y, preds = curves[f"{dataset}/y"], curves[f"{dataset}/preds"]
    days = curves.get(f"{dataset}/days", np.arange(len(y)))     # older files have daily data and no days
    network = "no network" if corrects == "nothing" else f"network corrects {corrected_quantity(model, corrects).split(' (')[0]}"
    of_model = of_dataset[(of_dataset.model == model) & (of_dataset.corrects == corrects)]
    wastewater = dataset.startswith("fulton")
    sir, sirs = ("SEIR", "SEIRS") if wastewater else ("SIR", "SIRS")
    if corrects == "waning":
        without = of_dataset[(of_dataset.model == "pure_prior") & ~of_dataset.waning]
        panels = [("without waning immunity: SIR, no network (pure_prior)", without)]
    else:
        panels = [(f"without waning immunity: {sir}, {network}", of_model[~of_model.waning])]
    panels.append((f"with waning immunity: {sirs}, {network}", of_model[of_model.waning]))
    cutoffs = sorted(of_model.cutoff.unique())
    top = 1.6 * y.max()     # from the data only: a forecast that explodes would flatten it

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, sharey=True)
    for ax, (title, arm) in zip(axes, panels):
        ax.plot(days, y, color="black", lw=1.6 if len(y) < 200 else 0.7, zorder=3)
        for cutoff, colour in zip(cutoffs, CUTOFF_COLOURS, strict=True):
            at_cutoff = arm[arm.cutoff == cutoff]
            lines = preds[at_cutoff.index[at_cutoff.good_fit]]
            ax.axvline(cutoff, color=colour, lw=1.2, ls=":")
            ax.annotate(f"{len(lines)} of {len(at_cutoff)} fit well", (cutoff, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, 3), textcoords="offset points", fontsize=9, color="#444444")
            if len(lines) == 0:
                continue
            window = np.flatnonzero((days > cutoff) & ~np.isnan(lines).all(axis=0))
            low90, low50, mid, high50, high90 = np.percentile(lines[:, window], [5, 25, 50, 75, 95], axis=0)
            ax.fill_between(days[window], low90, high90, color=colour, alpha=0.18, lw=0)
            ax.fill_between(days[window], low50, high50, color=colour, alpha=0.35, lw=0)
            ax.plot(days[window], mid, color=colour, lw=2.6, zorder=4)
        ax.set_ylim(0, top)
        ax.margins(x=0.01)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, pad=20)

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
    # the data end with the last forecast window; on Fulton, the 19 days start at the last sample before the cut-off
    horizon = 19 if wastewater else int(days[-1] - cutoffs[-1])
    fig.suptitle(f"{TITLES[dataset]}: {horizon}-day forecasts from each training cut-off, {model}")
    fig.supylabel(COUNTS.get(dataset, "new cases per day"))
    fig.text(0.99, 0.005, f"Fit well: training R² ≥ {f'{GOOD_FIT_LOG} on the log scale' if wastewater else GOOD_FIT}. y-axis capped at {top:,.0f}.",
             ha="right", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def make_figures(runs: pd.DataFrame, curves: dict[str, np.ndarray], out: Path, all_out: Path) -> None:
    """The figures of README.md and waning_results.md go to out, the trajectories of every model to all_out."""
    if RULE_DATASETS <= set(runs.dataset):
        plot_scores(runs, curves, out / "fig2_scores.png")
        plot_trajectories(runs, curves, "ebola", "pure_prior", "nothing", out / "fig3_trajectories_ebola.png")
        plot_trajectories(runs, curves, "synthetic_waning", "pure_prior", "nothing",
                          out / "fig4_trajectories_synthetic_waning.png")
        if "parameter_additive" in set(runs.model):
            plot_trajectories(runs, curves, "covid", "parameter_additive", "infection",
                              out / "fig7_trajectories_covid.png")
    if "influenza" in set(runs.dataset):
        plot_scores(runs, curves, out / "fig5_scores_influenza.png")
        plot_trajectories(runs, curves, "influenza", "pure_prior", "nothing",
                          out / "fig6_trajectories_influenza.png")

    combinations = runs[runs.waning][["dataset", "model", "corrects"]].drop_duplicates()
    for dataset, model, corrects in combinations.itertuples(index=False):
        name = f"trajectories_{dataset}_{model}" + ("" if corrects == "nothing" else f"_{corrects}")
        plot_trajectories(runs, curves, dataset, model, corrects, all_out / f"{name}.png")
    print(f"figures -> {out}, {len(combinations)} trajectories -> {all_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["load", "compare", "figures", "forecasts"])
    parser.add_argument("folder", type=Path, help="load: <results>; all others: folder with runs.csv")
    parser.add_argument("--out", type=Path, help="default: <results>/analysis for load, tables/ here for compare, figures/ here for figures, "
                             "figures/forecasts/ here for forecasts")
    args = parser.parse_args()

    if args.step == "load":
        load_runs(args.folder, args.out or args.folder / "analysis")
    elif args.step == "compare":
        runs = pd.read_csv(args.folder / "runs.csv")
        out = args.out or HERE / "tables"
        out.mkdir(parents=True, exist_ok=True)
        for waning_twin, name in (("infection", "comparisons"), ("pure_prior", "comparisons_vs_pure_prior")):
            comparisons = compare_pairs(runs, waning_twin)
            comparisons.round(3).to_csv(out / f"{name}.csv", index=False)
            print(f"\n=== models that correct waning against: {waning_twin}, without waning  ({name}.csv)")
            print(comparisons.groupby(["dataset", "corrects", "result"]).size().unstack(fill_value=0))
            # the rule needs the synthetic controls, which the UQ runs don't have
            if RULE_DATASETS <= set(runs.dataset):
                print(apply_rule(runs, comparisons))
        best = best_by_training(runs)
        best.round(3).to_csv(out / "best_by_training.csv", index=False)
        print("\n=== best-trained UDE with waning against best without  (best_by_training.csv)")
        print(best.round(3).to_string(index=False))
    else:
        runs = pd.read_csv(args.folder / "runs.csv")
        with np.load(args.folder / "curves.npz") as f:
            curves = dict(f)
        if args.step == "figures":
            make_figures(runs, curves, args.out or HERE / "figures", args.folder / "trajectories")
        else:
            out = args.out or HERE / "figures" / "forecasts"
            models = runs.loc[~runs.dataset.str.startswith("synthetic"), ["dataset", "model", "corrects"]].drop_duplicates()
            # the run of the third UDE repeats pure_prior: keep the figure of the main run
            if "parameter_additive" not in set(runs.model):
                models = models[models.model != "pure_prior"]
            for dataset, model, corrects in models.itertuples(index=False):
                name = f"{dataset}_{model}" + ("" if corrects == "nothing" else f"_{corrects}")
                plot_forecasts(runs, curves, dataset, model, corrects, out / f"{name}.png")
                print(out / f"{name}.png")
