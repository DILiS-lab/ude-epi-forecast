"""
Per-group learning rates experiment: collect both arms and plot them side by side.

    uv run python experiments/per_group_learning_rates/plot.py                 # latest stamp
    uv run python experiments/per_group_learning_rates/plot.py <stamp_dir>     # <stamp_dir>/{single,grouped}
    uv run python experiments/per_group_learning_rates/plot.py --single <sweep> --grouped <sweep> [--out <dir>]

Writes (to <out>, default this folder):
    results_single.csv, results_grouped.csv   one row per start: starts, fitted values, losses, group
    figures/fig1_final_loss.png       final training loss histogram per arm, by group
    figures/fig4_start_vs_fitted.png  starting vs fitted beta / gamma / sigma / E0 / I0, one row per arm
    figures/fig5_fits.png             data with predicted curves, the same starts in both arms

Groups (from the final training loss, same thresholds as experiments/multistart_usefulness):
    good    final loss < GOOD_MAX
    blowup  final loss > BLOWUP_MIN
    fail    everything else
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SWEEPS = REPO_ROOT / "multirun" / "per_group_learning_rates"
HERE = Path(__file__).resolve().parent

ARMS = ("single", "grouped")
ARM_LABELS = {"single": "one lr (1e-3 for all)",
              "grouped": "per-group lr (network 1e-3, kinetic + initial values 5e-2)"}
GOOD_MAX = 1e-2      # final training loss below this: good fit
BLOWUP_MIN = 1e3     # final training loss above this: blow-up
PARAMS = ("beta", "gamma", "sigma")
STARTS = PARAMS + ("E0", "I0")   # everything a start varies (E0, I0 in people)
COLORS = {"good": "#2a9d8f", "fail": "#e9c46a", "blowup": "#e76f51"}
ORDER = ("good", "fail", "blowup")
N_PER_GROUP = 15     # fig5: sample size per group (groups of the single arm)
SEED = 0


def latest_stamp() -> Path:
    """
    Returns:
        stamp_dir - the most recent multirun/per_group_learning_rates/<stamp>/ holding both arms
    """
    dirs = sorted(d for d in SWEEPS.iterdir() if all((d / a).is_dir() for a in ARMS))
    if not dirs:
        raise FileNotFoundError(f"no folder with {ARMS} in {SWEEPS}")
    return dirs[-1]


def load_runs(sweep: Path) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    """
    Returns:
        df     - one row per start (index row): s_<param> starts, fitted <param>, losses, group
        arrays - row -> time, data, prediction, number of training points

    Args:
        sweep - one arm's sweep folder (ode_init_*.csv and one numbered folder per start)
    """
    starts = pd.read_csv(next(sweep.glob("ode_init_*.csv"))).set_index("row")
    records, arrays = [], {}
    for row in starts.index:
        files = glob.glob(str(sweep / str(row) / "*_results.npz"))
        if not files:
            print(f"{sweep.name} row {row}: no results, skipped")
            continue
        z = np.load(files[0])
        loss = z["train/loss"]
        y_scale = float(z["y_scale"])   # z0 is stored in scaled model units; x y_scale -> people
        rec = {"row": row, "final_loss": loss[-1], "best_loss": loss.min(),
               "train_rel_rmse": float(z["train/rel_rmse"]),
               "forecast_rel_rmse": float(z["forecast/rel_rmse"]),
               "pred_max": float(np.max(z["preds_raw"]))}
        for p in PARAMS:
            rec[p] = z[f"model/{p}"][-1]
        # E0, I0 are drawn from start_dist with the run's seed and are not in the starts table;
        # the earliest recorded value is after the first optimizer step
        for name, key in (("E0", "model/z0_1"), ("I0", "model/z0_2")):
            rec[f"s_{name}"] = z[key][0] * y_scale
            rec[name] = z[key][-1] * y_scale
        records.append(rec)
        arrays[row] = {"t": z["ts_raw"], "y": z["y_raw"], "pred": z["preds_raw"],
                       "n_train": int(z["num_train"])}
    df = pd.DataFrame(records).set_index("row").join(starts[list(PARAMS)].add_prefix("s_"))
    df["group"] = np.where(df.final_loss < GOOD_MAX, "good",
                           np.where(df.final_loss > BLOWUP_MIN, "blowup", "fail"))
    return df, arrays


def median_change(df: pd.DataFrame, p: str) -> float:
    """
    Returns:
        change - median |fitted / start| change in percent, on the log scale (10^median|log10| - 1)
    """
    return 100 * (10 ** np.median(np.abs(np.log10(df[p] / df[f"s_{p}"]))) - 1)


def fig1_final_loss(dfs: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    """Histogram of log10 final training loss per arm, stacked by group, shared bins."""
    all_loss = np.log10(pd.concat([d.final_loss for d in dfs.values()]))
    bins = np.linspace(all_loss.min() - 0.1, all_loss.max() + 0.1, 60)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, arm in zip(axes, ARMS):
        df = dfs[arm]
        ax.hist([np.log10(df.final_loss[df.group == g]) for g in ORDER], bins=bins, stacked=True,
                color=[COLORS[g] for g in ORDER],
                label=[f"{g} ({(df.group == g).sum()})" for g in ORDER])
        ax.axvline(np.log10(GOOD_MAX), color="k", ls="--", lw=1, label=f"good below {GOOD_MAX:g}")
        ax.axvline(np.log10(BLOWUP_MIN), color="k", ls=":", lw=1, label=f"blow-up above {BLOWUP_MIN:g}")
        ax.set_xlabel("log10 final training loss (MSE, max-scaled)")
        ax.set_title(f"{ARM_LABELS[arm]}: {len(df)} starts", fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("number of starts")
    fig.suptitle("Final training loss")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_final_loss.png", dpi=150)
    plt.close(fig)


def fig4_start_vs_fitted(dfs: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    """Starting vs fitted beta / gamma / sigma / E0 / I0; one row per arm, shared axes per column."""
    fig, axes = plt.subplots(2, len(STARTS), figsize=(4.2 * len(STARTS), 8), sharex="col", sharey="col")
    for j, p in enumerate(STARTS):
        both = pd.concat([dfs[a][[f"s_{p}", p]] for a in ARMS])
        lo, hi = both.min().min(), both.max().max()
        for i, arm in enumerate(ARMS):
            ax, df = axes[i, j], dfs[arm]
            for g in ORDER:
                d = df[df.group == g]
                ax.scatter(d[f"s_{p}"], d[p], s=6, alpha=0.6, color=COLORS[g], label=g)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="fitted = start")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{p}: median change {median_change(df, p):.1f}%", fontsize=10)
            if i == 1:
                ax.set_xlabel(f"starting {p}")
            if j == 0:
                ax.set_ylabel(f"{ARM_LABELS[arm].split(' (')[0]}\nfitted value")
    axes[0, 0].legend(loc="upper left", markerscale=3, fontsize=8)
    fig.suptitle("Do the kinetic parameters and initial values move away from their starts?\n"
                 "top: " + ARM_LABELS["single"] + "   |   bottom: " + ARM_LABELS["grouped"])
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_start_vs_fitted.png", dpi=150)
    plt.close(fig)


def fig5_fits(dfs: dict[str, pd.DataFrame], arrays: dict[str, dict], fig_dir: Path) -> None:
    """
    Data with predicted curves, the same starts in both arms, each coloured by its group in that arm.
    Starts drawn: up to N_PER_GROUP per group of the single arm, plus every blow-up of the grouped arm.
    """
    rng = np.random.default_rng(SEED)
    common = dfs["single"].index.intersection(dfs["grouped"].index)
    ref = dfs["single"].loc[common]
    rows = []
    for g in ORDER:
        pool = ref.index[ref.group == g]
        rows += list(rng.choice(pool, min(N_PER_GROUP, len(pool)), replace=False))
    g2 = dfs["grouped"].loc[common]
    rows += [r for r in g2.index[g2.group == "blowup"] if r not in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey="col")
    for i, arm in enumerate(ARMS):
        df, arr = dfs[arm], arrays[arm]
        best = df.final_loss.idxmin()
        a0 = arr[best]
        t, y, split = a0["t"], a0["y"], a0["t"][a0["n_train"] - 1]
        drawn = df.loc[rows, "group"]
        for ax, scale in zip(axes[i], ("linear", "log")):
            for g in ("fail", "blowup", "good"):
                for r in drawn.index[drawn == g]:
                    ax.plot(t, np.clip(arr[r]["pred"], 1e-1, None), color=COLORS[g], lw=0.7, alpha=0.5)
                ax.plot([], [], color=COLORS[g], label=f"{g} ({(drawn == g).sum()} drawn, "
                                                        f"{(df.group == g).sum()} of {len(df)})")
            ax.plot(t, a0["pred"], color="k", lw=1.8, label=f"best run (start {best})")
            ax.plot(t, y, "o", ms=2.5, color="#264653", label="data")
            ax.axvline(split, color="k", ls=":", lw=1, label="end of training")
            ax.set_yscale(scale)
            if scale == "linear":
                ax.set_ylim(0, 1.6 * y.max())
                ax.set_ylabel(f"{ARM_LABELS[arm].split(' (')[0]}\nnew cases per day")
            else:
                ax.set_ylim(1e-1, None)
            ax.set_title(f"{ARM_LABELS[arm]} ({scale}{', clipped' if scale == 'linear' else ''})",
                         fontsize=10)
            if i == 1:
                ax.set_xlabel("day")
        axes[i, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Fits and forecasts of the same {len(rows)} starts in both arms "
                 f"(colour = group in that arm)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_fits.png", dpi=150)
    plt.close(fig)


def summary(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Returns:
        table - per arm: number of starts per group, success rate, median change per parameter
    """
    rows = []
    for arm in ARMS:
        df = dfs[arm]
        rec = {"arm": arm, "starts": len(df)}
        rec.update({g: int((df.group == g).sum()) for g in ORDER})
        rec["success"] = round(float((df.group == "good").mean()), 3)
        rec.update({f"change_{p}_%": round(median_change(df, p), 1) for p in STARTS})
        rows.append(rec)
    return pd.DataFrame(rows).set_index("arm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stamp", nargs="?", type=Path, help="folder holding single/ and grouped/")
    ap.add_argument("--single", type=Path, help="sweep folder of the single-lr arm")
    ap.add_argument("--grouped", type=Path, help="sweep folder of the per-group-lr arm")
    ap.add_argument("--out", type=Path, default=HERE, help="output folder (default: this folder)")
    args = ap.parse_args()

    if args.single or args.grouped:
        if not (args.single and args.grouped):
            ap.error("--single and --grouped go together")
        sweeps = {"single": args.single, "grouped": args.grouped}
    else:
        stamp = args.stamp or latest_stamp()
        sweeps = {a: stamp / a for a in ARMS}

    dfs, arrays = {}, {}
    for arm, sweep in sweeps.items():
        print(f"{arm}: {sweep}")
        dfs[arm], arrays[arm] = load_runs(sweep)

    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        dfs[arm].to_csv(args.out / f"results_{arm}.csv")
    fig1_final_loss(dfs, fig_dir)
    fig4_start_vs_fitted(dfs, fig_dir)
    fig5_fits(dfs, arrays, fig_dir)
    print(summary(dfs).T.to_string())


if __name__ == "__main__":
    main()
