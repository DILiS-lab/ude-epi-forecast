"""
log_mse experiment: compare the log_mse arm with the mse and log_normal arms of deep_ensembles,
start by start (same 1000 Latin hypercube starts, same seeds, same setup apart from the loss).

    uv run python experiments/log_mse/analyze.py                     # latest log_mse sweep
    uv run python experiments/log_mse/analyze.py <log_mse_sweep> --deep-ensembles <stamp_dir>

Question: the log_normal arm's starts succeed far more often (95 %) than the mse arm's (59 %).
With a single s, the log-normal NLL is a squared error on log y up to a shift (s^2/2) and a scale
(1/s^2), which Adam largely cancels. If log_mse alone reaches the same success rate, the gain comes
from fitting on the log scale, not from the likelihood.

Groups (same definition as deep_ensembles): train MSE of the mean in max-scaled units
    good    < --good-max (1e-2)    blowup  > --blowup-min (1e3)    fail  in between
    crash   no results: the run died during training; counts as not good

Writes (to --out, default this folder):
    results_log_mse.csv                one row per start: train MSE, forecast rel. RMSE, group, starting beta
    summary.csv                        one row per arm: groups, success rate, forecast error of good starts
    crosstab_vs_mse.csv, crosstab_vs_log_normal.csv   group of each start in log_mse vs the other arm
    figures/fig1_train_mse.png         train MSE histogram per arm, coloured by group
    figures/fig2_success_vs_beta.png   share of good starts per bin of starting beta, per arm
    figures/fig3_fits.png              data with every start's fit and forecast, per arm (by group)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "experiments" / "deep_ensembles"))
import analyze as de  # noqa: E402  (load_runs, assign_groups, COLORS, ORDER)

SWEEPS = REPO_ROOT / "multirun" / "log_mse"
DE_SWEEPS = REPO_ROOT / "multirun" / "deep_ensembles"
ARMS = ("mse", "log_mse", "log_normal")
ARM_LABELS = {"mse": "MSE", "log_mse": "MSE on log y (log_mse)", "log_normal": "log-normal NLL"}
LINE_ALPHA = {"good": 0.04, "fail": 0.04, "blowup": 0.4}
GROUPS = (*de.ORDER, "crash")   # crash: no results, the run died during training


def latest(folder: Path, need: tuple[str, ...] = ()) -> Path:
    """
    Returns:
        path - the most recent stamped sub-folder of folder (holding all of `need`, if given)
    """
    dirs = sorted(d for d in folder.iterdir() if d.is_dir() and all((d / n).is_dir() for n in need))
    if not dirs:
        raise FileNotFoundError(f"no sweep in {folder}")
    return dirs[-1]


def load_arm(sweep: Path, args) -> tuple[pd.DataFrame, dict]:
    """
    Returns:
        df, arrays - per-start table with group and starting beta; per-start time series
    """
    df, arrays = de.load_runs(sweep)
    df["group"] = de.assign_groups(df, args.good_max, args.blowup_min, None)
    starts = pd.read_csv(next(sweep.glob("ode_init_*.csv"))).set_index("row")
    # a start without results crashed during training (e.g. the ODE solver hit max_steps;
    # run_forecast.py catches the error, so Slurm still reports COMPLETED). It counts as its own
    # group, so every arm's shares are over all 1000 starts
    crashed = starts.index.difference(df.index)
    df = pd.concat([df, pd.DataFrame({"group": "crash"}, index=pd.Index(crashed, name=df.index.name))])
    df["s_beta"] = starts.loc[df.index, "beta"]
    return df.sort_index(), arrays


def summary(dfs: dict[str, pd.DataFrame], arrays: dict[str, dict]) -> pd.DataFrame:
    """
    Returns:
        table - per arm: groups, success rate, forecast rel. RMSE of the good starts,
                share of good starts forecasting a second wave
    """
    rows = []
    for arm, df in dfs.items():
        good = df.index[df.group == "good"]
        y = next(iter(arrays[arm].values()))["y"]
        n = next(iter(arrays[arm].values()))["n_train"]
        wave = np.mean([arrays[arm][r]["mean"][n:].max() > 2 * y.max() for r in good]) if len(good) else np.nan
        q = df.loc[good, "forecast_rel_rmse"].quantile([0.1, 0.5, 0.9])
        rows.append({"arm": arm, "starts": len(df),
                     **{g: int((df.group == g).sum()) for g in GROUPS},
                     "success": round(float((df.group == "good").mean()), 3),
                     "median_s_beta_good": round(float(df.loc[good, "s_beta"].median()), 3),
                     "median_s_beta_fail": round(float(df.loc[df.group == "fail", "s_beta"].median()), 3),
                     "forecast_rel_rmse_good_p10": round(float(q[0.1]), 3),
                     "forecast_rel_rmse_good_median": round(float(q[0.5]), 3),
                     "forecast_rel_rmse_good_p90": round(float(q[0.9]), 3),
                     "second_wave_share_good": round(float(wave), 3)})
    return pd.DataFrame(rows).set_index("arm")


def fig1_train_mse(dfs: dict[str, pd.DataFrame], args, fig_dir: Path) -> None:
    """Train MSE histogram per arm, stacked by group, shared bins and axes."""
    all_mse = np.log10(pd.concat([d.train_mse.dropna() for d in dfs.values()]).clip(lower=1e-12))
    bins = np.linspace(all_mse.min() - 0.1, all_mse.max() + 0.1, 60)
    fig, axes = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 4), sharex=True, sharey=True)
    for ax, (arm, df) in zip(axes, dfs.items()):
        ax.hist([np.log10(df.train_mse[df.group == g].clip(lower=1e-12)) for g in de.ORDER], bins=bins,
                stacked=True, color=[de.COLORS[g] for g in de.ORDER],
                label=[f"{g} ({(df.group == g).sum()})" for g in de.ORDER])
        if (df.group == "crash").any():
            ax.plot([], [], " ", label=f"crash, not shown ({(df.group == 'crash').sum()})")
        ax.axvline(np.log10(args.good_max), color="k", ls="--", lw=1)
        ax.axvline(np.log10(args.blowup_min), color="k", ls=":", lw=1)
        ax.set_title(ARM_LABELS[arm], fontsize=10)
        ax.set_xlabel("log10 train MSE of the mean (max-scaled)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("number of starts")
    fig.suptitle("Final training fit per start (same 1000 starts in every arm)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_train_mse.png", dpi=150)
    plt.close(fig)


def fig2_success_vs_beta(dfs: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    """Share of good starts per bin of starting beta (log bins), one line per arm."""
    all_b = pd.concat([d.s_beta for d in dfs.values()])
    edges = np.logspace(np.log10(all_b.min()), np.log10(all_b.max()), 13)
    mid = np.sqrt(edges[:-1] * edges[1:])
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, df in dfs.items():
        b = pd.cut(df.s_beta, edges, include_lowest=True)
        share = (df.group == "good").groupby(b, observed=False).mean()
        ax.plot(mid, share.values, marker="o", label=ARM_LABELS[arm])
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("starting beta")
    ax.set_ylabel("share of starts that end good")
    ax.set_title("Success rate by starting beta")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_success_vs_beta.png", dpi=150)
    plt.close(fig)


def fig3_fits(dfs: dict[str, pd.DataFrame], arrays: dict[str, dict], fig_dir: Path) -> None:
    """Data with every start's fit and forecast, coloured by its group in that arm (linear, clipped)."""
    fig, axes = plt.subplots(len(dfs), 1, figsize=(10, 3.2 * len(dfs)), sharex=True, sharey=True)
    for ax, (arm, df) in zip(axes, dfs.items()):
        a0 = next(iter(arrays[arm].values()))
        t, y = a0["t"], a0["y"]
        for g in ("fail", "blowup", "good"):
            for r in df.index[df.group == g]:
                ax.plot(t, arrays[arm][r]["mean"], color=de.COLORS[g], lw=0.5, alpha=LINE_ALPHA[g])
            ax.plot([], [], color=de.COLORS[g], label=f"{g} ({(df.group == g).sum()})")
        ax.plot(t, y, "o", ms=2.5, color="#264653", label="data")
        ax.axvline(t[a0["n_train"] - 1], color="k", ls=":", lw=1, label="end of training")
        ax.set_ylim(0, 1.6 * y.max())
        ax.set_title(f"{ARM_LABELS[arm]} (clipped to 1.6 x data max)", fontsize=10)
        ax.set_ylabel("new cases per day")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("day")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_fits.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", nargs="?", type=Path, help="the log_mse sweep folder (default: latest)")
    ap.add_argument("--deep-ensembles", type=Path, help="deep_ensembles stamp folder (default: latest "
                    "holding mse and log_normal)")
    ap.add_argument("--good-max", type=float, default=de.GOOD_MAX)
    ap.add_argument("--blowup-min", type=float, default=de.BLOWUP_MIN)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()

    sweeps = {"log_mse": args.sweep or latest(SWEEPS)}
    de_stamp = args.deep_ensembles or latest(DE_SWEEPS, need=("mse", "log_normal"))
    sweeps["mse"], sweeps["log_normal"] = de_stamp / "mse", de_stamp / "log_normal"
    for arm in ARMS:
        print(f"{arm}: {sweeps[arm]}")

    dfs, arrays = {}, {}
    for arm in ARMS:
        dfs[arm], arrays[arm] = load_arm(sweeps[arm], args)

    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    dfs["log_mse"].to_csv(args.out / "results_log_mse.csv")
    table = summary(dfs, arrays)
    table.to_csv(args.out / "summary.csv")
    for other in ("mse", "log_normal"):
        ct = pd.crosstab(dfs[other].group.rename(other), dfs["log_mse"].group.rename("log_mse"))
        ct.to_csv(args.out / f"crosstab_vs_{other}.csv")
        print(f"\n{other} (rows) vs log_mse (columns):\n{ct}")
    fig1_train_mse(dfs, args, fig_dir)
    fig2_success_vs_beta(dfs, fig_dir)
    fig3_fits(dfs, arrays, fig_dir)
    print("\n" + table.T.to_string())


if __name__ == "__main__":
    main()
