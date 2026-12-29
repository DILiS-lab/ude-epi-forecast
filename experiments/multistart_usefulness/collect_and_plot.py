"""
Collect the multistart usefulness runs and make the figures (README.md in this folder).

    uv run python experiments/multistart_usefulness/collect_and_plot.py              # latest sweep
    uv run python experiments/multistart_usefulness/collect_and_plot.py <sweep_dir>
    uv run python experiments/multistart_usefulness/collect_and_plot.py <sweep_dir> <out_dir>

Reads <sweep_dir>/ode_init_*.csv (the starts) and <sweep_dir>/<row>/*_results.npz (one per start).
Writes into <out_dir> (default: experiments/multistart_usefulness/):
    results_summary.csv                one row per start: starts, fitted values, losses, group
    figures/fig1_final_loss.png        distribution of final training losses, by group
    figures/fig2_best_of_n.png         P(best of N starts succeeds) vs N
    figures/fig3_start_vs_loss.png     starting beta / gamma / sigma / E0 / I0 vs final loss
    figures/fig4_start_vs_fitted.png   starting vs fitted beta / gamma / sigma / E0 / I0
    figures/fig5_fits.png              data with predicted curves (sample per group, best run)
    figures/fig6_beta_t.png            learned beta(t) = base + correction, good-fit runs

Groups (from the final training loss; the final losses fall in clusters with empty gaps between):
    good    final loss < GOOD_MAX
    blowup  final loss > BLOWUP_MIN
    fail    everything else
Success = group "good".
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SWEEPS = REPO_ROOT / "multirun" / "multistart_usefulness"
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"

GOOD_MAX = 1e-2      # final training loss below this: good fit (best is ~1.4e-3)
BLOWUP_MIN = 1e3     # final training loss above this: blow-up
PARAMS = ("beta", "gamma", "sigma")
STARTS = PARAMS + ("E0", "I0")   # everything a start varies (E0, I0 in people)
COLORS = {"good": "#2a9d8f", "fail": "#e9c46a", "blowup": "#e76f51"}
ORDER = ("good", "fail", "blowup")
N_MAX = 20           # largest N in the best-of-N curve
N_RESAMPLE = 5000    # resamples per N
SEED = 0


def latest_sweep() -> Path:
    """
    Returns:
        sweep_dir - the most recent folder in multirun/multistart_usefulness/ with a starts table
    """
    dirs = sorted(d for d in SWEEPS.iterdir() if list(d.glob("ode_init_*.csv")))
    if not dirs:
        raise FileNotFoundError(f"no sweep with a starts table in {SWEEPS}")
    return dirs[-1]


def load_runs(sweep: Path) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    """
    Returns:
        df     - one row per start (index row): s_<param> starts, fitted <param>, losses, metrics, group
        arrays - row -> trajectories needed for figures 5 and 6 (time, data, prediction, beta(t))

    Args:
        sweep - the sweep folder (ode_init_*.csv and one numbered folder per start)
    """
    starts = pd.read_csv(next(sweep.glob("ode_init_*.csv"))).set_index("row")
    records, arrays = [], {}
    for row in starts.index:
        files = glob.glob(str(sweep / str(row) / "*_results.npz"))
        if not files:
            print(f"row {row}: no results, skipped")
            continue
        z = np.load(files[0])
        loss = z["train/loss"]
        y_scale = float(z["y_scale"])   # z0 is stored in scaled model units; x y_scale -> people
        rec = {"row": row, "final_loss": loss[-1], "best_loss": loss.min(),
               "best_epoch": int(loss.argmin()),
               "train_rel_rmse": float(z["train/rel_rmse"]),
               "forecast_rel_rmse": float(z["forecast/rel_rmse"]),
               "pred_max": float(np.max(z["preds_raw"]))}
        for p in PARAMS:
            rec[p] = z[f"model/{p}"][-1]
        # initial values in people; the start is the first training step's value
        # (E0, I0 drawn from start_dist with the run's seed; not in the starts table)
        for name, key in (("E0", "model/z0_1"), ("I0", "model/z0_2")):
            rec[f"s_{name}"] = z[key][0] * y_scale
            rec[name] = z[key][-1] * y_scale
        records.append(rec)
        arrays[row] = {"t": z["ts_raw"], "y": z["y_raw"], "pred": z["preds_raw"],
                       "beta_t": (z["base_values_traj"] + z["correction_traj"])[:, 0],
                       "n_train": int(z["num_train"])}
    df = pd.DataFrame(records).set_index("row").join(starts.add_prefix("s_"))
    df["group"] = np.where(df.final_loss < GOOD_MAX, "good",
                           np.where(df.final_loss > BLOWUP_MIN, "blowup", "fail"))
    return df, arrays


def best_of_n(success: np.ndarray, n_max: int) -> pd.DataFrame:
    """
    P(at least one of N starts succeeds), resampled without replacement from the runs, and the
    independent-tries formula 1 - (1 - p)^N.

    Returns:
        table - columns N, resampled, formula
    """
    rng = np.random.default_rng(SEED)
    p = success.mean()
    rows = []
    for n in range(1, n_max + 1):
        hits = [success[rng.choice(len(success), n, replace=False)].any() for _ in range(N_RESAMPLE)]
        rows.append({"N": n, "resampled": np.mean(hits), "formula": 1 - (1 - p) ** n})
    return pd.DataFrame(rows)


def fig1_final_loss(df: pd.DataFrame) -> None:
    """Histogram of log10 final training loss, stacked by group."""
    bins = np.linspace(np.log10(df.final_loss.min()) - 0.1, np.log10(df.final_loss.max()) + 0.1, 60)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist([np.log10(df.final_loss[df.group == g]) for g in ORDER], bins=bins, stacked=True,
            color=[COLORS[g] for g in ORDER],
            label=[f"{g} ({(df.group == g).sum()})" for g in ORDER])
    ax.axvline(np.log10(GOOD_MAX), color="k", ls="--", lw=1, label=f"success threshold ({GOOD_MAX:g})")
    ax.set_xlabel("log10 final training loss (MSE, max-scaled)")
    ax.set_ylabel("number of starts")
    ax.set_title(f"Final training loss of {len(df)} starts")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_final_loss.png", dpi=150)
    plt.close(fig)


def fig2_best_of_n(table: pd.DataFrame, p: float) -> None:
    """P(best of N succeeds) vs N."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(table.N, table.resampled, "o", color=COLORS["good"], label="resampled from the runs")
    ax.plot(table.N, table.formula, "-", color="k", lw=1, label=f"1 - (1 - p)^N, p = {p:.3f}")
    ax.axhline(1, color="grey", lw=0.5)
    ax.set_xlabel("number of starts N")
    ax.set_ylabel("P(at least one start succeeds)")
    ax.set_xticks(table.N[::2] if len(table) > 10 else table.N)
    ax.set_ylim(min(0.5, p - 0.05), 1.02)
    ax.set_title("Multistart: chance of reaching a good fit")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_best_of_n.png", dpi=150)
    plt.close(fig)


def fig3_start_vs_loss(df: pd.DataFrame) -> None:
    """Starting beta / gamma / sigma / E0 / I0 vs final loss, with the success rate per bin."""
    fig, axes = plt.subplots(1, len(STARTS), figsize=(4.2 * len(STARTS), 4), sharey=True)
    for ax, p in zip(axes, STARTS):
        for g in ORDER:
            d = df[df.group == g]
            ax.scatter(d[f"s_{p}"], d.final_loss, s=6, alpha=0.6, color=COLORS[g], label=g)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"starting {p}" + (" (people)" if p in ("E0", "I0") else ""))
        ax.axhline(GOOD_MAX, color="k", ls="--", lw=1)
        # success rate in 10 log-spaced bins of the start
        edges = np.logspace(np.log10(df[f"s_{p}"].min()), np.log10(df[f"s_{p}"].max()), 11)
        mids = np.sqrt(edges[:-1] * edges[1:])
        rate = [(df[(df[f"s_{p}"] >= lo) & (df[f"s_{p}"] < hi)].group == "good").mean()
                for lo, hi in zip(edges[:-1], edges[1:])]
        twin = ax.twinx()
        twin.plot(mids, rate, "k-o", ms=3, lw=1)
        twin.set_ylim(-0.05, 1.05)
        if p == STARTS[-1]:
            twin.set_ylabel("success rate (line)")
        else:
            twin.set_yticklabels([])
    axes[0].set_ylabel("final training loss (points)")
    axes[1].legend(loc="center left", markerscale=3)
    fig.suptitle("Which start decides the outcome?")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_start_vs_loss.png", dpi=150)
    plt.close(fig)


def fig4_start_vs_fitted(df: pd.DataFrame) -> None:
    """Starting vs fitted beta / gamma / sigma / E0 / I0, with the identity line."""
    fig, axes = plt.subplots(1, len(STARTS), figsize=(4.2 * len(STARTS), 4))
    for ax, p in zip(axes, STARTS):
        for g in ORDER:
            d = df[df.group == g]
            ax.scatter(d[f"s_{p}"], d[p], s=6, alpha=0.6, color=COLORS[g], label=g)
        lo = min(df[f"s_{p}"].min(), df[p].min())
        hi = max(df[f"s_{p}"].max(), df[p].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="fitted = start")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"starting {p}")
        ax.set_ylabel(f"fitted {p}")
        med = np.median(np.abs(np.log10(df[p] / df[f"s_{p}"])))
        ax.set_title(f"{p}: median change {100 * (10 ** med - 1):.1f}%")
    axes[0].legend(loc="upper left", markerscale=3)
    fig.suptitle("Do the kinetic parameters and initial values move during training?")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_start_vs_fitted.png", dpi=150)
    plt.close(fig)


def fig5_fits(df: pd.DataFrame, arrays: dict, n_per_group: int = 15) -> None:
    """Data with predicted curves: a sample per group plus the best run; linear and log scale."""
    rng = np.random.default_rng(SEED)
    best = df.final_loss.idxmin()
    a0 = arrays[best]
    t, y, split = a0["t"], a0["y"], a0["t"][a0["n_train"] - 1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, scale in zip(axes, ("linear", "log")):
        for g in ("fail", "blowup", "good"):
            rows = df.index[df.group == g]
            for r in rng.choice(rows, min(n_per_group, len(rows)), replace=False):
                ax.plot(t, np.clip(arrays[r]["pred"], 1e-1, None), color=COLORS[g], lw=0.7, alpha=0.5)
            ax.plot([], [], color=COLORS[g], label=f"{g} (sample of {min(n_per_group, len(rows))})")
        ax.plot(t, a0["pred"], color="k", lw=1.8, label=f"best run (start {best})")
        ax.plot(t, y, "o", ms=2.5, color="#264653", label="data")
        ax.axvline(split, color="k", ls=":", lw=1, label="end of training (day 30)")
        ax.set_yscale(scale)
        ax.set_xlabel("day")
        ax.set_ylabel("new cases per day")
        if scale == "linear":
            ax.set_ylim(0, 1.6 * y.max())
            ax.set_title("Fits and forecasts (linear, clipped)")
        else:
            ax.set_ylim(1e-1, None)
            ax.set_title("Fits and forecasts (log)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_fits.png", dpi=150)
    plt.close(fig)


def fig6_beta_t(df: pd.DataFrame, arrays: dict) -> None:
    """Learned beta(t) = base + correction for every good run, the median, and the best run."""
    good = df.index[df.group == "good"]
    t = arrays[good[0]]["t"]
    split = t[arrays[good[0]]["n_train"] - 1]
    curves = np.stack([arrays[r]["beta_t"] for r in good])
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in curves:
        ax.plot(t, c, color=COLORS["good"], lw=0.4, alpha=0.15)
    ax.plot(t, np.median(curves, axis=0), color="k", lw=1.8, label=f"median of {len(good)} good runs")
    best = df.final_loss.idxmin()
    ax.plot(t, arrays[best]["beta_t"], color="#e76f51", lw=1.5, label=f"best run (start {best})")
    ax.axvline(split, color="k", ls=":", lw=1, label="end of training (day 30)")
    ax.set_yscale("log")
    ax.set_xlabel("day")
    ax.set_ylabel("beta(t) = base + correction (1/day)")
    ax.set_title("Learned transmission rate, good fits")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_beta_t.png", dpi=150)
    plt.close(fig)


def main() -> None:
    global OUT, FIG
    sweep = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_sweep()
    if len(sys.argv) > 2:
        OUT = Path(sys.argv[2]).resolve()
        FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    df, arrays = load_runs(sweep)
    df.to_csv(OUT / "results_summary.csv")

    success = (df.group == "good").to_numpy()
    p = success.mean()
    table = best_of_n(success, N_MAX)

    fig1_final_loss(df)
    fig2_best_of_n(table, p)
    fig3_start_vs_loss(df)
    fig4_start_vs_fitted(df)
    fig5_fits(df, arrays)
    fig6_beta_t(df, arrays)

    print(f"sweep: {sweep}  ({len(df)} starts)")
    print(df.group.value_counts().reindex(ORDER).to_string())
    print(f"single-start success rate p = {p:.3f}")
    print(table.round(4).head(10).to_string(index=False))
    print(f"figures: {FIG}")


if __name__ == "__main__":
    main()
