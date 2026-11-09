"""
Compare two multistart sweeps start by start (same starts table and seeds, different settings).

    uv run python experiments/multistart_usefulness/compare_runs.py <summary_a.csv> <summary_b.csv> \
        <label_a> <label_b> <out_png>

Inputs are the results_summary.csv files written by collect_and_plot.py. Prints a paired table
and writes one figure with four panels:
    a) final training loss, run A vs run B, per start
    b) P(best of N starts succeeds) vs N, both runs
    c) forecast relative RMSE, run A vs run B, per start
    d) how far each kinetic parameter / initial value moved during training, both runs
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_and_plot import COLORS, GOOD_MAX, N_MAX, STARTS, best_of_n  # noqa: E402

PAIR_COLORS = {"both good": COLORS["good"], "both fail": COLORS["fail"],
               "fail -> good": "#264653", "good -> fail": COLORS["blowup"]}


def paired(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """
    Returns:
        df - one row per start present in both: <col>_a, <col>_b, and the transition label
    """
    df = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    ga, gb = df.group_a == "good", df.group_b == "good"
    df["transition"] = np.select([ga & gb, ~ga & ~gb, ~ga & gb], ["both good", "both fail", "fail -> good"],
                                 "good -> fail")
    return df


def moved(df: pd.DataFrame, suffix: str) -> dict[str, float]:
    """
    Returns:
        median |log10(fitted / start)| per kinetic parameter / initial value
    """
    return {p: float(np.median(np.abs(np.log10(df[f"{p}{suffix}"] / df[f"s_{p}{suffix}"])))) for p in STARTS}


def main() -> None:
    path_a, path_b, label_a, label_b, out = sys.argv[1:6]
    a = pd.read_csv(path_a, index_col=0)
    b = pd.read_csv(path_b, index_col=0)
    df = paired(a, b)

    # the runs must start from the same values for a start-by-start comparison. Kinetic starts come
    # from the starts table (exact); the E0/I0 "start" is the value after the first training step
    # (the saved trace begins after it), so the two runs may differ by one step there (|log| < 0.1).
    for p in STARTS:
        if p in ("E0", "I0"):
            assert np.all(np.abs(np.log(df[f"s_{p}_b"] / df[f"s_{p}_a"])) < 0.1), f"starts differ in {p}"
        else:
            assert np.allclose(df[f"s_{p}_a"], df[f"s_{p}_b"], rtol=1e-4), f"starts differ in {p}"

    sa, sb = (df.group_a == "good").to_numpy(), (df.group_b == "good").to_numpy()
    print(f"paired starts: {len(df)}")
    print(df.transition.value_counts().to_string())
    for lab, col in ((label_a, "a"), (label_b, "b")):
        g = df[f"group_{col}"]
        print(f"{lab:>12s}: success {np.mean(g == 'good'):.3f}  fail {np.sum(g == 'fail')}  "
              f"blowup {np.sum(g == 'blowup')}  forecast relRMSE median {df[f'forecast_rel_rmse_{col}'].median():.3f}  "
              f"(<2: {np.mean(df[f'forecast_rel_rmse_{col}'] < 2):.3f})")
    both = df.transition == "both good"
    print(f"both good ({both.sum()}): train loss median {df.final_loss_a[both].median():.5f} -> "
          f"{df.final_loss_b[both].median():.5f}; forecast {df.forecast_rel_rmse_a[both].median():.3f} -> "
          f"{df.forecast_rel_rmse_b[both].median():.3f}")
    ma, mb = moved(df, "_a"), moved(df, "_b")
    print("moved, median |log10(fitted/start)|:", {p: (round(ma[p], 3), round(mb[p], 3)) for p in STARTS})

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    # a) final loss
    for t, c in PAIR_COLORS.items():
        d = df[df.transition == t]
        ax[0, 0].scatter(d.final_loss_a, d.final_loss_b, s=6, alpha=0.6, color=c, label=f"{t} ({len(d)})")
    lo, hi = df[["final_loss_a", "final_loss_b"]].min().min(), df[["final_loss_a", "final_loss_b"]].max().max()
    ax[0, 0].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[0, 0].axvline(GOOD_MAX, color="grey", lw=0.8, ls=":")
    ax[0, 0].axhline(GOOD_MAX, color="grey", lw=0.8, ls=":")
    ax[0, 0].set(xscale="log", yscale="log", xlabel=f"final training loss, {label_a}",
                 ylabel=f"final training loss, {label_b}", title="a) Final training loss per start")
    ax[0, 0].legend(fontsize=8, markerscale=3)
    # b) best of N
    for lab, s, c in ((label_a, sa, "grey"), (label_b, sb, COLORS["good"])):
        t = best_of_n(s, N_MAX)
        ax[0, 1].plot(t.N, t.resampled, "o-", ms=4, color=c, label=f"{lab} (p = {s.mean():.3f})")
    ax[0, 1].set(xlabel="number of starts N", ylabel="P(at least one start succeeds)",
                 title="b) Chance of reaching a good fit", ylim=(0.5, 1.02))
    ax[0, 1].legend(loc="lower right")
    # c) forecast
    for t, c in PAIR_COLORS.items():
        d = df[df.transition == t]
        ax[1, 0].scatter(d.forecast_rel_rmse_a, d.forecast_rel_rmse_b, s=6, alpha=0.6, color=c, label=t)
    lo, hi = df[["forecast_rel_rmse_a", "forecast_rel_rmse_b"]].min().min(), \
        df[["forecast_rel_rmse_a", "forecast_rel_rmse_b"]].max().max()
    ax[1, 0].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[1, 0].set(xscale="log", yscale="log", xlabel=f"forecast relative RMSE, {label_a}",
                 ylabel=f"forecast relative RMSE, {label_b}", title="c) Forecast error per start (days 31-99)")
    # d) movement
    x = np.arange(len(STARTS))
    ax[1, 1].bar(x - 0.2, [10 ** ma[p] for p in STARTS], 0.4, color="grey", label=label_a)
    ax[1, 1].bar(x + 0.2, [10 ** mb[p] for p in STARTS], 0.4, color=COLORS["good"], label=label_b)
    ax[1, 1].axhline(1, color="k", lw=0.8)
    ax[1, 1].set(xticks=x, xticklabels=STARTS, ylabel="median factor fitted / start (either direction)",
                 title="d) How far training moves each value")
    ax[1, 1].legend()
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
