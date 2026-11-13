"""
Deep ensembles experiment: select the ensemble members of each arm, build each arm's ensemble,
score its forecast and plot.

    uv run python experiments/deep_ensembles/analyze.py                  # latest stamp
    uv run python experiments/deep_ensembles/analyze.py <stamp_dir>      # <stamp_dir>/<arm>/
    uv run python experiments/deep_ensembles/analyze.py --good-max 1e-2 --blowup-min 1e3 --sigma-max 0.5

Member selection (per arm). Every start's mean prediction is scored by its training MSE in
max-scaled units, computed after training, so the groups compare across arms and with
multistart_usefulness / per_group_learning_rates (where it was the training loss itself):
    good    train MSE < --good-max  (and mean predicted sigma on the training window < --sigma-max)
    blowup  train MSE > --blowup-min
    fail    everything else
The thresholds are set after looking at figures/fig1_selection.png, in the gaps of the distribution.
The ensemble of an arm is ALL its good starts.

Ensemble (uniform mixture of the M members, Lakshminarayanan et al. 2017):
    mean      mu_c     = 1/M sum_i mu_i
    variance  sigma_c^2 = 1/M sum_i sigma_i^2              (aleatoric: the noise models)
                        + 1/M sum_i mu_i^2 - mu_c^2        (epistemic: spread of the members' means)
mu_i, sigma_i are each member's predictive mean and std (preds_raw, preds_std_raw; sigma_i = 0 for mse).

Scores on the forecast window (days after the end of training), from the mixture's quantiles,
which are read off samples: every member draws --samples values per day from its own distribution
(observation_models.sample_from_moments), and the pooled draws are the mixture.
    WIS   weighted interval score (Bracher et al. 2021): median + 11 central intervals,
          also split into interval width, under-prediction and over-prediction
    coverage of the central 50 % and 90 % intervals
    CRPS  continuous ranked probability score, E|X - y| - 1/2 E|X - X'|
Both are in cases per day, lower is better, averaged over the forecast days.

Writes (to --out, default this folder):
    results_<arm>.csv                 one row per start: losses, train MSE, mean sigma, group
    summary.csv                       one row per arm: groups, M, scores, variance split
    figures/fig1_selection.png        train MSE histogram per arm; train MSE vs mean sigma (noise arms)
    figures/fig2_intervals.png        mixture median, 50 % / 90 % intervals (from samples), ensemble mean mu_c
    figures/fig3_variance_split.png   aleatoric vs epistemic std over time
    figures/fig4_iqr_split.png        mixture 25-75 % band, split by the aleatoric / epistemic variance
                                      share: linear (formula on y) and log (formula on log(1 + y))
No mean +- 2 sigma band is drawn anywhere: the mixture is strongly skewed, so it is not an interval.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.models.model_utils.observation_models import sample_from_moments  # noqa: E402

SWEEPS = REPO_ROOT / "multirun" / "deep_ensembles"
HERE = Path(__file__).resolve().parent

ARMS = ("mse", "gaussian", "gaussian_hetero", "negative_binomial", "log_normal")
ARM_LABELS = {"mse": "MSE (no noise model)",
              "gaussian": "Gaussian, one sigma",
              "gaussian_hetero": "Gaussian, sigma(mean)",
              "negative_binomial": "negative binomial",
              "log_normal": "log-normal"}
GOOD_MAX = 1e-2      # train MSE (max-scaled) below this: good; same as the earlier experiments
BLOWUP_MIN = 1e3     # train MSE above this: blow-up
COLORS = {"good": "#2a9d8f", "fail": "#e9c46a", "blowup": "#e76f51"}
ORDER = ("good", "fail", "blowup")
# WIS: central intervals at these alphas (1 - alpha = coverage), plus the median (Bracher et al. 2021)
WIS_ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def latest_stamp() -> Path:
    """
    Returns:
        stamp_dir - the most recent multirun/deep_ensembles/<stamp>/ holding at least one arm
    """
    dirs = sorted(d for d in SWEEPS.iterdir() if any((d / a).is_dir() for a in ARMS))
    if not dirs:
        raise FileNotFoundError(f"no folder with any of {ARMS} in {SWEEPS}")
    return dirs[-1]


def load_runs(sweep: Path) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    """
    Returns:
        df     - one row per start (index row): final loss, train MSE (scaled), mean sigma on the
                 training window (scaled), forecast rel. RMSE, final noise parameters
        arrays - row -> t, y, mean, std (raw units), n_train, family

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
        y_scale = float(z["y_scale"]) if "y_scale" in z.files else 1.0
        n_train = int(z["num_train"])
        mean = z["preds_raw"]
        std = z["preds_std_raw"] if "preds_std_raw" in z.files else np.zeros_like(mean)
        family = str(z["noise_family"]) if "noise_family" in z.files else "none"
        rec = {"row": row,
               "final_loss": float(z["train/loss"][-1]),
               # training MSE of the mean in max-scaled units: what the earlier experiments' loss was
               "train_mse": float(z["train/mse"]) / y_scale ** 2,
               "mean_sigma": float(np.mean(std[:n_train])) / y_scale,
               "forecast_rel_rmse": float(z["forecast/rel_rmse"]),
               "pred_max": float(np.max(mean))}
        for key in z.files:
            if key.startswith("model/noise_"):
                rec[key.removeprefix("model/")] = float(z[key][-1])
        records.append(rec)
        arrays[row] = {"t": z["ts_raw"], "y": z["y_raw"], "mean": mean, "std": std,
                       "n_train": n_train, "family": family}
    return pd.DataFrame(records).set_index("row"), arrays


def assign_groups(df: pd.DataFrame, good_max: float, blowup_min: float,
                  sigma_max: float | None) -> pd.Series:
    """
    Returns:
        group - "good" / "fail" / "blowup" per start (see the module docstring)
    """
    good = df.train_mse < good_max
    if sigma_max is not None:
        good &= df.mean_sigma < sigma_max
    return pd.Series(np.where(good, "good", np.where(df.train_mse > blowup_min, "blowup", "fail")),
                     index=df.index)


def ensemble_moments(members: list[dict]) -> dict[str, np.ndarray]:
    """
    Mean and variance of the uniform mixture of the members.

    Returns:
        mean       - mu_c, shape (T,)
        aleatoric  - 1/M sum sigma_i^2
        epistemic  - 1/M sum mu_i^2 - mu_c^2 (computed as the variance of the means)
        total      - aleatoric + epistemic = sigma_c^2
    """
    mus = np.stack([m["mean"] for m in members]).astype(np.float64)
    sig = np.stack([m["std"] for m in members]).astype(np.float64)
    aleatoric = np.mean(sig ** 2, axis=0)
    epistemic = np.var(mus, axis=0)
    return {"mean": mus.mean(axis=0), "aleatoric": aleatoric, "epistemic": epistemic,
            "total": aleatoric + epistemic}


def mixture_samples(members: list[dict], n: int, seed: int = 0) -> np.ndarray:
    """
    Returns:
        samples - n draws per member from its own predictive distribution, pooled: (M * n, T)
    """
    rng = np.random.default_rng(seed)
    return np.concatenate([sample_from_moments(m["family"], rng, m["mean"], m["std"], n)
                           for m in members])


def wis_parts(samples: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """
    Weighted interval score per time point (Bracher et al. 2021), split into its three parts:
    width of the intervals (sharpness), and penalties for data above (under-prediction) or
    below (over-prediction) them. The median term |y - median| / 2 goes to under or over by sign.

    Returns:
        parts - {"width", "under", "over"}, each shape (T,); wis = their sum
    """
    k = len(WIS_ALPHAS) + 0.5
    median = np.quantile(samples, 0.5, axis=0)
    width = np.zeros_like(y, dtype=np.float64)
    under = 0.5 * np.abs(y - median) * (y > median)
    over = 0.5 * np.abs(y - median) * (y < median)
    for a in WIS_ALPHAS:
        lo = np.quantile(samples, a / 2, axis=0)
        hi = np.quantile(samples, 1 - a / 2, axis=0)
        width = width + (a / 2) * (hi - lo)
        under = under + (y - hi) * (y > hi)     # (a/2) * (2/a) * (y - hi)
        over = over + (lo - y) * (y < lo)
    return {"width": width / k, "under": under / k, "over": over / k}


def wis(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Returns:
        wis - weighted interval score per time point (Bracher et al. 2021), shape (T,)
    """
    return sum(wis_parts(samples, y).values())


def coverage(samples: np.ndarray, y: np.ndarray, level: float) -> float:
    """
    Returns:
        share - fraction of time points where y lies in the central `level` interval
    """
    lo = np.quantile(samples, (1 - level) / 2, axis=0)
    hi = np.quantile(samples, (1 + level) / 2, axis=0)
    return float(np.mean((y >= lo) & (y <= hi)))


def crps(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Returns:
        crps - sample CRPS per time point, E|X - y| - 1/2 E|X - X'|, shape (T,)
    """
    x = np.sort(samples, axis=0)
    n = x.shape[0]
    term1 = np.mean(np.abs(x - y), axis=0)
    weights = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    term2 = np.sum(weights * x, axis=0) / n ** 2      # = 1/2 E|X - X'|
    return term1 - term2


def fig1_selection(dfs: dict[str, pd.DataFrame], groups: dict[str, pd.Series], args, fig_dir: Path) -> None:
    """Top: train MSE histogram per arm. Bottom: train MSE vs mean sigma (noise arms)."""
    arms = list(dfs)
    fig, axes = plt.subplots(2, len(arms), figsize=(4.2 * len(arms), 8), squeeze=False)
    all_mse = np.log10(pd.concat([d.train_mse for d in dfs.values()]).clip(lower=1e-12))
    bins = np.linspace(all_mse.min() - 0.1, all_mse.max() + 0.1, 60)
    for j, arm in enumerate(arms):
        df, g = dfs[arm], groups[arm]
        ax = axes[0, j]
        ax.hist([np.log10(df.train_mse[g == k].clip(lower=1e-12)) for k in ORDER], bins=bins,
                stacked=True, color=[COLORS[k] for k in ORDER],
                label=[f"{k} ({(g == k).sum()})" for k in ORDER])
        ax.axvline(np.log10(args.good_max), color="k", ls="--", lw=1)
        ax.axvline(np.log10(args.blowup_min), color="k", ls=":", lw=1)
        ax.set_title(ARM_LABELS[arm], fontsize=10)
        ax.set_xlabel("log10 train MSE of the mean (max-scaled)")
        ax.legend(fontsize=8)
        ax = axes[1, j]
        if arm == "mse":
            ax.text(0.5, 0.5, "no noise model:\nsigma = 0", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        for k in ORDER:
            d = df[g == k]
            ax.scatter(d.train_mse, d.mean_sigma, s=6, alpha=0.6, color=COLORS[k], label=k)
        ax.axvline(args.good_max, color="k", ls="--", lw=1)
        if args.sigma_max is not None:
            ax.axhline(args.sigma_max, color="k", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("train MSE of the mean (max-scaled)")
        ax.set_ylabel("mean predicted sigma, training window (max-scaled)")
    axes[0, 0].set_ylabel("number of starts")
    fig.suptitle("Member selection: training fit of the mean, and the predicted noise level")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_selection.png", dpi=150)
    plt.close(fig)


def _axes_per_arm(n: int, title: str):
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n), sharex=True, squeeze=False)
    fig.suptitle(title)
    return fig, axes[:, 0]


def log_variance_split(samples: np.ndarray, M: int) -> dict[str, np.ndarray]:
    """
    The slide's variance split on log(1 + y) instead of y, from each member's own draws
    (samples as returned by mixture_samples: M blocks of n draws, member by member).

    Returns:
        aleatoric  - 1/M sum_i Var_i[log(1 + y)]
        epistemic  - variance over members of E_i[log(1 + y)]
        total      - aleatoric + epistemic
    """
    L = np.log1p(np.maximum(samples, 0.0)).reshape(M, -1, samples.shape[-1])
    aleatoric = L.var(axis=1).mean(axis=0)
    epistemic = L.mean(axis=1).var(axis=0)
    return {"aleatoric": aleatoric, "epistemic": epistemic, "total": aleatoric + epistemic}


def fig3_variance_split(ens: dict[str, dict], fig_dir: Path) -> None:
    """Aleatoric vs epistemic standard deviation over time, per arm."""
    fig, axes = _axes_per_arm(len(ens), "Variance split: aleatoric (noise model) vs epistemic (members)")
    for ax, (arm, e) in zip(axes, ens.items()):
        m = e["moments"]
        ax.plot(e["t"], np.sqrt(m["aleatoric"]), color="#fb8500", label="aleatoric std")
        ax.plot(e["t"], np.sqrt(m["epistemic"]), color="#219ebc", label="epistemic std")
        ax.plot(e["t"], np.sqrt(m["total"]), color="k", lw=1, ls="--", label="total sigma_c")
        ax.axvline(e["split"], color="k", ls=":", lw=1)
        ax.set_yscale("symlog", linthresh=1.0)   # symlog: the mse arm's aleatoric std is exactly 0
        ax.set_ylim(bottom=0)                    # standard deviations are never negative
        ax.set_title(f"{ARM_LABELS[arm]}: M = {e['M']}", fontsize=10)
        ax.set_ylabel("cases per day")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("day")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_variance_split.png", dpi=150)
    plt.close(fig)


def fig2_intervals(ens: dict[str, dict], fig_dir: Path) -> None:
    """
    Mixture median, central 50 % / 90 % intervals (from the pooled samples) and the ensemble
    mean mu_c, per arm. No mean +- 2 sigma band: the mixture is strongly skewed (a few members
    forecast a second wave), so a symmetric band around mu_c is not an interval of anything.
    """
    fig, axes = _axes_per_arm(len(ens), "Ensemble predictive intervals (mixture quantiles)")
    for ax, (arm, e) in zip(axes, ens.items()):
        q = np.quantile(e["samples"], [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        ax.fill_between(e["t"], q[0], q[4], color="#8ecae6", alpha=0.5, label="90 %")
        ax.fill_between(e["t"], q[1], q[3], color="#219ebc", alpha=0.6, label="50 %")
        ax.plot(e["t"], q[2], color="k", lw=1.5, label="median")
        ax.plot(e["t"], e["moments"]["mean"], color="#d62828", lw=1.2, ls="--",
                label="ensemble mean mu_c")
        ax.plot(e["t"], e["y"], "o", ms=2.5, color="#264653", label="data")
        ax.axvline(e["split"], color="k", ls=":", lw=1)
        ax.set_ylim(0, 1.6 * e["y"].max())
        ax.set_title(f"{ARM_LABELS[arm]}: M = {e['M']}", fontsize=10)
        ax.set_ylabel("new cases per day")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("day")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_intervals.png", dpi=150)
    plt.close(fig)


def fig4_iqr_split(ens: dict[str, dict], fig_dir: Path) -> None:
    """
    The mixture's central 50 % interval (25-75 %), split by the aleatoric / epistemic share of
    the variance at each day: an aleatoric band around the median, each half of the interval
    shrunk towards the median by the aleatoric share (keeps the skew), and the epistemic part
    as the rest of the interval around it, on both sides. Left: shares from the slide's formula on y.
    Right: the same formula on log(1 + y), less dominated by the few second-wave members (which
    lie outside the 25-75 % band but inflate the linear epistemic variance). Quantiles don't add
    like variances, so the cut is a visual share, not an interval of either part.
    """
    fig, axes = plt.subplots(len(ens), 2, figsize=(14, 3.2 * len(ens)), sharex=True, sharey="row",
                             squeeze=False)
    fig.suptitle("Ensemble 25-75 % interval, split by variance share "
                 "(aleatoric around the median, epistemic around that; dotted: end of training)")
    for i, (arm, e) in enumerate(ens.items()):
        q25, q50, q75 = np.quantile(e["samples"], [0.25, 0.5, 0.75], axis=0)
        for j, (m, scale) in enumerate([(e["moments"], "linear: shares from the formula on y"),
                                        (e["log_moments"], "log: shares from the formula on log(1 + y)")]):
            ax = axes[i, j]
            share = np.divide(m["aleatoric"], m["total"], out=np.zeros_like(m["total"]),
                              where=m["total"] > 0)
            lo, hi = q50 - share * (q50 - q25), q50 + share * (q75 - q50)
            ax.fill_between(e["t"], q25, q75, color="#219ebc", alpha=0.7, lw=0, label="epistemic share")
            ax.fill_between(e["t"], lo, hi, color="#fb8500", alpha=0.9, lw=0, label="aleatoric share")
            ax.plot(e["t"], q50, color="k", lw=1.2, label="median")
            ax.plot(e["t"], e["y"], "o", ms=2.5, color="#264653", label="data")
            ax.axvline(e["split"], color="k", ls=":", lw=1)
            ax.set_ylim(0, 1.6 * e["y"].max())
            ax.set_title(f"{ARM_LABELS[arm]}: M = {e['M']} | {scale}", fontsize=9)
            if j == 0:
                ax.set_ylabel("new cases per day")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("day")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_iqr_split.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stamp", nargs="?", type=Path, help="folder holding one sweep folder per arm")
    ap.add_argument("--good-max", type=float, default=GOOD_MAX, help="good: train MSE below this")
    ap.add_argument("--blowup-min", type=float, default=BLOWUP_MIN, help="blow-up: train MSE above this")
    ap.add_argument("--sigma-max", type=float, default=None,
                    help="good also needs mean sigma (training window, max-scaled) below this")
    ap.add_argument("--samples", type=int, default=200, help="draws per member for the quantiles")
    ap.add_argument("--out", type=Path, default=HERE, help="output folder (default: this folder)")
    args = ap.parse_args()

    stamp = args.stamp or latest_stamp()
    arms = [a for a in ARMS if (stamp / a).is_dir()]
    print(f"{stamp}: arms {arms}")

    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    dfs, groups, ens, rows = {}, {}, {}, []
    for arm in arms:
        df, arrays = load_runs(stamp / arm)
        g = assign_groups(df, args.good_max, args.blowup_min, args.sigma_max)
        df["group"] = g
        df.to_csv(args.out / f"results_{arm}.csv")
        dfs[arm], groups[arm] = df, g

        members = [arrays[r] for r in df.index[g == "good"]]
        rec = {"arm": arm, "starts": len(df), **{k: int((g == k).sum()) for k in ORDER},
               "M": len(members)}
        if members:
            first = members[0]
            n_train, t, y = first["n_train"], first["t"], first["y"].astype(np.float64)
            moments = ensemble_moments(members)
            samples = mixture_samples(members, args.samples)
            fc = slice(n_train, None)
            parts = wis_parts(samples[:, fc], y[fc])
            mus = np.stack([m["mean"] for m in members])
            rec.update({
                "forecast_wis": float(np.mean(sum(parts.values()))),
                "forecast_wis_width": float(np.mean(parts["width"])),
                "forecast_wis_under": float(np.mean(parts["under"])),
                "forecast_wis_over": float(np.mean(parts["over"])),
                "forecast_median_abs_err": float(np.mean(np.abs(
                    y[fc] - np.quantile(samples[:, fc], 0.5, axis=0)))),
                "forecast_coverage_50": coverage(samples[:, fc], y[fc], 0.5),
                "forecast_coverage_90": coverage(samples[:, fc], y[fc], 0.9),
                # members whose forecast exceeds twice the largest observation: a second wave
                "second_wave_share": float(np.mean(mus[:, fc].max(axis=1) > 2 * y.max())),
                "forecast_crps": float(np.mean(crps(samples[:, fc], y[fc]))),
                "forecast_rel_rmse_mu_c": float(np.sqrt(np.mean((moments["mean"][fc] - y[fc]) ** 2))
                                                / np.mean(y[fc])),
                # share of the forecast-window variance that is aleatoric
                "forecast_aleatoric_share": float(np.sum(moments["aleatoric"][fc])
                                                  / np.sum(moments["total"][fc])),
            })
            for col in df.columns:
                if col.startswith("noise_"):
                    rec[f"median_{col}"] = float(df.loc[g == "good", col].median())
            ens[arm] = {"t": t, "y": y, "split": t[n_train - 1], "M": len(members),
                        "moments": moments, "samples": samples,
                        "log_moments": log_variance_split(samples, len(members))}
        rows.append(rec)

    summary = pd.DataFrame(rows).set_index("arm")
    summary.to_csv(args.out / "summary.csv")
    fig1_selection(dfs, groups, args, fig_dir)
    if ens:
        fig2_intervals(ens, fig_dir)
        fig3_variance_split(ens, fig_dir)
        fig4_iqr_split(ens, fig_dir)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
