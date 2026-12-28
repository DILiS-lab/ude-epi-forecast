"""
Baselines experiment: build each arm's ensemble, score its forecast against persistence and the
UDE, and plot.

    uv run python experiments/baselines/analyze.py                  # latest stamp
    uv run python experiments/baselines/analyze.py <stamp_dir>      # <stamp_dir>/<arm>/

Members. Every member's mean prediction is scored by its training MSE in max-scaled units
(train/mse / y_scale^2), as in the deep-ensembles experiment. Two member sets per arm:
    selected  train MSE < --good-max (1e-2, the deep-ensembles rule)
    all       every member
For the LSTM arms both sets are the same (their training MSE is one step ahead, about 0, so the
rule keeps every member); for the UDE they differ (failed and blown-up starts).

Ensemble (uniform mixture of the M members, Lakshminarayanan et al. 2017), read off samples: every
member draws --samples values per day from its own observation model (the model's sample(),
src/models/model_utils/observation_models.py, rebuilt from the member's final noise parameter);
a member without one (lstm_mse) is a point mass at its prediction. The pooled draws are the
mixture. Persistence is one point forecast.

Scores on the forecast window (days 31-99, lead time 1-69), in cases per day, lower is better:
    MAE, rel. RMSE  of the ensemble mean (rel. RMSE = RMSE / mean of the data, as the pipeline's
                    forecast/rel_rmse, src/utils/post_run_analysis.py)
    WIS             weighted interval score (Bracher et al. 2021): median + 11 central intervals
    CRPS            E|X - y| - 1/2 E|X - X'|
    coverage        of the central 50 % and 90 % intervals
MAE and WIS are also given per lead time.

Writes (to --out, default this folder):
    results_<arm>.csv                 one row per member: train MSE, forecast rel. RMSE, selected
    summary.csv                       one row per ensemble (arm, member set): M and the scores
    horizon.csv                       MAE and WIS per ensemble and lead time
    figures/fig1_members.png          every member's forecast per arm, ensemble mean, data
    figures/fig2_intervals.png        mixture median, 50 % / 90 % intervals, ensemble mean
    figures/fig3_scores.png           the scores per ensemble
    figures/fig4_member_errors.png    each member's forecast rel. RMSE per arm
    figures/fig5_horizon.png          MAE and WIS by lead time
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
import equinox as eqx
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.data.data_scalings import IdentityScaler  # noqa: E402
from src.models.model_utils.observation_models import (  # noqa: E402
    LogNormalNoise, NegativeBinomialNoise, SIGMA_FLOOR, inverse_softplus)

SWEEPS = REPO_ROOT / "multirun" / "baselines"
HERE = Path(__file__).resolve().parent

ARMS = ("persistence", "lstm_mse", "lstm_negative_binomial", "lstm_log_normal", "ude_log_normal")
ARM_LABELS = {"persistence": "persistence",
              "lstm_mse": "LSTM, MSE",
              "lstm_negative_binomial": "LSTM, negative binomial",
              "lstm_log_normal": "LSTM, log-normal",
              "ude_log_normal": "UDE, log-normal"}
ARM_COLORS = {"persistence": "#6c757d", "lstm_mse": "#e9c46a", "lstm_negative_binomial": "#f4a261",
              "lstm_log_normal": "#e76f51", "ude_log_normal": "#2a9d8f"}
GOOD_MAX = 1e-2      # train MSE (max-scaled) below this: selected (the deep-ensembles rule)
SAMPLES = 100        # draws per member and day
# WIS: central intervals at these alphas (1 - alpha = coverage), plus the median (Bracher et al. 2021)
WIS_ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


#--------------------------------------------------------------#
# loading
#--------------------------------------------------------------#

def latest_stamp() -> Path:
    """
    Returns:
        stamp_dir - the most recent multirun/baselines/<stamp>/ holding at least one arm
    """
    dirs = sorted(d for d in SWEEPS.iterdir() if any((d / a).is_dir() for a in ARMS))
    if not dirs:
        raise FileNotFoundError(f"no folder with any of {ARMS} in {SWEEPS}")
    return dirs[-1]


def noise_model(family: str, z: np.lib.npyio.NpzFile):
    """
    Returns:
        noise - the member's observation model with its final trained parameter, or None
                (point prediction)

    Args:
        family - noise_family saved by the run
        z      - the run's results npz (model/noise_<name> per epoch; the last is the trained value)
    """
    if family == "none":
        return None
    if family == "log_normal":
        s = float(z["model/noise_s"][-1])
        return eqx.tree_at(lambda n: n.s_raw, LogNormalNoise(s_init=1.0),
                           jnp.asarray(inverse_softplus(s - SIGMA_FLOOR), dtype=jnp.float32))
    if family == "negative_binomial":
        phi = float(z["model/noise_phi"][-1])
        return eqx.tree_at(lambda n: n.phi_raw, NegativeBinomialNoise(phi_init=1.0),
                           jnp.asarray(inverse_softplus(phi - SIGMA_FLOOR), dtype=jnp.float32))
    raise ValueError(f"no sampler for noise family {family}")


def load_arm(sweep: Path) -> tuple[pd.DataFrame, list[dict]]:
    """
    Returns:
        df      - one row per member (index row): train MSE (max-scaled), forecast rel. RMSE,
                  final noise parameter
        members - per member: t, y, mean (raw units), n_train, noise (observation model or None)

    Args:
        sweep - one arm's sweep folder (one numbered folder per member)
    """
    records, members = [], []
    rows = sorted(int(p.name) for p in sweep.iterdir() if p.is_dir() and p.name.isdigit())
    for row in rows:
        files = glob.glob(str(sweep / str(row) / "*_results.npz"))
        if not files:
            print(f"{sweep.name} row {row}: no results, skipped")
            continue
        z = np.load(files[0])
        y_scale = float(z["y_scale"]) if "y_scale" in z.files else 1.0
        family = str(z["noise_family"]) if "noise_family" in z.files else "none"
        rec = {"row": row,
               "train_mse": float(z["train/mse"]) / y_scale ** 2,
               "forecast_rel_rmse": float(z["forecast/rel_rmse"]),
               "final_loss": float(z["train/loss"][-1])}
        for key in z.files:
            if key.startswith("model/noise_"):
                rec[key.removeprefix("model/")] = float(z[key][-1])
        records.append(rec)
        members.append({"row": row, "t": z["ts_raw"], "y": z["y_raw"], "mean": z["preds_raw"],
                        "n_train": int(z["num_train"]), "noise": noise_model(family, z)})
    return pd.DataFrame(records).set_index("row"), members


#--------------------------------------------------------------#
# ensemble and scores
#--------------------------------------------------------------#

def mixture_samples(members: list[dict], n: int, seed: int = 0) -> np.ndarray:
    """
    Returns:
        samples - (M * n, T): n draws per member from its observation model, pooled; a member
                  without one contributes its prediction n times (a point mass)
    """
    rng = np.random.default_rng(seed)
    ident = IdentityScaler()
    draws = []
    for m in members:
        if m["noise"] is None:
            draws.append(np.repeat(m["mean"][None, :], n, axis=0))
        else:
            draws.append(m["noise"].sample(rng, m["mean"], ident, n))
    return np.concatenate(draws, axis=0)


def wis(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Returns:
        wis - weighted interval score per time point (Bracher et al. 2021), from sample quantiles

    Args:
        samples - (S, T) draws of the forecast distribution
        y       - (T,) observations
    """
    median = np.quantile(samples, 0.5, axis=0)
    total = 0.5 * np.abs(y - median)
    for alpha in WIS_ALPHAS:
        lo = np.quantile(samples, alpha / 2, axis=0)
        hi = np.quantile(samples, 1 - alpha / 2, axis=0)
        interval = (hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)
        total = total + alpha / 2 * interval
    return total / (len(WIS_ALPHAS) + 0.5)


def crps(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Returns:
        crps - E|X - y| - 1/2 E|X - X'| per time point, from samples (sorted-sample formula for
               the second term, so it is O(S log S), not O(S^2))
    """
    s = np.sort(samples, axis=0)
    n = s.shape[0]
    term1 = np.mean(np.abs(s - y[None, :]), axis=0)
    weights = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    term2 = np.sum(weights * s, axis=0) / n ** 2          # = 1/2 E|X - X'|
    return term1 - term2


def coverage(samples: np.ndarray, y: np.ndarray, level: float) -> float:
    """
    Returns:
        coverage - fraction of time points where y lies in the central `level` interval
    """
    lo = np.quantile(samples, (1 - level) / 2, axis=0)
    hi = np.quantile(samples, 1 - (1 - level) / 2, axis=0)
    return float(np.mean((y >= lo) & (y <= hi)))


def build_ensemble(members: list[dict], n_samples: int) -> dict:
    """
    Returns:
        ens - t, y, mean (ensemble mean), quantiles and per-day scores on the forecast window,
              and the summary scores
    """
    t, y, n_train = members[0]["t"], members[0]["y"], members[0]["n_train"]
    means = np.stack([m["mean"] for m in members])
    samples = mixture_samples(members, n_samples)
    fc = slice(n_train, None)
    y_fc, mean_fc, samples_fc = y[fc], means.mean(axis=0)[fc], samples[:, fc]

    q = {p: np.quantile(samples, p, axis=0) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}
    abs_err = np.abs(mean_fc - y_fc)
    wis_t = wis(samples_fc, y_fc)
    return {
        "t": t, "y": y, "n_train": n_train, "means": means, "mean": means.mean(axis=0), "q": q,
        "lead": t[fc] - t[n_train - 1], "abs_err": abs_err, "wis_t": wis_t,
        "scores": {
            "M": len(members),
            "mae": float(np.mean(abs_err)),
            "rel_rmse": float(np.sqrt(np.mean((mean_fc - y_fc) ** 2)) / np.mean(y_fc)),
            "wis": float(np.mean(wis_t)),
            "crps": float(np.mean(crps(samples_fc, y_fc))),
            "coverage_50": coverage(samples_fc, y_fc, 0.5),
            "coverage_90": coverage(samples_fc, y_fc, 0.9),
        },
    }


#--------------------------------------------------------------#
# figures
#--------------------------------------------------------------#

def _ylim(ax, y: np.ndarray) -> None:
    # blow-ups (UDE starts at 1e7 cases) would flatten everything: cap at 2x the data
    ax.set_ylim(0, 2.0 * float(np.max(y)))


def _data(ax, ens: dict) -> None:
    ax.plot(ens["t"], ens["y"], "k.", ms=3, label="data", zorder=5)
    ax.axvline(ens["t"][ens["n_train"] - 1], color="k", ls="--", lw=1)


def fig1_members(arms: dict, selected: dict, persistence: dict, fig_dir: Path) -> None:
    names = [a for a in ARMS if a != "persistence" and a in arms]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, arm in zip(axes, names):
        ens = arms[arm]["all"]
        keep = selected[arm].to_numpy()
        for mean, ok in zip(ens["means"], keep):
            ax.plot(ens["t"], mean, color=ARM_COLORS[arm] if ok else "#9b2226",
                    alpha=0.03 if ok else 0.4, lw=0.6)
        ax.plot(ens["t"], arms[arm]["selected"]["mean"], color="k", lw=1.6, label="ensemble mean (selected)")
        ax.plot(persistence["t"], persistence["mean"], color=ARM_COLORS["persistence"], lw=1.4,
                ls=":", label="persistence")
        _data(ax, ens)
        n_out = int((~keep).sum())
        ax.set_title(f"{ARM_LABELS[arm]}\n{len(keep)} members"
                     + (f", {n_out} not selected (red)" if n_out else ""), fontsize=9)
        ax.set_xlabel("day")
        _ylim(ax, ens["y"])
    axes[0].set_ylabel("new cases")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Every member's mean prediction (training days 0-30, forecast 31-99)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_members.png", dpi=150)
    plt.close(fig)


def _ensembles(arms: dict) -> list[tuple[str, str, dict]]:
    """(arm, member set, ensemble) in plotting order; the 'all' set only where it differs."""
    out = []
    for arm in ARMS:
        if arm not in arms:
            continue
        out.append((arm, "selected", arms[arm]["selected"]))
        if arms[arm]["all"]["scores"]["M"] != arms[arm]["selected"]["scores"]["M"]:
            out.append((arm, "all", arms[arm]["all"]))
    return out


def _label(arm: str, member_set: str, ens: dict) -> str:
    if arm == "persistence":
        return "persistence"
    return f"{ARM_LABELS[arm]} ({member_set}, M={ens['scores']['M']})"


def fig2_intervals(arms: dict, persistence: dict, fig_dir: Path) -> None:
    ensembles = [e for e in _ensembles(arms) if e[0] != "persistence"]
    ncol = 3
    nrow = int(np.ceil(len(ensembles) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.5 * nrow), sharey=True, squeeze=False)
    for ax, (arm, member_set, ens) in zip(axes.flat, ensembles):
        c = ARM_COLORS[arm]
        ax.fill_between(ens["t"], ens["q"][0.05], ens["q"][0.95], color=c, alpha=0.25, lw=0, label="90 %")
        ax.fill_between(ens["t"], ens["q"][0.25], ens["q"][0.75], color=c, alpha=0.5, lw=0, label="50 %")
        ax.plot(ens["t"], ens["q"][0.5], color=c, lw=1.4, label="median")
        ax.plot(ens["t"], ens["mean"], color="k", lw=1, ls="--", label="mean")
        ax.plot(persistence["t"], persistence["mean"], color=ARM_COLORS["persistence"], lw=1.2,
                ls=":", label="persistence")
        _data(ax, ens)
        s = ens["scores"]
        ax.set_title(f"{_label(arm, member_set, ens)}\nWIS {s['wis']:.0f}, cov. 50/90 % "
                     f"{s['coverage_50']:.2f}/{s['coverage_90']:.2f}", fontsize=9)
        ax.set_xlabel("day")
        _ylim(ax, ens["y"])
    for ax in axes.flat[len(ensembles):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("new cases")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Ensemble forecast: mixture median and central intervals")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_intervals.png", dpi=150)
    plt.close(fig)


def fig3_scores(summary: pd.DataFrame, fig_dir: Path) -> None:
    panels = [("wis", "WIS (cases/day)"), ("crps", "CRPS (cases/day)"), ("mae", "MAE of the mean (cases/day)"),
              ("rel_rmse", "rel. RMSE of the mean"), ("coverage_50", "coverage 50 %"),
              ("coverage_90", "coverage 90 %")]
    labels = [f"{ARM_LABELS[a]}" + ("" if a == "persistence" else f" ({s})")
              for a, s in zip(summary["arm"], summary["members"])]
    colors = [ARM_COLORS[a] for a in summary["arm"]]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    yy = np.arange(len(summary))[::-1]
    for ax, (col, title) in zip(axes.flat, panels):
        ax.barh(yy, summary[col], color=colors)
        for yi, v in zip(yy, summary[col]):
            ax.text(v, yi, f" {v:.2f}" if v < 10 else f" {v:.0f}", va="center", fontsize=7)
        if col.startswith("coverage"):
            ax.axvline(float(col.split("_")[1]) / 100, color="k", ls="--", lw=1)
            ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=10)
    axes[0, 0].set_yticks(yy, labels, fontsize=8)
    axes[1, 0].set_yticks(yy, labels, fontsize=8)
    fig.suptitle("Forecast scores, days 31-99 (lower is better; coverage: closer to the dashed line)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_scores.png", dpi=150)
    plt.close(fig)


def fig4_member_errors(dfs: dict, selected: dict, persistence_rel_rmse: float, fig_dir: Path) -> None:
    names = [a for a in ARMS if a != "persistence" and a in dfs]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.logspace(np.log10(0.2), np.log10(50), 60)
    for arm in names:
        err = dfs[arm]["forecast_rel_rmse"].clip(upper=bins[-1])
        ax.hist(err[selected[arm]], bins=bins, histtype="step", lw=1.6, color=ARM_COLORS[arm],
                label=f"{ARM_LABELS[arm]} (median {err[selected[arm]].median():.2f})")
        if (~selected[arm]).any():
            ax.hist(err[~selected[arm]], bins=bins, histtype="stepfilled", alpha=0.4,
                    color="#9b2226", label=f"{ARM_LABELS[arm]}, not selected ({int((~selected[arm]).sum())})")
    ax.axvline(persistence_rel_rmse, color=ARM_COLORS["persistence"], ls=":", lw=2,
               label=f"persistence ({persistence_rel_rmse:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("member's forecast rel. RMSE, days 31-99 (values above 50 at 50)")
    ax.set_ylabel("members")
    ax.legend(fontsize=7)
    ax.set_title("Forecast error of each member")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_member_errors.png", dpi=150)
    plt.close(fig)


def fig5_horizon(arms: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for arm, member_set, ens in _ensembles(arms):
        ls = "--" if member_set == "all" else "-"
        kw = {"color": ARM_COLORS[arm], "ls": ls, "lw": 1.4, "label": _label(arm, member_set, ens)}
        axes[0].plot(ens["lead"], ens["abs_err"], **kw)
        axes[1].plot(ens["lead"], ens["wis_t"], **kw)
    axes[0].set_title("absolute error of the ensemble mean")
    axes[1].set_title("WIS")
    for ax in axes:
        ax.set_xlabel("lead time (days after day 30)")
        ax.set_ylabel("cases/day")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_horizon.png", dpi=150)
    plt.close(fig)


#--------------------------------------------------------------#
# main
#--------------------------------------------------------------#

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("stamp_dir", nargs="?", type=Path, help="multirun/baselines/<stamp>")
    parser.add_argument("--good-max", type=float, default=GOOD_MAX)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()

    stamp = args.stamp_dir or latest_stamp()
    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"stamp: {stamp}")

    dfs, selected, arms = {}, {}, {}
    for arm in ARMS:
        if not (stamp / arm).is_dir():
            print(f"{arm}: missing, skipped")
            continue
        df, members = load_arm(stamp / arm)
        keep = df["train_mse"] < args.good_max
        dfs[arm], selected[arm] = df, keep
        df.assign(selected=keep).to_csv(args.out / f"results_{arm}.csv")
        arms[arm] = {"selected": build_ensemble([m for m, k in zip(members, keep) if k], args.samples),
                     "all": build_ensemble(members, args.samples)}
        print(f"{arm}: {len(df)} members, {int(keep.sum())} selected")

    persistence = arms["persistence"]["all"]
    rows, horizon = [], []
    for arm, member_set, ens in _ensembles(arms):
        rows.append({"arm": arm, "members": member_set, **ens["scores"]})
        horizon.append(pd.DataFrame({"arm": arm, "members": member_set, "lead": ens["lead"],
                                     "abs_err": ens["abs_err"], "wis": ens["wis_t"]}))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.4g")
    pd.concat(horizon).to_csv(args.out / "horizon.csv", index=False, float_format="%.4g")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    fig1_members(arms, selected, persistence, fig_dir)
    fig2_intervals(arms, persistence, fig_dir)
    fig3_scores(summary, fig_dir)
    fig4_member_errors(dfs, selected, float(dfs["persistence"]["forecast_rel_rmse"].iloc[0]), fig_dir)
    fig5_horizon(arms, fig_dir)
    print(f"figures: {fig_dir}")


if __name__ == "__main__":
    main()
