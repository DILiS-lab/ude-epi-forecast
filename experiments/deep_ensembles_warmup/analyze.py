"""
Warm-up experiment: compare each warm-up arm (<warm-up>_then_<noise>) with its deep_ensembles
counterpart (<noise>, NLL from epoch 0), start by start (same 1000 Latin hypercube starts and seeds).

    uv run python experiments/deep_ensembles_warmup/analyze.py              # latest sweeps
    uv run python experiments/deep_ensembles_warmup/analyze.py <warmup_stamp> --deep-ensembles <stamp>

Groups (same definition as deep_ensembles and log_mse): train MSE of the mean in max-scaled units
    good    < --good-max (1e-2)    blowup  > --blowup-min (1e3)    fail  in between
    crash   no results: the run died during training (e.g. the ODE solver hit max_steps;
            run_forecast.py catches the error, so Slurm still reports COMPLETED); counts as not good
The ensemble of an arm is all its good starts (deep_ensembles/analyze.py: ensemble_moments,
mixture_samples, WIS, CRPS, coverage).

Questions:
    better   success rate and forecast scores of the ensemble, against the counterpart
    faster   obs_nll of the good members over the epochs: the warm-up arms train with obs_nll only
             from epoch --switch on, the counterpart from epoch 0; where does each end, and when does
             the warm-up arm reach the counterpart's final value?

Writes (to --out, default this folder):
    results_<arm>.csv            one row per start: train MSE, group, final noise parameters, ...
    summary.csv                  one row per arm: groups, success, ensemble scores, final obs_nll
                                 of the good members, noise parameters at the switch and at the end
    crosstab_<arm>.csv           group of each start in the warm-up arm vs its counterpart
    figures/fig1_groups.png      groups per arm, per noise model
    figures/fig2_intervals.png   ensemble median and 50 % / 90 % intervals, noise model x arm
    figures/fig3_nll_curves.png  obs_nll of the good members over the epochs, per noise model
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "experiments" / "deep_ensembles"))
import analyze as de  # noqa: E402

SWEEPS = REPO_ROOT / "multirun" / "deep_ensembles_warmup"
DE_SWEEPS = REPO_ROOT / "multirun" / "deep_ensembles"
NOISES = ("gaussian", "gaussian_hetero", "negative_binomial", "log_normal")
WARMUPS = ("mse", "log_mse")
GROUPS = (*de.ORDER, "crash")
GROUP_COLORS = {**de.COLORS, "crash": "#6d597a"}
VARIANT_LABELS = {"none": "NLL from epoch 0 (deep_ensembles)",
                  "mse": "mse warm-up, then NLL", "log_mse": "log_mse warm-up, then NLL"}
VARIANT_COLORS = {"none": "#264653", "mse": "#e76f51", "log_mse": "#2a9d8f"}


def latest(folder: Path, need: tuple[str, ...]) -> Path:
    """
    Returns:
        path - the most recent stamped sub-folder of folder holding all of `need`
    """
    dirs = sorted(d for d in folder.iterdir() if d.is_dir() and all((d / n).is_dir() for n in need))
    if not dirs:
        raise FileNotFoundError(f"no sweep in {folder} with all of {need}")
    return dirs[-1]


def load_arm(sweep: Path, args) -> tuple[pd.DataFrame, dict]:
    """
    Returns:
        df, arrays - per-start table with its group (crashed starts included); per-start series
    """
    df, arrays = de.load_runs(sweep)
    df["group"] = de.assign_groups(df, args.good_max, args.blowup_min, None)
    starts = pd.read_csv(next(sweep.glob("ode_init_*.csv"))).set_index("row")
    crashed = starts.index.difference(df.index)
    df = pd.concat([df, pd.DataFrame({"group": "crash"}, index=pd.Index(crashed, name=df.index.name))])
    return df.sort_index(), arrays


def load_curves(sweep: Path, rows) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Returns:
        loss  - train/loss per epoch of each row, shape (len(rows), epochs)
        noise - noise parameter name -> its value per epoch, same shape
    """
    loss, noise = [], {}
    for r in rows:
        z = np.load(glob.glob(str(sweep / str(r) / "*_results.npz"))[0])
        loss.append(z["train/loss"])
        for k in z.files:
            if k.startswith("model/noise_"):
                noise.setdefault(k.removeprefix("model/noise_"), []).append(z[k])
    return np.stack(loss), {k: np.stack(v) for k, v in noise.items()}


def ensemble_scores(members: list[dict], n_samples: int) -> tuple[dict, dict]:
    """
    Returns:
        scores - forecast-window scores of the ensemble of `members`
        plot   - t, y, split, quantiles (5/25/50/75/95 %) for the interval figure
    """
    first = members[0]
    n_train, t, y = first["n_train"], first["t"], first["y"].astype(np.float64)
    samples = de.mixture_samples(members, n_samples)
    fc = slice(n_train, None)
    parts = de.wis_parts(samples[:, fc], y[fc])
    mus = np.stack([m["mean"] for m in members])
    scores = {
        "forecast_wis": float(np.mean(sum(parts.values()))),
        "forecast_wis_width": float(np.mean(parts["width"])),
        "forecast_wis_under": float(np.mean(parts["under"])),
        "forecast_wis_over": float(np.mean(parts["over"])),
        "forecast_crps": float(np.mean(de.crps(samples[:, fc], y[fc]))),
        "forecast_median_abs_err": float(np.mean(np.abs(y[fc] - np.quantile(samples[:, fc], 0.5, axis=0)))),
        "forecast_coverage_50": de.coverage(samples[:, fc], y[fc], 0.5),
        "forecast_coverage_90": de.coverage(samples[:, fc], y[fc], 0.9),
        "second_wave_share": float(np.mean(mus[:, fc].max(axis=1) > 2 * y.max())),
    }
    plot = {"t": t, "y": y, "split": t[n_train - 1],
            "q": np.quantile(samples, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)}
    return scores, plot


def fig1_groups(dfs: dict, fig_dir: Path) -> None:
    """Stacked bars: groups per arm, one panel per noise model."""
    fig, axes = plt.subplots(1, len(NOISES), figsize=(4.2 * len(NOISES), 4), sharey=True)
    for ax, noise in zip(axes, NOISES):
        variants = [v for v in ("none", *WARMUPS) if (noise, v) in dfs]
        bottom = np.zeros(len(variants))
        for g in GROUPS:
            h = np.array([(dfs[noise, v].group == g).sum() for v in variants])
            ax.bar(range(len(variants)), h, bottom=bottom, color=GROUP_COLORS[g], label=g)
            for i, (b, n) in enumerate(zip(bottom, h)):
                if n >= 40:
                    ax.text(i, b + n / 2, str(n), ha="center", va="center", fontsize=8)
            bottom += h
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(["from 0" if v == "none" else f"{v}\nwarm-up" for v in variants], fontsize=9)
        ax.set_title(de.ARM_LABELS[noise], fontsize=10)
    axes[0].set_ylabel("number of starts")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Groups per arm (same 1000 starts in every arm)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_groups.png", dpi=150)
    plt.close(fig)


def fig2_intervals(plots: dict, fig_dir: Path) -> None:
    """Ensemble median and 50 % / 90 % intervals: one row per noise model, one column per variant."""
    variants = ("none", *WARMUPS)
    fig, axes = plt.subplots(len(NOISES), len(variants), figsize=(5.5 * len(variants), 3 * len(NOISES)),
                             sharex=True, sharey="row", squeeze=False)
    for i, noise in enumerate(NOISES):
        for j, v in enumerate(variants):
            ax = axes[i, j]
            p = plots.get((noise, v))
            if p is None:
                ax.text(0.5, 0.5, "no good members / not run", ha="center", va="center",
                        transform=ax.transAxes)
                continue
            q = p["q"]
            ax.fill_between(p["t"], q[0], q[4], color="#8ecae6", alpha=0.5, label="90 %")
            ax.fill_between(p["t"], q[1], q[3], color="#219ebc", alpha=0.6, label="50 %")
            ax.plot(p["t"], q[2], color="k", lw=1.3, label="median")
            ax.plot(p["t"], p["y"], "o", ms=2, color="#264653", label="data")
            ax.axvline(p["split"], color="k", ls=":", lw=1)
            ax.set_ylim(0, 1.6 * p["y"].max())
            ax.set_title(f"{de.ARM_LABELS[noise]} | {VARIANT_LABELS[v]}: M = {p['M']}", fontsize=9)
        axes[i, 0].set_ylabel("new cases per day")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("day")
    fig.suptitle("Ensemble predictive intervals (mixture quantiles; dotted: end of training)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_intervals.png", dpi=150)
    plt.close(fig)


def fig3_nll_curves(curves: dict, switch: int, fig_dir: Path) -> None:
    """
    obs_nll of the good members per epoch (median and 10-90 % band), per noise model. The warm-up
    arms are shown from the switch on only: before it their loss is the warm-up loss.
    """
    fig, axes = plt.subplots(1, len(NOISES), figsize=(4.6 * len(NOISES), 4), squeeze=False)
    for ax, noise in zip(axes[0], NOISES):
        lo_all, hi_all = [], []
        for v in ("none", *WARMUPS):
            L = curves.get((noise, v))
            if L is None or len(L) == 0:
                continue
            ep = np.arange(L.shape[1])
            start = 0 if v == "none" else switch
            ep, L = ep[start:], L[:, start:]
            q10, q50, q90 = np.percentile(L, [10, 50, 90], axis=0)
            ax.fill_between(ep, q10, q90, color=VARIANT_COLORS[v], alpha=0.2, lw=0)
            ax.plot(ep, q50, color=VARIANT_COLORS[v], lw=1.4, label=f"{VARIANT_LABELS[v]} ({len(L)})")
            # y range: the lower end of the converged part, the upper end after the first 200 epochs
            lo_all.append(np.percentile(L[:, L.shape[1] // 2:], 2))
            hi_all.append(np.percentile(L[:, 200:], 95))
        ax.axvline(switch, color="k", ls=":", lw=1)
        if lo_all:
            pad = 0.05 * (max(hi_all) - min(lo_all))
            ax.set_ylim(min(lo_all) - pad, max(hi_all) + pad)
        ax.set_title(de.ARM_LABELS[noise], fontsize=10)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("obs_nll (good members; units per noise model)")
    fig.suptitle("Training NLL of the good members: median and 10-90 % band (dotted: switch)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_nll_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stamp", nargs="?", type=Path, help="warm-up stamp folder (default: latest)")
    ap.add_argument("--deep-ensembles", type=Path, help="deep_ensembles stamp folder (default: latest "
                    "holding all four noise arms)")
    ap.add_argument("--switch", type=int, default=2500, help="warm-up epochs (training.warmup.epochs)")
    ap.add_argument("--good-max", type=float, default=de.GOOD_MAX)
    ap.add_argument("--blowup-min", type=float, default=de.BLOWUP_MIN)
    ap.add_argument("--samples", type=int, default=200, help="draws per member for the quantiles")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()

    stamp = args.stamp or latest(SWEEPS, need=())
    de_stamp = args.deep_ensembles or latest(DE_SWEEPS, need=NOISES)
    sweeps = {(n, "none"): de_stamp / n for n in NOISES}
    # arms without any results yet (queued, or not run) are left out
    sweeps.update({(n, w): stamp / f"{w}_then_{n}" for n in NOISES for w in WARMUPS
                   if glob.glob(str(stamp / f"{w}_then_{n}" / "*" / "*_results.npz"))})
    print(f"warm-up: {stamp}\ndeep_ensembles: {de_stamp}")

    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    dfs, plots, curves, rows = {}, {}, {}, []
    for (noise, v), sweep in sweeps.items():
        arm = noise if v == "none" else f"{v}_then_{noise}"
        df, arrays = load_arm(sweep, args)
        dfs[noise, v] = df
        if v != "none":
            df.to_csv(args.out / f"results_{arm}.csv")
        good = df.index[df.group == "good"]
        rec = {"arm": arm, "noise": noise, "warmup": v, **{g: int((df.group == g).sum()) for g in GROUPS},
               "success": round(float((df.group == "good").mean()), 3)}
        if len(good):
            scores, plot = ensemble_scores([arrays[r] for r in good], args.samples)
            plots[noise, v] = {**plot, "M": len(good)}
            rec.update(scores)
            L, noise_params = load_curves(sweep, good)
            curves[noise, v] = L
            rec["final_obs_nll_good_median"] = float(np.median(L[:, -1]))
            if v != "none":
                # when do the good members reach the counterpart's final median NLL (epoch, median)?
                # the counterparts are loaded first (sweeps lists them first), so their rows exist
                ref = next((r.get("final_obs_nll_good_median") for r in rows
                            if r["noise"] == noise and r["warmup"] == "none"), None)
                if ref is not None:
                    reach = [np.argmax(c <= ref) if np.any(c <= ref) else np.nan
                             for c in L[:, args.switch:]]
                    rec["epochs_after_switch_to_reach_ref_nll_median"] = float(np.nanmedian(reach)) \
                        if np.any(np.isfinite(reach)) else np.nan
                    rec["share_reaching_ref_nll"] = float(np.mean(np.isfinite(reach)))
            for name, val in noise_params.items():
                rec[f"noise_{name}_end_median"] = float(np.median(val[:, -1]))
                if v != "none":
                    rec[f"noise_{name}_at_switch_median"] = float(np.median(val[:, args.switch]))
        rows.append(rec)
        if v != "none":
            ct = pd.crosstab(dfs[noise, "none"].group.rename(noise), df.group.rename(arm))
            ct.to_csv(args.out / f"crosstab_{arm}.csv")
            print(f"\n{noise} (rows) vs {arm} (columns):\n{ct}")

    summary = pd.DataFrame(rows).set_index("arm")
    summary.to_csv(args.out / "summary.csv")
    fig1_groups(dfs, fig_dir)
    fig2_intervals(plots, fig_dir)
    fig3_nll_curves(curves, args.switch, fig_dir)
    print("\n" + summary.T.to_string())


if __name__ == "__main__":
    main()
