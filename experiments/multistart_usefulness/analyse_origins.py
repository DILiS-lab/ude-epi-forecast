"""
Analyse the multistart usefulness runs at many forecast origins (run_origins.sh).

    uv run python experiments/multistart_usefulness/analyse_origins.py              # latest sweep
    uv run python experiments/multistart_usefulness/analyse_origins.py <sweep_dir>
    uv run python experiments/multistart_usefulness/analyse_origins.py <sweep_dir> --recollect

Reads <sweep_dir>/train_end_<NN>/{ode_init_*.csv, <row>/*_results.npz}. Writes into
experiments/multistart_usefulness/origins/:
    summary.csv        one row per (origin, start): starts, fitted values, losses, group,
                       forecast errors, validity criteria
    trajectories.npz   per (origin, start): predictions, beta(t), compartments (100 days); data
    figures/           fig01-fig06: the single-origin figures as small multiples for ORIGINS_SHOWN
                       fig07-fig15: across origins (see each function's docstring)

Definitions
    success     final training loss <= K_SUCCESS x the best final loss at that origin. The max
                scaling is fitted on each origin's training window, so absolute losses are not
                comparable across origins; the gap between groups is checked and printed.
    blowup      final training loss > BLOWUP_MIN
    forecast error at horizon h   RMSE / mean(observed) over days train_end+1 .. train_end+h
                (the repo's rel_rmse); h in HORIZONS, "to99" = up to day 99
    validity    criteria using only information up to the origin (no forecast period):
        gamma   gamma in the COVID-like range 0.10-0.25 (kinetic_parameter_ranges.md 4.2)
        sigma   sigma in the COVID-like range 0.17-0.45 (4.1)
        R0      beta(0) / gamma in 1.82-6.5 (4.7)
        E0I0    E0/I0 within 2x of (r + gamma) / sigma, r = early growth rate from the data
                (log-linear fit on days 0 .. min(train_end, 20))
        Rt      R(t) = beta(t) S/N / gamma at the origin is > 1 if the data grew over the last
                7 training days, < 1 if they declined
        comp    compartments >= 0 and S/N >= 0.9 over the training window
    E0/I0 "start": the value after the first training step (the saved trace begins after it).
"""
from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
SWEEPS = REPO_ROOT / "multirun" / "multistart_usefulness_origins"
OUT = Path(__file__).resolve().parent / "origins"
FIG = OUT / "figures"

K_SUCCESS = 3.0
BLOWUP_MIN = 1e3
HORIZONS = (7, 14, 28)
HMAIN = "fc14"                      # forecast error used for the correlation / validity figures
ORIGINS_SHOWN = (15, 20, 25, 30, 35, 40, 45)
PEAK_DAY = 25
PARAMS = ("beta", "gamma", "sigma")
STARTS = PARAMS + ("E0", "I0")
COVID = {"gamma": (0.10, 0.25), "sigma": (0.17, 0.45), "R0": (1.82, 6.5)}
CRITERIA = ("gamma", "sigma", "R0", "E0I0", "Rt", "comp")
COLORS = {"good": "#2a9d8f", "fail": "#e9c46a", "blowup": "#e76f51"}
ORDER = ("good", "fail", "blowup")
SEED = 0


# ------------------------------------------------------------------------------------------- #
# collection
# ------------------------------------------------------------------------------------------- #
def latest_sweep() -> Path:
    dirs = sorted(d for d in SWEEPS.iterdir() if d.is_dir() and list(d.glob("train_end_*")))
    if not dirs:
        raise FileNotFoundError(f"no origins sweep in {SWEEPS}")
    return dirs[-1]


def rel_rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    """RMSE / mean(obs), as the repo's rel_rmse."""
    return float(np.sqrt(np.mean((pred - obs) ** 2)) / (np.mean(obs) + 1e-10))


def collect(sweep: Path) -> tuple[pd.DataFrame, dict]:
    """
    Returns:
        df   - one row per (origin te, start row)
        traj - preds (n, T), beta_t (n, T), comps (n, T, 4), y (T,), te/row (n,) aligned with df
    """
    recs, preds, betas, comps = [], [], [], []
    y = None
    for odir in sorted(sweep.glob("train_end_*"), key=lambda p: int(p.name.split("_")[-1])):
        te = int(odir.name.split("_")[-1])
        starts = pd.read_csv(next(odir.glob("ode_init_*.csv"))).set_index("row")
        for row in starts.index:
            files = glob.glob(str(odir / str(row) / "*_results.npz"))
            if not files:
                print(f"train_end {te} row {row}: no results, skipped")
                continue
            z = np.load(files[0])
            if y is None:
                y = z["y_raw"].astype(float)
            ys = float(z["y_scale"])
            loss = z["train/loss"]
            bt = (z["base_values_traj"] + z["correction_traj"])[:, 0].astype(float)
            c = z["compartments_raw"].astype(float)
            p = z["preds_raw"].astype(float)
            rec = {"te": te, "row": row, "final": loss[-1], "best": loss.min(),
                   "train_rel": float(z["train/rel_rmse"])}
            for k in PARAMS:
                rec[f"s_{k}"] = starts.loc[row, k]
                rec[k] = z[f"model/{k}"][-1]
            for k, key in (("E0", "model/z0_1"), ("I0", "model/z0_2")):
                rec[f"s_{k}"] = z[key][0] * ys
                rec[k] = z[key][-1] * ys
            for h in HORIZONS:
                w = slice(te + 1, min(te + 1 + h, len(y)))
                rec[f"fc{h}"] = rel_rmse(p[w], y[w])
            rec["fc99"] = rel_rmse(p[te + 1:], y[te + 1:])
            recs.append(rec)
            preds.append(p)
            betas.append(bt)
            comps.append(c)
    df = pd.DataFrame(recs)
    traj = {"preds": np.stack(preds), "beta_t": np.stack(betas), "comps": np.stack(comps), "y": y,
            "te": df.te.to_numpy(), "row": df.row.to_numpy()}
    return df, traj


def add_groups_and_validity(df: pd.DataFrame, traj: dict) -> pd.DataFrame:
    """Success groups (per-origin relative threshold) and the validity criteria."""
    df = df.copy()
    best = df.groupby("te").final.transform("min")
    df["group"] = np.where(df.final <= K_SUCCESS * best, "good",
                           np.where(df.final > BLOWUP_MIN, "blowup", "fail"))
    y, N = traj["y"], traj["comps"][0, 0].sum()
    bt, comps = traj["beta_t"], traj["comps"]
    r_by_te, trend_by_te = {}, {}
    for te in df.te.unique():
        n = min(te, 20) + 1
        r_by_te[te] = np.polyfit(np.arange(n), np.log(y[:n]), 1)[0]
        trend_by_te[te] = np.polyfit(np.arange(7), np.log(y[te - 6:te + 1]), 1)[0]
    idx = np.arange(len(df))
    te = df.te.to_numpy()
    df["r"] = [r_by_te[t] for t in te]
    df["R0"] = bt[:, 0] / df.gamma.to_numpy()
    df["Rt"] = bt[idx, te] * comps[idx, te, 0] / N / df.gamma.to_numpy()
    df["ei_ratio"] = (df.E0 / df.I0) / ((df.r + df.gamma) / df.sigma)
    s_min = np.array([comps[i, :t + 1, 0].min() for i, t in enumerate(te)]) / N
    neg = np.array([(comps[i, :t + 1] < -1e-3).any() for i, t in enumerate(te)])
    df["v_gamma"] = df.gamma.between(*COVID["gamma"])
    df["v_sigma"] = df.sigma.between(*COVID["sigma"])
    df["v_R0"] = df.R0.between(*COVID["R0"])
    df["v_E0I0"] = df.ei_ratio.between(0.5, 2.0)
    df["v_Rt"] = (df.Rt > 1) == np.array([trend_by_te[t] > 0 for t in te])
    df["v_comp"] = (~neg) & (s_min >= 0.9)
    df["n_valid"] = df[[f"v_{c}" for c in CRITERIA]].sum(axis=1)
    return df


def gap_check(df: pd.DataFrame) -> None:
    """Share of runs between K and 10K x best per origin: ~0 means the threshold sits in a gap."""
    best = df.groupby("te").final.transform("min")
    ratio = df.final / best
    between = (ratio > K_SUCCESS) & (ratio <= 10 * K_SUCCESS)
    print("runs between 3x and 30x best (should be ~0 if the threshold sits in a gap):")
    print(between.groupby(df.te).mean().round(3).to_string())


# ------------------------------------------------------------------------------------------- #
# helpers
# ------------------------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def n_needed(p: float, q: float) -> float:
    """Starts needed for P(at least one success) >= q, independent tries."""
    if p <= 0:
        return np.inf
    if p >= 1:
        return 1
    return float(np.ceil(np.log(1 - q) / np.log(1 - p)))


def peak_line(ax) -> None:
    ax.axvline(PEAK_DAY, color="grey", ls=":", lw=1)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def shown(df: pd.DataFrame) -> list[int]:
    return [t for t in ORIGINS_SHOWN if t in set(df.te)]


# ------------------------------------------------------------------------------------------- #
# fig01-06: single-origin figures as small multiples
# ------------------------------------------------------------------------------------------- #
def fig01_final_loss(df):
    """Final-loss distribution per origin (relative to the origin's best), by group."""
    tes = shown(df)
    fig, axes = plt.subplots(1, len(tes), figsize=(3 * len(tes), 3), sharey=True)
    for ax, te in zip(axes, tes):
        d = df[df.te == te]
        rel = np.log10(d.final / d.final.min())
        bins = np.linspace(0, rel.max() + 0.1, 40)
        ax.hist([rel[d.group == g] for g in ORDER], bins=bins, stacked=True, color=[COLORS[g] for g in ORDER])
        ax.axvline(np.log10(K_SUCCESS), color="k", ls="--", lw=1)
        ax.set_title(f"train_end {te}")
        ax.set_xlabel("log10 final / best")
    axes[0].set_ylabel("starts")
    fig.suptitle("Final training loss relative to each origin's best")
    save(fig, "fig01_final_loss.png")


def fig02_best_of_n(df):
    """P(best of N succeeds) for the shown origins (independent-tries formula, checked earlier)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = plt.get_cmap("viridis")
    tes = shown(df)
    n = np.arange(1, 21)
    for i, te in enumerate(tes):
        p = (df[df.te == te].group == "good").mean()
        ax.plot(n, 1 - (1 - p) ** n, "-o", ms=3, color=cmap(i / max(len(tes) - 1, 1)), label=f"{te} (p={p:.2f})")
    ax.set(xlabel="number of starts N", ylabel="P(at least one start succeeds)", ylim=(0, 1.02),
           title="Chance of reaching a good fit")
    ax.legend(title="train_end", fontsize=8)
    save(fig, "fig02_best_of_n.png")


def fig03_start_vs_loss(df):
    """Starting beta vs final loss (relative to best) per origin."""
    tes = shown(df)
    fig, axes = plt.subplots(1, len(tes), figsize=(3 * len(tes), 3), sharey=True)
    for ax, te in zip(axes, tes):
        d = df[df.te == te]
        for g in ORDER:
            e = d[d.group == g]
            ax.scatter(e.s_beta, e.final / d.final.min(), s=4, alpha=0.6, color=COLORS[g])
        ax.set(xscale="log", yscale="log", title=f"train_end {te}", xlabel="starting beta")
        ax.axhline(K_SUCCESS, color="k", ls="--", lw=1)
    axes[0].set_ylabel("final / best loss")
    save(fig, "fig03_start_beta_vs_loss.png")


def fig04_start_vs_fitted(df):
    """Start vs fitted for every parameter / initial value (rows) and shown origin (columns)."""
    tes = shown(df)
    fig, axes = plt.subplots(len(STARTS), len(tes), figsize=(2.6 * len(tes), 2.4 * len(STARTS)))
    for j, te in enumerate(tes):
        d = df[df.te == te]
        for i, k in enumerate(STARTS):
            ax = axes[i, j]
            for g in ORDER:
                e = d[d.group == g]
                ax.scatter(e[f"s_{k}"], e[k], s=3, alpha=0.5, color=COLORS[g])
            lo, hi = min(d[f"s_{k}"].min(), d[k].min()), max(d[f"s_{k}"].max(), d[k].max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            ax.set(xscale="log", yscale="log")
            if i == 0:
                ax.set_title(f"train_end {te}")
            if j == 0:
                ax.set_ylabel(f"fitted {k}")
            if i == len(STARTS) - 1:
                ax.set_xlabel("start")
    fig.suptitle("Start vs fitted (green good, yellow fail, red blow-up)")
    save(fig, "fig04_start_vs_fitted.png")


def fig05_fits(df, traj, n_per_group=12):
    """Data and predicted curves per origin: samples of good / failed runs, the best run."""
    rng = np.random.default_rng(SEED)
    tes = shown(df)
    y = traj["y"]
    t = np.arange(len(y))
    fig, axes = plt.subplots(1, len(tes), figsize=(3.2 * len(tes), 3.2), sharey=True)
    for ax, te in zip(axes, tes):
        d = df[df.te == te]
        for g in ("fail", "good"):
            idx = d.index[d.group == g]
            for i in rng.choice(idx, min(n_per_group, len(idx)), replace=False):
                ax.plot(t, np.clip(traj["preds"][i], 1e-1, None), color=COLORS[g], lw=0.5, alpha=0.5)
        ax.plot(t, np.clip(traj["preds"][d.final.idxmin()], 1e-1, None), "k", lw=1.5)
        ax.plot(t, y, "o", ms=1.5, color="#264653")
        ax.axvline(te, color="k", ls=":", lw=1)
        ax.set(yscale="log", ylim=(1e0, 1e6), title=f"train_end {te}", xlabel="day")
    axes[0].set_ylabel("new cases per day")
    fig.suptitle("Fits and forecasts (black: lowest training loss)")
    save(fig, "fig05_fits.png")


def fig06_beta_t(df, traj):
    """Learned beta(t) of the good runs per origin, median in black."""
    tes = shown(df)
    t = np.arange(traj["beta_t"].shape[1])
    fig, axes = plt.subplots(1, len(tes), figsize=(3 * len(tes), 3), sharey=True)
    for ax, te in zip(axes, tes):
        idx = df.index[(df.te == te) & (df.group == "good")]
        curves = traj["beta_t"][idx]
        for c in curves[:200]:
            ax.plot(t, c, color=COLORS["good"], lw=0.3, alpha=0.2)
        ax.plot(t, np.median(curves, axis=0), "k", lw=1.5)
        ax.axvline(te, color="k", ls=":", lw=1)
        ax.set(yscale="log", title=f"train_end {te}", xlabel="day")
    axes[0].set_ylabel("beta(t)")
    save(fig, "fig06_beta_t.png")


# ------------------------------------------------------------------------------------------- #
# fig07-15: across origins
# ------------------------------------------------------------------------------------------- #
def fig07_success(df) -> pd.DataFrame:
    """Single-start success rate per origin (Wilson 95% band) and the starts needed for 95% / 99%."""
    rows = []
    for te, d in df.groupby("te"):
        k, n = int((d.group == "good").sum()), len(d)
        lo, hi = wilson(k, n)
        p = k / n
        rows.append({"te": te, "p": p, "lo": lo, "hi": hi, "n95": n_needed(p, 0.95), "n99": n_needed(p, 0.99),
                     "blowup": (d.group == "blowup").mean()})
    s = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].fill_between(s.te, s.lo, s.hi, color=COLORS["good"], alpha=0.25)
    ax[0].plot(s.te, s.p, "o-", color=COLORS["good"], label="success")
    ax[0].plot(s.te, s.blowup, "s-", ms=3, color=COLORS["blowup"], label="blow-up")
    ax[0].set(xlabel="train_end (day)", ylabel="share of starts", ylim=(0, 1), title="Single-start outcome")
    ax[0].legend()
    peak_line(ax[0])
    ax[1].plot(s.te, s.n95, "o-", label="95%")
    ax[1].plot(s.te, s.n99, "s-", label="99%")
    ax[1].set(xlabel="train_end (day)", ylabel="starts needed", title="Starts needed for P(success)")
    ax[1].legend()
    peak_line(ax[1])
    save(fig, "fig07_success_vs_origin.png")
    return s


def fig08_success_heatmap(df):
    """Success rate by starting-beta bin (rows) and origin (columns)."""
    edges = np.logspace(np.log10(df.s_beta.min()), np.log10(df.s_beta.max()) + 1e-9, 11)
    b = pd.cut(df.s_beta, edges, include_lowest=True)
    tab = (df.group == "good").groupby([b, df.te], observed=False).mean().unstack()
    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(tab.to_numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(tab.index)))
    ax.set_yticklabels([f"{iv.left:.2g}-{iv.right:.2g}" for iv in tab.index], fontsize=7)
    ax.set_xticks(range(len(tab.columns)))
    ax.set_xticklabels(tab.columns, fontsize=7)
    ax.set(xlabel="train_end (day)", ylabel="starting beta", title="Success rate by starting beta and origin")
    fig.colorbar(im, ax=ax, label="success rate")
    save(fig, "fig08_success_heatmap.png")


def fig09_fitted_spread(df):
    """Fitted values among good runs per origin: median and 5-95% range; COVID-like range shaded."""
    g = df[df.group == "good"]
    fig, axes = plt.subplots(1, len(STARTS), figsize=(4 * len(STARTS), 3.5))
    for ax, k in zip(axes, STARTS):
        q = g.groupby("te")[k].quantile([0.05, 0.5, 0.95]).unstack()
        s = g.groupby("te")[f"s_{k}"].quantile([0.05, 0.95]).unstack()
        ax.fill_between(s.index, s[0.05], s[0.95], color="grey", alpha=0.15, label="starts 5-95%")
        ax.fill_between(q.index, q[0.05], q[0.95], color=COLORS["good"], alpha=0.35, label="fitted 5-95%")
        ax.plot(q.index, q[0.5], color=COLORS["good"], label="fitted median")
        if k in COVID:
            ax.axhspan(*COVID[k], color="#264653", alpha=0.12, label="COVID-like")
        ax.set(yscale="log", xlabel="train_end (day)", title=k)
        peak_line(ax)
    axes[0].legend(fontsize=7)
    fig.suptitle("Fitted values among good runs: do they narrow as more data is seen?")
    save(fig, "fig09_fitted_spread.png")


def fig10_forecast(df) -> pd.DataFrame:
    """Forecast error per origin and horizon: lowest-training-loss run, median good run, best in hindsight."""
    cols = [f"fc{h}" for h in HORIZONS] + ["fc99"]
    rows = []
    for te, d in df.groupby("te"):
        g = d[d.group == "good"]
        sel = d.loc[d.final.idxmin()]
        for c in cols:
            rows.append({"te": te, "h": c, "selected": sel[c], "median_good": g[c].median(), "oracle": g[c].min()})
    s = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.5), sharey=True)
    for ax, c in zip(axes, cols):
        e = s[s.h == c]
        ax.plot(e.te, e.selected, "o-", ms=3, color="k", label="lowest training loss")
        ax.plot(e.te, e.median_good, "s-", ms=3, color=COLORS["good"], label="median good fit")
        ax.plot(e.te, e.oracle, "^-", ms=3, color="#264653", label="best good fit (hindsight)")
        ax.set(yscale="log", xlabel="train_end (day)", title={"fc99": "to day 99"}.get(c, f"next {c[2:]} days"))
        peak_line(ax)
    axes[0].set_ylabel("forecast relative RMSE")
    axes[0].legend(fontsize=7)
    save(fig, "fig10_forecast_vs_origin.png")
    return s


def fig11_loss_vs_forecast(df):
    """Spearman correlation of training loss and forecast error among good runs, per origin."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for c, m in ((HMAIN, "o"), ("fc99", "s")):
        rho = [spearmanr(d.final, d[c])[0] for _, d in df[df.group == "good"].groupby("te")]
        ax.plot(sorted(df.te.unique()), rho, m + "-", ms=3, label={"fc99": "to day 99"}.get(c, f"next {c[2:]} days"))
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="train_end (day)", ylabel="Spearman rho", ylim=(-1, 1),
           title="Good fits: does lower training loss mean lower forecast error? (rho > 0 = yes)")
    peak_line(ax)
    ax.legend()
    save(fig, "fig11_trainloss_vs_forecast.png")


def fig12_validity(df) -> pd.DataFrame:
    """Per criterion and origin: median forecast error of valid minus not valid (good runs); n_valid vs error."""
    g = df[df.group == "good"]
    tes = sorted(g.te.unique())
    diff = np.full((len(CRITERIA), len(tes)), np.nan)
    share = np.full((len(CRITERIA), len(tes)), np.nan)
    rho = []
    for j, te in enumerate(tes):
        d = g[g.te == te]
        for i, c in enumerate(CRITERIA):
            m = d[f"v_{c}"]
            share[i, j] = m.mean()
            if 5 <= m.sum() <= len(d) - 5:
                diff[i, j] = np.log10(d[HMAIN][m].median() / d[HMAIN][~m].median())
        rho.append(spearmanr(d.n_valid, d[HMAIN])[0])
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), gridspec_kw={"height_ratios": [2, 1]})
    v = np.nanmax(np.abs(diff)) if np.isfinite(diff).any() else 1
    im = ax[0].imshow(diff, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    ax[0].set_yticks(range(len(CRITERIA)))
    ax[0].set_yticklabels(CRITERIA)
    ax[0].set_xticks(range(len(tes)))
    ax[0].set_xticklabels(tes, fontsize=7)
    ax[0].set_title(f"log10(median error valid / not valid), {HMAIN}: blue = valid forecasts better "
                    "(blank: < 5 runs on one side)")
    fig.colorbar(im, ax=ax[0])
    ax[1].plot(tes, rho, "o-")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="train_end (day)", ylabel="Spearman rho", ylim=(-1, 1),
              title="number of criteria met vs forecast error (rho < 0 = more valid, more accurate)")
    peak_line(ax[1])
    save(fig, "fig12_validity.png")
    return pd.DataFrame(share, index=CRITERIA, columns=tes)


def fig13_beta_t_medians(df, traj):
    """Median learned beta(t) of the good runs, one curve per origin."""
    fig, ax = plt.subplots(figsize=(8, 4))
    cmap = plt.get_cmap("viridis")
    tes = sorted(df.te.unique())
    t = np.arange(traj["beta_t"].shape[1])
    for i, te in enumerate(tes):
        idx = df.index[(df.te == te) & (df.group == "good")]
        med = np.median(traj["beta_t"][idx], axis=0)
        col = cmap(i / max(len(tes) - 1, 1))
        ax.plot(t, med, color=col, lw=1)
        ax.plot(te, med[te], "o", ms=3, color=col)
    ax.axvline(PEAK_DAY, color="grey", ls=":", lw=1)
    ax.set(yscale="log", xlabel="day", ylabel="median beta(t), good runs",
           title="Learned beta(t) per origin (dot: end of training)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(min(tes), max(tes)))
    fig.colorbar(sm, ax=ax, label="train_end")
    save(fig, "fig13_beta_t_medians.png")


def fig14_consistency(df):
    """Same start across origins: success matrix (starts sorted by starting beta) and summary."""
    m = df.pivot_table(index="row", columns="te", values="group", aggfunc="first") == "good"
    order = df[df.te == df.te.min()].set_index("row").s_beta.sort_values().index
    m = m.loc[order]
    n_ok = m.sum(axis=1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 1]})
    ax[0].imshow(m.to_numpy(), aspect="auto", cmap="Greens", interpolation="nearest")
    ax[0].set_xticks(range(len(m.columns)))
    ax[0].set_xticklabels(m.columns, fontsize=7)
    ax[0].set(xlabel="train_end (day)", ylabel="start (sorted by starting beta, low at top)",
              title="Success of each start at each origin (green = good fit)")
    ax[1].hist(n_ok, bins=np.arange(m.shape[1] + 2) - 0.5, color=COLORS["good"])
    ax[1].set(xlabel="origins with a good fit", ylabel="starts", title="per start")
    save(fig, "fig14_success_consistency.png")
    print(f"starts good at every origin: {(n_ok == m.shape[1]).mean():.3f}, at none: {(n_ok == 0).mean():.3f}")


def fig15_ensemble(df, traj) -> pd.DataFrame:
    """Good-fit ensemble as a forecast band (5-95%): coverage of the data and width, per origin."""
    y = traj["y"]
    rows = []
    for te, d in df.groupby("te"):
        idx = d.index[d.group == "good"]
        P = traj["preds"][idx]
        lo, hi = np.quantile(P, 0.05, axis=0), np.quantile(P, 0.95, axis=0)
        for h, lab in ((14, "14"), (len(y), "99")):
            w = slice(te + 1, min(te + 1 + h, len(y)))
            rows.append({"te": te, "h": lab, "coverage": np.mean((y[w] >= lo[w]) & (y[w] <= hi[w])),
                         "width": np.median(np.log10(np.maximum(hi[w], 1) / np.maximum(lo[w], 1)))})
    s = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for lab, mk in (("14", "o"), ("99", "s")):
        e = s[s.h == lab]
        name = "next 14 days" if lab == "14" else "to day 99"
        ax[0].plot(e.te, e.coverage, mk + "-", ms=3, label=name)
        ax[1].plot(e.te, e.width, mk + "-", ms=3, label=name)
    ax[0].axhline(0.9, color="k", ls="--", lw=0.8, label="nominal 90%")
    ax[0].set(xlabel="train_end (day)", ylabel="share of data in band", ylim=(0, 1.02),
              title="Good-fit ensemble 5-95% band: coverage")
    ax[1].set(xlabel="train_end (day)", ylabel="median log10(upper / lower)", title="band width")
    for a in ax:
        peak_line(a)
        a.legend(fontsize=8)
    save(fig, "fig15_ensemble_band.png")
    return s


# ------------------------------------------------------------------------------------------- #
def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sweep = Path(args[0]) if args else latest_sweep()
    FIG.mkdir(parents=True, exist_ok=True)
    cache_df, cache_tr = OUT / "summary_raw.csv", OUT / "trajectories.npz"
    if "--recollect" in sys.argv or not (cache_df.exists() and cache_tr.exists()):
        df, traj = collect(sweep)
        df.to_csv(cache_df, index=False)
        np.savez_compressed(cache_tr, **traj)
    else:
        df = pd.read_csv(cache_df)
        traj = dict(np.load(cache_tr))
    df = add_groups_and_validity(df, traj)
    df.to_csv(OUT / "summary.csv", index=False)

    print(f"sweep: {sweep}\n{len(df)} runs, origins {df.te.min()}..{df.te.max()}, "
          f"{df.groupby('te').size().min()}-{df.groupby('te').size().max()} starts each")
    gap_check(df)

    fig01_final_loss(df)
    fig02_best_of_n(df)
    fig03_start_vs_loss(df)
    fig04_start_vs_fitted(df)
    fig05_fits(df, traj)
    fig06_beta_t(df, traj)
    s7 = fig07_success(df)
    fig08_success_heatmap(df)
    fig09_fitted_spread(df)
    s10 = fig10_forecast(df)
    fig11_loss_vs_forecast(df)
    share = fig12_validity(df)
    fig13_beta_t_medians(df, traj)
    fig14_consistency(df)
    s15 = fig15_ensemble(df, traj)

    pd.set_option("display.width", 200)
    print("\nsuccess per origin:\n", s7.round(3).to_string(index=False))
    print("\nforecast error (fc14 / to99):\n",
          s10[s10.h.isin([HMAIN, "fc99"])].pivot(index="te", columns="h").round(3).to_string())
    print("\nshare of good runs meeting each criterion:\n", share.round(2).to_string())
    print("\nensemble band:\n", s15.pivot(index="te", columns="h").round(3).to_string())
    print(f"\nfigures: {FIG}")


if __name__ == "__main__":
    main()
