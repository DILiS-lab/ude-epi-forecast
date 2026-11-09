"""
Validity score V and its evaluation, as fixed in validity_spec.yaml (framing.md sections 5b-5d).

    uv run python experiments/multistart_usefulness/validity_analysis.py

Reads origins/summary_raw.csv and origins/trajectories.npz (written by analyse_origins.py).
Writes into origins/validity/:
    scores.csv           per run: V (main and variants), competitors, admissibility, forecast errors
    tau.csv              Kendall tau-b(V, forecast error) per (variant, epsilon, origin, horizon)
    regret.csv           selection regret per (criterion, epsilon, origin, horizon)
    ensembles.csv        plain vs validity-restricted ensemble error per (epsilon, origin, horizon)
    figures/v1..v5
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
SRC = HERE / "origins"
OUT = SRC / "validity"
FIG = OUT / "figures"
SPEC = yaml.safe_load((HERE / "validity_spec.yaml").read_text())

EPS = SPEC["epsilon"]
HCOLS = {7: "fc7", 14: "fc14", 28: "fc28", "to99": "fc99"}
PEAK_DAY = 25
MIN_SET = 5
CRITERIA = ("V", "train_loss", "nn_size", "agreement", "random")
CRIT_COLORS = {"V": "#2a9d8f", "train_loss": "k", "nn_size": "#e76f51", "agreement": "#264653", "random": "grey"}


# ------------------------------------------------------------------------------------------- #
# scoring
# ------------------------------------------------------------------------------------------- #
def excess(q: np.ndarray, low: float, high: float) -> np.ndarray:
    """d_q = max(0, log(q / high), log(low / q)); q <= 0 counts as far outside (inf)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.maximum(0.0, np.maximum(np.log(q / high), np.log(low / q)))
    return np.where(q > 0, d, np.inf)


def scale_range(low: float, high: float, factor: float) -> tuple[float, float]:
    """Range factor x as wide in log space around its geometric centre."""
    c, w = 0.5 * (np.log(low) + np.log(high)), 0.5 * (np.log(high) - np.log(low)) * factor
    return float(np.exp(c - w)), float(np.exp(c + w))


def variant_spec(variant: str) -> dict:
    """Ranges, S deficit, E/I tolerance, time aggregation and whether R_t is scored."""
    q = SPEC["quantities"]
    two_sided = {k: (q[k]["low"], q[k]["high"]) for k in ("gamma", "sigma", "beta_eff", "R_t")}
    s_deficit, ei_tol, agg, use_rt = 1 - q["S_frac"]["low"], q["EI_ratio"]["tolerance"], np.mean, True
    if variant == "width_half":
        two_sided = {k: scale_range(*v, 0.5) for k, v in two_sided.items()}
        s_deficit, ei_tol = s_deficit / 2, np.sqrt(ei_tol)
    elif variant == "width_double":
        two_sided = {k: scale_range(*v, 2.0) for k, v in two_sided.items()}
        s_deficit, ei_tol = s_deficit * 2, ei_tol ** 2
    elif variant == "max_over_t":
        agg = np.max
    elif variant == "no_R_t":
        use_rt = False
    elif variant != "main":
        raise ValueError(variant)
    return {"ranges": two_sided, "s_deficit": s_deficit, "ei_tol": ei_tol, "agg": agg, "use_rt": use_rt}


def score_runs(df: pd.DataFrame, traj: dict) -> pd.DataFrame:
    """V per run for every variant, plus admissibility and the competitors that don't need a set."""
    y, comps, bt = traj["y"], traj["comps"], traj["beta_t"]
    N = comps[0, 0].sum()
    df = df.copy()
    r_by_te = {te: np.polyfit(np.arange(min(te, 20) + 1), np.log(y[:min(te, 20) + 1]), 1)[0]
               for te in df.te.unique()}
    variants = ("main", "width_half", "width_double", "max_over_t", "no_R_t")
    V = {v: np.empty(len(df)) for v in variants}
    terms = {k: np.empty(len(df)) for k in ("gamma", "sigma", "beta_eff", "R_t", "S_frac", "EI_ratio")}
    admissible, nn_size = np.empty(len(df), bool), np.empty(len(df))
    specs = {v: variant_spec(v) for v in variants}
    for i, (te, g, s, b) in enumerate(zip(df.te, df.gamma, df.sigma, df.beta)):
        w = slice(0, te + 1)
        c = comps[i, w]
        admissible[i] = not (c < -1e-3).any()
        beta_eff = bt[i, w]
        S_frac = c[:, 0] / N
        R_t = beta_eff * S_frac / g
        gw = slice(0, min(te, 20) + 1)
        ei = (comps[i, gw, 1] / np.maximum(comps[i, gw, 2], 1e-12)) / ((r_by_te[te] + g) / s)
        nn_size[i] = np.mean(np.abs(np.log(np.maximum(beta_eff, 1e-12) / b)))
        for v, sp in specs.items():
            rg, agg = sp["ranges"], sp["agg"]
            parts = {
                "gamma": float(excess(np.array([g]), *rg["gamma"])[0]),
                "sigma": float(excess(np.array([s]), *rg["sigma"])[0]),
                "beta_eff": agg(excess(beta_eff, *rg["beta_eff"])),
                "S_frac": agg(excess(S_frac, 1 - sp["s_deficit"], 1.0)),
                "EI_ratio": agg(excess(ei, 1 / sp["ei_tol"], sp["ei_tol"])),
            }
            if sp["use_rt"]:
                parts["R_t"] = agg(excess(R_t, *rg["R_t"]))
            V[v][i] = np.mean(list(parts.values()))
            if v == "main":
                for k in terms:
                    terms[k][i] = parts.get(k, np.nan)
    for v in variants:
        df[f"V_{v}"] = V[v]
    for k in terms:
        df[f"d_{k}"] = terms[k]
    df["admissible"], df["nn_size"] = admissible, nn_size
    return df


def agreement(preds: np.ndarray, idx: np.ndarray, te: int, h) -> np.ndarray:
    """Distance of each member's forecast from the set's median forecast (no truth used)."""
    T = preds.shape[1]
    w = slice(te + 1, T if h == "to99" else min(te + 1 + h, T))
    P = np.log1p(np.maximum(preds[idx, w], 0))
    return np.mean(np.abs(P - np.median(P, axis=0)), axis=1)


def rel_rmse(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)) / (np.mean(y) + 1e-10))


# ------------------------------------------------------------------------------------------- #
# evaluation
# ------------------------------------------------------------------------------------------- #
def evaluate(df: pd.DataFrame, traj: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    preds, y = traj["preds"], traj["y"]
    T = len(y)
    variants = [c[2:] for c in df.columns if c.startswith("V_")]
    tau_rows, reg_rows, ens_rows, set_rows = [], [], [], []
    for eps in EPS:
        for te, d in df.groupby("te"):
            best = d.final.min()
            s = d[(d.final <= (1 + eps) * best) & d.admissible]
            set_rows.append({"eps": eps, "te": te, "n_set": len(s), "n_inadmissible": int((~d.admissible).sum()),
                             "share_V0": float((s.V_main == 0).mean()) if len(s) else np.nan})
            if len(s) < MIN_SET:
                continue
            idx = s.index.to_numpy()
            for h, col in HCOLS.items():
                err = s[col].to_numpy()
                for v in variants:
                    vv = s[f"V_{v}"].to_numpy()
                    tau = kendalltau(vv, err, variant="b")[0] if np.ptp(vv) > 0 else np.nan
                    tau_rows.append({"variant": v, "eps": eps, "te": te, "h": str(h), "tau": tau, "n": len(s)})
                crit = {"V": s.V_main.to_numpy(), "train_loss": s.final.to_numpy(), "nn_size": s.nn_size.to_numpy(),
                        "agreement": agreement(preds, idx, te, h)}
                oracle = err.min()
                for name, c in crit.items():
                    sel = err[np.isclose(c, c.min(), rtol=0, atol=1e-12)].mean()
                    reg_rows.append({"criterion": name, "eps": eps, "te": te, "h": str(h),
                                     "regret": np.log10(sel / oracle), "n_tied": int(np.isclose(c, c.min(), atol=1e-12).sum())})
                reg_rows.append({"criterion": "random", "eps": eps, "te": te, "h": str(h),
                                 "regret": np.log10(err.mean() / oracle), "n_tied": len(s)})
                w = slice(te + 1, T if h == "to99" else min(te + 1 + h, T))
                k = max(MIN_SET, int(np.ceil(0.2 * len(s))))
                top = s.nsmallest(k, "V_main").index.to_numpy()
                ens_rows.append({"eps": eps, "te": te, "h": str(h), "oracle": oracle,
                                 "plain": rel_rmse(np.median(preds[idx][:, w], axis=0), y[w]),
                                 "valid": rel_rmse(np.median(preds[top][:, w], axis=0), y[w])})
    return pd.DataFrame(tau_rows), pd.DataFrame(reg_rows), pd.DataFrame(ens_rows), pd.DataFrame(set_rows)


# ------------------------------------------------------------------------------------------- #
# figures
# ------------------------------------------------------------------------------------------- #
def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def fig_v1_sets(sets: pd.DataFrame, df: pd.DataFrame):
    """Size of the equally-good set, share with V = 0, and which terms make V nonzero."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for eps, m in zip(EPS, ("o", "s")):
        e = sets[sets.eps == eps]
        ax[0].plot(e.te, e.n_set, m + "-", ms=3, label=f"eps {eps}")
        ax[1].plot(e.te, e.share_V0, m + "-", ms=3, label=f"eps {eps}")
    ax[0].set(xlabel="train_end", ylabel="fits in set", title="Equally-good set size (of 250)")
    ax[1].set(xlabel="train_end", ylabel="share", ylim=(0, 1.02), title="Share of the set with V = 0")
    s = df[df.in_set_0]
    terms = [c for c in df.columns if c.startswith("d_")]
    share = s.groupby("te")[terms].apply(lambda x: (x > 0).mean())
    for c in terms:
        ax[2].plot(share.index, share[c], "-", label=c[2:])
    ax[2].set(xlabel="train_end", ylabel="share of set out of range", ylim=(0, 1.02),
              title=f"Which terms are out of range (eps {EPS[0]})")
    for a in ax:
        a.axvline(PEAK_DAY, color="grey", ls=":", lw=1)
        a.legend(fontsize=7)
    _save(fig, "v1_sets_and_terms.png")


def fig_v2_tau(tau: pd.DataFrame):
    """Kendall tau(V, error) per origin and horizon, main variant; tau > 0 = valid fits forecast better."""
    fig, ax = plt.subplots(1, len(EPS), figsize=(7 * len(EPS), 3.8), sharey=True)
    for a, eps in zip(np.atleast_1d(ax), EPS):
        e = tau[(tau.variant == "main") & (tau.eps == eps)]
        for h, m in zip(HCOLS, "osd^"):
            f = e[e.h == str(h)]
            a.plot(f.te, f.tau, m + "-", ms=3, label={"to99": "to day 99"}.get(str(h), f"next {h} days"))
        a.axhline(0, color="k", lw=0.8)
        a.axvline(PEAK_DAY, color="grey", ls=":", lw=1)
        a.set(xlabel="train_end", ylim=(-1, 1), title=f"Kendall tau(V, forecast error), eps {eps}")
    np.atleast_1d(ax)[0].set_ylabel("tau  (> 0: lower V, lower error)")
    np.atleast_1d(ax)[0].legend(fontsize=8)
    _save(fig, "v2_tau_vs_origin.png")


def fig_v3_regret(reg: pd.DataFrame):
    """Selection regret per criterion, per origin, for each horizon (eps first value)."""
    eps = EPS[0]
    fig, ax = plt.subplots(1, len(HCOLS), figsize=(4.5 * len(HCOLS), 3.8), sharey=True)
    for a, h in zip(ax, HCOLS):
        e = reg[(reg.eps == eps) & (reg.h == str(h))]
        for c in CRITERIA:
            f = e[e.criterion == c]
            a.plot(f.te, f.regret, "o-", ms=2.5, lw=1, color=CRIT_COLORS[c], label=c)
        a.axvline(PEAK_DAY, color="grey", ls=":", lw=1)
        a.set(xlabel="train_end", title={"to99": "to day 99"}.get(str(h), f"next {h} days"))
    ax[0].set_ylabel(f"log10(selected / best error), eps {eps}")
    ax[0].legend(fontsize=7)
    _save(fig, "v3_regret_vs_origin.png")


def fig_v4_regret_summary(reg: pd.DataFrame):
    """Median regret over post-peak and pre-peak origins, per criterion, horizon and eps."""
    reg = reg.assign(phase=np.where(reg.te > PEAK_DAY, "post-peak (26-45)", "pre/at peak (15-25)"))
    fig, ax = plt.subplots(len(EPS), 2, figsize=(12, 3.6 * len(EPS)), squeeze=False)
    for i, eps in enumerate(EPS):
        for j, phase in enumerate(("post-peak (26-45)", "pre/at peak (15-25)")):
            e = reg[(reg.eps == eps) & (reg.phase == phase)]
            tab = e.groupby(["h", "criterion"]).regret.median().unstack().reindex(columns=CRITERIA)
            tab = tab.reindex([str(h) for h in HCOLS])
            tab.plot.bar(ax=ax[i, j], color=[CRIT_COLORS[c] for c in CRITERIA], legend=(i == 0 and j == 0))
            ax[i, j].set(title=f"{phase}, eps {eps}", xlabel="horizon", ylabel="median log10 regret")
            ax[i, j].tick_params(axis="x", rotation=0)
    _save(fig, "v4_regret_summary.png")


def fig_v5_ensembles(ens: pd.DataFrame):
    """Plain vs validity-restricted ensemble median forecast, and the best single fit."""
    eps = EPS[0]
    fig, ax = plt.subplots(1, len(HCOLS), figsize=(4.5 * len(HCOLS), 3.8), sharey=True)
    for a, h in zip(ax, HCOLS):
        e = ens[(ens.eps == eps) & (ens.h == str(h))]
        a.plot(e.te, e.plain, "o-", ms=3, color="grey", label="ensemble median (all)")
        a.plot(e.te, e.valid, "s-", ms=3, color=CRIT_COLORS["V"], label="ensemble median (lowest-V 20%)")
        a.plot(e.te, e.oracle, "^-", ms=3, color=CRIT_COLORS["agreement"], label="best single fit (hindsight)")
        a.axvline(PEAK_DAY, color="grey", ls=":", lw=1)
        a.set(yscale="log", xlabel="train_end", title={"to99": "to day 99"}.get(str(h), f"next {h} days"))
    ax[0].set_ylabel(f"forecast relative RMSE, eps {eps}")
    ax[0].legend(fontsize=7)
    _save(fig, "v5_ensembles.png")


# ------------------------------------------------------------------------------------------- #
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC / "summary_raw.csv")
    traj = dict(np.load(SRC / "trajectories.npz"))
    assert len(df) == len(traj["te"]) and (df.te.to_numpy() == traj["te"]).all()

    df = score_runs(df, traj)
    best = df.groupby("te").final.transform("min")
    for k, eps in enumerate(EPS):
        df[f"in_set_{k}"] = (df.final <= (1 + eps) * best) & df.admissible
    df.to_csv(OUT / "scores.csv", index=False)

    tau, reg, ens, sets = evaluate(df, traj)
    tau.to_csv(OUT / "tau.csv", index=False)
    reg.to_csv(OUT / "regret.csv", index=False)
    ens.to_csv(OUT / "ensembles.csv", index=False)
    sets.to_csv(OUT / "sets.csv", index=False)

    fig_v1_sets(sets, df)
    fig_v2_tau(tau)
    fig_v3_regret(reg)
    fig_v4_regret_summary(reg)
    fig_v5_ensembles(ens)

    pd.set_option("display.width", 220)
    print(f"inadmissible fits: {int((~df.admissible).sum())} of {len(df)}")
    print("\nset sizes (median over origins):", sets.groupby("eps").n_set.median().to_dict(),
          " share V=0:", sets.groupby("eps").share_V0.median().round(2).to_dict())
    phase = np.where(tau.te > PEAK_DAY, "post", "pre")
    print("\nmedian Kendall tau(V, error) by variant / eps / phase / horizon (tau > 0: valid forecast better):")
    print(tau.assign(phase=phase).groupby(["variant", "eps", "phase", "h"]).tau.median().unstack().round(2).to_string())
    rphase = np.where(reg.te > PEAK_DAY, "post", "pre")
    print("\nmedian log10 regret by criterion / eps / phase / horizon (0 = picks the best):")
    print(reg.assign(phase=rphase).groupby(["eps", "phase", "criterion", "h"]).regret.median().unstack().round(2).to_string())
    ephase = np.where(ens.te > PEAK_DAY, "post", "pre")
    print("\nensembles, median log10(error / best single):")
    e = ens.assign(phase=ephase, plain=np.log10(ens.plain / ens.oracle), valid=np.log10(ens.valid / ens.oracle))
    print(e.groupby(["eps", "phase", "h"])[["plain", "valid"]].median().round(2).to_string())
    print(f"\nfigures: {FIG}")


if __name__ == "__main__":
    main()
