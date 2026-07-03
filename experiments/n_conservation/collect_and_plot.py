"""
Collect the N-conservation experiment runs and produce the paper figures.

For each construction-type arm (flow / deriv / parameter, plus the repair arm) this
loads the saved run `.npz`, recomputes N(t) = sum of compartments from `compartments_raw`
(physical units), and makes:

    fig1_conservation.png  - N(t) for every arm on one axis, vs the true (constant) N.
    fig2_fit.png           - observed daily new cases vs each arm's prediction.
    fig3_correction.png    - each arm's learned NN correction vs its base quantity.

Usage:
    # auto-discover the most recent nconservation* runs under outputs/ and multirun/
    uv run python experiments/n_conservation/collect_and_plot.py

    # or point at specific result files
    uv run python experiments/n_conservation/collect_and_plot.py path/to/a_results.npz ...
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "figures"

# nice display order + labels keyed by architecture name
ARM_ORDER = ["pure_prior", "ude_parameter", "ude_flow", "ude_derivs"]
ARM_LABEL = {
    "pure_prior":    "pure SIR prior (no NN)",
    "ude_parameter": "parameter-correcting",
    "ude_flow":      "process-correcting",
    "ude_derivs":    "derivative-correcting",
}


def discover_runs() -> list[Path]:
    """Most-recent results .npz per (preset, architecture) under outputs/ and multirun/."""
    candidates: list[Path] = []
    for base in ("outputs", "multirun"):
        candidates += list((ROOT / base).rglob("nconservation*_results.npz"))
    # key by filename stem (preset_arch_results) -> keep newest by mtime
    latest: dict[str, Path] = {}
    for p in candidates:
        key = p.name
        if key not in latest or p.stat().st_mtime > latest[key].stat().st_mtime:
            latest[key] = p
    return sorted(latest.values())


def arm_key(npz_path: Path) -> str:
    """Extract architecture name (and mark repair) from a results filename."""
    name = npz_path.name.replace("_results.npz", "")
    repair = name.startswith("nconservation_repair")
    for arch in ARM_ORDER:
        if arch in name:
            return f"{arch}+repair" if repair else arch
    return name


def load(npz_path: Path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["_path"] = npz_path
    return out


def n_of_t(run: dict) -> np.ndarray:
    return np.asarray(run["compartments_raw"]).sum(axis=1)


def cutoff_time(runs: dict) -> float | None:
    """Train/forecast split time (end of training window), read from any run."""
    for r in runs.values():
        if "time/split_time" in r:
            return float(np.asarray(r["time/split_time"]).ravel()[0])
    return None


def add_cutoff(ax, cutoff: float | None, label: bool = True) -> None:
    """Dashed vertical line marking the end of the training window."""
    if cutoff is None:
        return
    ax.axvline(cutoff, ls="--", c="0.4", lw=1.3,
               label=(f"train cutoff (t = {cutoff:.0f})" if label else None))


def main(argv: list[str]) -> None:
    paths = [Path(a) for a in argv] or discover_runs()
    if not paths:
        print("No nconservation*_results.npz found. Run the presets first (see run.sh).")
        sys.exit(1)

    runs: dict[str, dict] = {}
    for p in paths:
        runs[arm_key(p)] = load(p)

    # Each arm trains its own free initial condition, so the conserved reference is
    # per-arm (N(0)); the compartments live in the model's internal scaled units, not
    # physical counts. The meaningful, comparable quantity is therefore the RELATIVE
    # deviation N(t)/N(0) - 1: ~0 for mass-conserving construction types, drifting for
    # the derivative-correcting one.
    print("Loaded arms (conservation violation = max|N(t)/N(0) - 1|):")
    for k, r in runs.items():
        Nt = n_of_t(r)
        viol = float(np.max(np.abs(Nt / Nt[0] - 1.0)))
        print(f"  {k:22s} <- {r['_path'].relative_to(ROOT)}  |  violation = {viol:.3e}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    order = [k for k in ARM_ORDER if k in runs] + \
            [k for k in runs if k not in ARM_ORDER]
    cutoff = cutoff_time(runs)

    # --- fig 1: population conservation (relative deviation from N(0)) --------
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in order:
        r = runs[k]
        ts = np.asarray(r["ts_raw"])
        Nt = n_of_t(r)
        rel = 100.0 * (Nt / Nt[0] - 1.0)
        base = k.replace("+repair", "")
        lbl = ARM_LABEL.get(base, base) + (" + conservation penalty" if "repair" in k else "")
        ax.plot(ts, rel, lw=2, label=lbl)
    ax.axhline(0.0, ls="--", c="k", lw=1.2, label="conserved (N constant)")
    add_cutoff(ax, cutoff)
    ax.set(xlabel="Time index",
           ylabel="Population drift  100·(N(t)/N(0) − 1)   [%]",
           title="Population conservation across UDE construction types")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_conservation.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig1_conservation.png'}")

    # --- fig 2: fit to daily new cases ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    r0 = runs[order[0]]
    ax.plot(np.asarray(r0["ts_raw"]), np.asarray(r0["y_raw"]), "k.", ms=5, label="observed new cases")
    for k in order:
        r = runs[k]
        base = k.replace("+repair", "")
        lbl = ARM_LABEL.get(base, base) + (" + penalty" if "repair" in k else "")
        ax.plot(np.asarray(r["ts_raw"]), np.asarray(r["preds_raw"]), lw=2, label=lbl)
    add_cutoff(ax, cutoff)
    ax.set(xlabel="Time index", ylabel="Daily new cases", title="Fit to daily new cases")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_fit.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig2_fit.png'}")

    # --- fig 3: learned correction vs base quantity --------------------------
    have_corr = [k for k in order if "correction_traj" in runs[k]]
    if have_corr:
        fig, axes = plt.subplots(1, len(have_corr), figsize=(5 * len(have_corr), 4), squeeze=False)
        for ax, k in zip(axes[0], have_corr):
            r = runs[k]
            ts = np.asarray(r["ts_raw"])
            corr = np.asarray(r["correction_traj"])
            labels = [str(x) for x in np.asarray(r["correction_labels"]).ravel()]
            for j in range(corr.shape[1]):
                ax.plot(ts, corr[:, j], label=f"NN correction [{labels[j] if j < len(labels) else j}]")
            base = k.replace("+repair", "")
            add_cutoff(ax, cutoff)
            ax.set_title(ARM_LABEL.get(base, base))
            ax.set(xlabel="Time index", ylabel="learned correction")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.4)
        fig.suptitle("Learned NN corrections")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_correction.png", dpi=200)
        print(f"wrote {FIG_DIR / 'fig3_correction.png'}")

    # --- fig 4: compartment dynamics S/I/R per arm ---------------------------
    fig, axes = plt.subplots(1, len(order), figsize=(5 * len(order), 4), squeeze=False)
    state_names = ["S", "I", "R"]
    for ax, k in zip(axes[0], order):
        r = runs[k]
        ts = np.asarray(r["ts_raw"])
        comp = np.asarray(r["compartments_raw"])
        for i in range(comp.shape[1]):
            name = state_names[i] if i < len(state_names) else f"z{i}"
            ax.plot(ts, comp[:, i], lw=2, label=name)
        ax.plot(ts, comp.sum(axis=1), "k--", lw=1.2, alpha=0.7, label="N")
        base = k.replace("+repair", "")
        add_cutoff(ax, cutoff)
        ax.set_title(ARM_LABEL.get(base, base) + (" + penalty" if "repair" in k else ""))
        ax.set(xlabel="Time index", ylabel="compartment (scaled)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.4)
    fig.suptitle("Compartment dynamics (dashed = total N)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_compartments.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig4_compartments.png'}")

    plt.close("all")


if __name__ == "__main__":
    main(sys.argv[1:])
