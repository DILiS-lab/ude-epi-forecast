"""
Collect the N-conservation experiment runs and produce the paper figures.

For each construction-type arm (flow / deriv / parameter, plus the repair arm) this
loads the saved run `.npz`, recomputes N(t) = sum of compartments from `compartments_raw`
(physical units), and makes:

    fig1_conservation.png  - N(t) for every arm on one axis, vs the true (constant) N.
    fig2_fit.png           - observed daily new cases vs each arm's prediction.
    fig3_correction.png    - each arm's learned NN correction vs its base quantity.
    fig4_compartments.png  - S/I/R (and total N) trajectories per arm.
    fig5_raw_correction.png - raw (dimensionless) NN output, one axis per arm (fig3 layout);
                              process/parameter land on the same curve (sigma/beta*I).

Usage:
    # requires explicit result-file paths (see run.sh, which points at the fixed
    # multirun/nconservation and outputs/nconservation_repair directories those
    # presets write to):
    uv run python experiments/n_conservation/collect_and_plot.py path/to/a_results.npz ...
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "figures"

# This script lives two levels below the project root, so `src` isn't importable
# without adding the root to sys.path (same fix as scripts/gen_synth_from_prior.py).
sys.path.insert(0, str(ROOT))
import jax                                     # noqa: E402
import jax.numpy as jnp                        # noqa: E402
import diffrax as dfx                          # noqa: E402
from src.priors.sir_quad import PriorSirQuad   # noqa: E402
from src.priors.kinetic_params import FixedConstant  # noqa: E402

# Shared plot styling. No figure-level titles anywhere (axis titles only, and only
# where multiple axes need to be told apart); no fontsize overrides (always default).
FIG_HEIGHT = 4          # inches, every figure
SINGLE_AXIS_WIDTH = 6   # inches, figures with exactly one axis (fig1, fig2)
FIG3_WIDTH = 16         # inches
FIG4_WIDTH = 20         # inches
XLABEL = "Time (days)"

# nice display order + labels keyed by architecture name
ARM_ORDER = ["pure_prior", "ude_parameter", "ude_flow", "ude_derivs"]
ARM_LABEL = {
    "pure_prior":    "pure SIR prior (no NN)",
    "ude_parameter": "parameter-correcting",
    "ude_flow":      "process-correcting",
    "ude_derivs":    "derivative-correcting",
}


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


def physical_correction(run: dict, arm_base: str) -> tuple[np.ndarray, np.ndarray]:
    """
    correction_traj is the raw NN output m_theta(t) -- under the perturbative
    interaction (`q -> q*(1+alpha*NN)`, alpha=1 for every active index in this
    experiment) that's a dimensionless *fraction*, not an absolute delta in the
    base quantity's own units. The actual physical amount added is
    base_physical * raw_NN (elementwise); base_values_traj/correction_traj
    themselves are evaluated on the model's internal N_model-scaled state (sol.ys),
    so base_values_traj needs the same y_scale conversion compartments_raw does
    for flow/derivs levels (parameter-level base is already a physical per-day
    rate, no scaling needed).
    """
    raw_nn = np.asarray(run["correction_traj"])
    base = np.asarray(run["base_values_traj"])
    if arm_base != "ude_parameter":
        y_scale = float(np.asarray(run["y_scale"]).ravel()[0])
        base = base * y_scale
    return base * raw_nn, base


def ground_truth_compartments(ts: np.ndarray) -> np.ndarray:
    """
    True S/I/R trajectory the synthetic data was generated from: SIR + the quadratic
    sigma/N*S*I^2 term, integrated with the exact parameters in
    configs/priors/sir_quad.yaml / configs/scripts/gen_prior.yaml
    (N=10000, z0=[9999,1,0], beta=0.34, gamma=0.18, sigma=5e-5). Evaluated once, at
    the same time points as the runs, and reused as a dotted reference line on every
    fig4 axis.
    """
    key = jax.random.PRNGKey(0)
    prior = PriorSirQuad(
        N=10000.0, t_scale=1.0, key=key,
        beta_model=FixedConstant(t_scale=1.0, key=key, value=0.34),
        gamma_model=FixedConstant(t_scale=1.0, key=key, value=0.18),
        sigma_model=FixedConstant(t_scale=1.0, key=key, value=0.00005),
    )
    ts_j = jnp.asarray(ts, dtype=jnp.float32)
    sol = dfx.diffeqsolve(
        dfx.ODETerm(prior.derivs), dfx.Tsit5(),
        t0=float(ts_j[0]), t1=float(ts_j[-1]), dt0=0.5,
        y0=jnp.array([9999.0, 1.0, 0.0], dtype=jnp.float32),
        saveat=dfx.SaveAt(ts=ts_j),
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-8),
        max_steps=100_000,
    )
    return np.asarray(sol.ys)


def ground_truth_correction_targets(ts: np.ndarray, labels: list[str]) -> dict[str, np.ndarray]:
    """
    The exact correction each NN was supposed to learn, evaluated along the true
    generator trajectory. The only thing missing from the plain-SIR prior is the
    quadratic term quad(t) = (sigma/N) * S_true(t) * I_true(t)^2 (see
    src/priors/sir_quad.py), which enters the true dynamics as
        true incidence = base incidence + quad(t)
        dS_true = base dS - quad(t),   dI_true = base dI + quad(t)
    so the ideal target is +-quad(t) depending on which quantity a given UDE
    corrects (flow_0/S/I), or, for the parameter-level UDE, the additive shift to
    beta that reproduces the same true incidence: sigma * I_true(t) (solving
    beta' * S*I/N = beta*S*I/N + quad(t) for beta' - beta).
    """
    truth = ground_truth_compartments(ts)
    S_true, I_true = truth[:, 0], truth[:, 1]
    sigma, N = 0.00005, 10000.0
    quad = (sigma / N) * S_true * I_true**2
    targets = {"flow_0": quad, "beta": sigma * I_true, "S": -quad, "I": quad}
    return {lbl: targets[lbl] for lbl in labels if lbl in targets}


def ground_truth_raw_targets(ts: np.ndarray, labels: list[str]) -> dict[str, np.ndarray]:
    """
    The ideal *raw* (dimensionless) multiplier each NN should output, i.e. the fig3
    target divided by the base quantity that target is injected into. This is the
    quantity that makes the process- and parameter-level constructions provably
    equivalent -- both reduce to the same fraction:

        process   (base = phi = beta/N*S*I):  quad / phi   = (sigma/N*S*I^2)/(beta/N*S*I) = sigma/beta * I
        parameter (base = beta):              (sigma*I)/beta                              = sigma/beta * I

    So both arms should learn the identical function sigma/beta*I; fig3's differing
    scales are entirely the base quantities (phi/beta = S*I/N ~ 1e2-1e3), not the
    learned correction. No target is defined for the derivative-level arm's S/I
    outputs: their base (the assembled dS/dI) passes through zero near the peak, so
    the required multiplier is singular there -- itself a symptom of that construction.
    """
    truth = ground_truth_compartments(ts)
    I_true = truth[:, 1]
    sigma, beta = 0.00005, 0.34
    frac = (sigma / beta) * I_true
    targets = {"flow_0": frac, "beta": frac}
    return {lbl: targets[lbl] for lbl in labels if lbl in targets}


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
    if not argv:
        print("Usage: collect_and_plot.py path/to/a_results.npz ... (see run.sh)")
        sys.exit(1)
    paths = [Path(a).resolve() for a in argv]

    runs: dict[str, dict] = {}
    for p in paths:
        runs[arm_key(p)] = load(p)

    # compartments_raw is now in true physical units (target_scaler.inverse_transform
    # applied to sol.ys in post_run_analysis.py), so N(t) is a real population count.
    # Each arm still trains its own free initial condition, so the conserved reference
    # is per-arm (N(0)); we report the RELATIVE deviation N(t)/N(0) - 1 so every arm is
    # compared against its own starting population: ~0 for mass-conserving construction
    # types, drifting for the derivative-correcting one.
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
    fig, ax = plt.subplots(figsize=(SINGLE_AXIS_WIDTH, FIG_HEIGHT))
    for k in order:
        r = runs[k]
        ts = np.asarray(r["ts_raw"])
        Nt = n_of_t(r)
        rel = 100.0 * (Nt / Nt[0] - 1.0)
        base = k.replace("+repair", "")
        lbl = "deriv-correcting + penalty" if "repair" in k else ARM_LABEL.get(base, base)
        ax.plot(ts, rel, lw=2, label=lbl)
    ax.axhline(0.0, ls="--", c="k", lw=1.2, label="conserved (N constant)")
    add_cutoff(ax, cutoff)
    ax.set(xlabel=XLABEL, ylabel="Population drift  100·(N(t)/N(0) − 1)   [%]")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_conservation.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig1_conservation.png'}")

    # --- fig 2: fit to daily new cases ---------------------------------------
    fig, ax = plt.subplots(figsize=(SINGLE_AXIS_WIDTH, FIG_HEIGHT))
    r0 = runs[order[0]]
    ax.plot(np.asarray(r0["ts_raw"]), np.asarray(r0["y_raw"]), "k.", ms=5, label="observed new cases")
    for k in order:
        r = runs[k]
        base = k.replace("+repair", "")
        lbl = ARM_LABEL.get(base, base) + (" + penalty" if "repair" in k else "")
        ax.plot(np.asarray(r["ts_raw"]), np.asarray(r["preds_raw"]), lw=2, label=lbl)
    add_cutoff(ax, cutoff)
    ax.set(xlabel=XLABEL, ylabel="Daily new cases")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_fit.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig2_fit.png'}")

    # --- fig 3: learned correction vs base quantity (physical units) ---------
    have_corr = [k for k in order if "correction_traj" in runs[k]]
    if have_corr:
        fig, axes = plt.subplots(1, len(have_corr), figsize=(FIG3_WIDTH, FIG_HEIGHT), squeeze=False)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for ax, k in zip(axes[0], have_corr):
            r = runs[k]
            base_arm = k.replace("+repair", "")
            ts = np.asarray(r["ts_raw"])
            corr, _base_vals = physical_correction(r, base_arm)
            labels = [str(x) for x in np.asarray(r["correction_labels"]).ravel()]
            targets = ground_truth_correction_targets(ts, labels)
            for j in range(corr.shape[1]):
                lbl = labels[j] if j < len(labels) else str(j)
                ax.plot(ts, corr[:, j], color=colors[j], label=f"NN correction [{lbl}]")
                if lbl in targets:
                    ax.plot(ts, targets[lbl], ls=":", alpha=0.5, color=colors[j],
                             label=f"[{lbl}] (true target)")
            add_cutoff(ax, cutoff)
            ax.set_title(ARM_LABEL.get(base_arm, base_arm))
            units = "per-day rate" if base_arm == "ude_parameter" else "people/day"
            ax.set(xlabel=XLABEL, ylabel=f"learned correction ({units})")
            ax.legend()
            ax.grid(True, alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_correction.png", dpi=200)
        print(f"wrote {FIG_DIR / 'fig3_correction.png'}")

    # --- fig 5: raw (dimensionless) NN correction, one axis per arm ------------
    # Same panel layout as fig3, but plotting correction_traj itself -- the raw
    # multiplier m_theta(z) the NN outputs, BEFORE it's multiplied into its (per-arm)
    # base quantity. Under the perturbative rule q*(1+alpha*NN), recovering the missing
    # quad term requires the *same* fraction sigma/beta*I whether it's injected into
    # beta (parameter level) or into the incidence flow (process level) -- see
    # ground_truth_raw_targets. fig3's wildly different y-scales come purely from the
    # different base quantities (beta ~ 1/day vs phi = beta*S*I/N ~ people/day), not
    # from different learned functions; plotted raw, the two arms land on the same curve.
    if have_corr:
        fig, axes = plt.subplots(1, len(have_corr), figsize=(FIG3_WIDTH, FIG_HEIGHT),
                                 sharey=True, squeeze=False)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for ax, k in zip(axes[0], have_corr):
            r = runs[k]
            base_arm = k.replace("+repair", "")
            ts = np.asarray(r["ts_raw"])
            raw_nn = np.asarray(r["correction_traj"])
            labels = [str(x) for x in np.asarray(r["correction_labels"]).ravel()]
            targets = ground_truth_raw_targets(ts, labels)
            for j in range(raw_nn.shape[1]):
                lbl = labels[j] if j < len(labels) else str(j)
                ax.plot(ts, raw_nn[:, j], color=colors[j], label=f"raw NN [{lbl}]")
                if lbl in targets:
                    ax.plot(ts, targets[lbl], ls=":", alpha=0.5, color=colors[j],
                            label=f"[{lbl}] (true target σ/β·I)")
            add_cutoff(ax, cutoff)
            ax.set_title(ARM_LABEL.get(base_arm, base_arm) +
                         (" + penalty" if "repair" in k else ""))
            ax.set(xlabel=XLABEL, ylabel="raw NN output  m_θ(z)  (dimensionless)")
            ax.legend()
            ax.grid(True, alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig5_raw_correction.png", dpi=200)
        print(f"wrote {FIG_DIR / 'fig5_raw_correction.png'}")

    # --- fig 4: compartment dynamics S/I/R per arm ---------------------------
    fig, axes = plt.subplots(1, len(order), figsize=(FIG4_WIDTH, FIG_HEIGHT),
                              sharey=True, squeeze=False)
    state_names = ["S", "I", "R"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    truth = ground_truth_compartments(np.asarray(runs[order[0]]["ts_raw"]))
    for i_ax, (ax, k) in enumerate(zip(axes[0], order)):
        r = runs[k]
        ts = np.asarray(r["ts_raw"])
        comp = np.asarray(r["compartments_raw"])
        for i in range(comp.shape[1]):
            name = state_names[i] if i < len(state_names) else f"z{i}"
            ax.plot(ts, comp[:, i], lw=2, color=colors[i], label=name)
        for i in range(truth.shape[1]):
            name = state_names[i] if i < len(state_names) else f"z{i}"
            ax.plot(ts, truth[:, i], ls=":", alpha=0.5, color=colors[i],
                     label=f"{name} (true)")
        ax.plot(ts, comp.sum(axis=1), ls="-", c="k", lw=1.2, alpha=0.7, label="N")
        base = k.replace("+repair", "")
        add_cutoff(ax, cutoff)
        ax.set_title(ARM_LABEL.get(base, base) + (" + penalty" if "repair" in k else ""))
        ax.set(xlabel=XLABEL, ylabel="people")
        if i_ax == 0:
            ax.legend()
        ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_compartments.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig4_compartments.png'}")

    plt.close("all")


if __name__ == "__main__":
    main(sys.argv[1:])
