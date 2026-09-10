"""
Generate the compartment-dynamics figures used in Section "ODE Priors" of
documents/node_guide.tex.

One PDF per prior, written to documents/figures/<name>.pdf.

Want a simple graph showing the dynamics of the priors

 Where a parameter plays the same role in two models it is kept equal, so
the family still reads coherently: the common backbone is the standard textbook
presentation beta=0.5, gamma=0.1 (=> R0 = 5) with N = 500 and one index case.

Parameters are built with FixedConstant so the figures are exactly reproducible;
the configs in configs/priors/ use BoundedConstant / GeneralizedLogistic, which are
randomly initialised and therefore unsuitable for an illustration.

Usage:
    uv run python scripts/plot_prior_dynamics.py
"""
import sys
from pathlib import Path

# This script lives in scripts/, so the project root (which exposes the `src` package)
# is not on sys.path when run as `python scripts/plot_prior_dynamics.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import diffrax as dfx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.priors.kinetic_params import FixedConstant
from src.priors import (
    PriorSi, PriorSis, PriorSir, PriorSirs, PriorSiar,
    PriorSeis, PriorSeir, PriorSeirs, PriorSeiar, PriorSepiar,
)

# --------------------------------------------------------------------------- #
# Shared backbone
# --------------------------------------------------------------------------- #
N       = 500.0    # total population
T_SCALE = 1.0
I0      = 1.0      # single index case, seeded in the earliest infected compartment

BETA     = 0.5     # transmission rate            -> R0 = beta/gamma = 5
GAMMA    = 0.1     # recovery rate                -> infectious period 10 d
SIGMA    = 0.2     # latent progression rate      -> latent period      5 d
OMEGA    = 0.05    # waning immunity rate         -> immunity          20 d
PROB_SYM = 0.6     # fraction becoming symptomatic
BETA_A   = 0.25    # asymptomatics half as transmissible as symptomatics

# Per-model deviations from the backbone, each earning its place:
GAMMA_A  = 0.2     # SIAR/SEIAR: asymptomatics clear in 5 d, not 10, so A separates
                   # visibly from I instead of tracking it
KAPPA    = 0.2     # SEPIAR: presymptomatic period 5 d. A peak's height scales with
                   # its residence time 1/kappa, so shortening this *shrinks* P --
                   # matching it to sigma keeps P legible next to E.

# Compartment colours, matching the TikZ palette of Figure 1 in node_guide.tex.
COLOURS = {
    "S": "tab:blue",
    "E": "tab:orange",
    "P": "tab:brown",
    "I": "tab:red",
    "A": "tab:purple",
    "R": "tab:green",
}

FULL_NAME = {
    "S": "Susceptible",
    "E": "Exposed",
    "P": "Presymptomatic",
    "I": "Infected",
    "A": "Asymptomatic",
    "R": "Removed",
}

OUT_DIR = Path(__file__).resolve().parent.parent / "documents" / "figures"


def const(value: float, key: jax.Array) -> FixedConstant:
    """A non-trainable kinetic parameter fixed to `value`."""
    return FixedConstant(t_scale=T_SCALE, key=key, value=value)


def build_priors() -> dict[str, tuple]:
    """
    name -> (prior, z0, t_end, feature)

    One parameter set per prior. z0 seeds a single index case into the earliest
    infected compartment (E if the model has one, else I), so every epidemic starts
    from the same seed and the curves stay comparable. t_end is chosen per model to
    frame its characteristic feature without leaving dead space at the right edge.
    """
    k = jax.random.PRNGKey(0)
    b, g, s, o, p, bA, gA, kp = (
        const(BETA, k), const(GAMMA, k), const(SIGMA, k), const(OMEGA, k),
        const(PROB_SYM, k), const(BETA_A, k), const(GAMMA_A, k), const(KAPPA, k),
    )
    base = {"N": N, "t_scale": T_SCALE, "key": k}

    return {
        # beta only: SI has no dimensionless group at all, beta just sets the speed.
        "si": (
            PriorSi(**base, beta_model=b),
            [N - I0, I0], 30.0,
            "monotone saturation to N; no peak, nothing removes infectives"),

        # R0 = 5 fixes the plateau at I* = N(1 - 1/R0) = 400.
        "sis": (
            PriorSis(**base, beta_model=b, gamma_model=g),
            [N - I0, I0], 30.0,
            "endemic plateau at I* = 400; S never reaches 0"),

        "sir": (
            PriorSir(**base, beta_model=b, gamma_model=g),
            [N - I0, I0, 0.0], 60.0,
            "single wave, burnout to I -> 0"),

        # Same beta/gamma as SIR so the ONLY difference is waning: I settles at 133
        # instead of dying out.
        "sirs": (
            PriorSirs(**base, beta_model=b, gamma_model=g, omega_model=o),
            [N - I0, I0, 0.0], 60.0,
            "overshoot then settle at I* = 133, vs SIR's I -> 0"),

        # gamma_A > gamma_I so A peaks lower and earlier than I.
        "siar": (
            PriorSiar(**base, beta_I_model=b, beta_A_model=bA,
                      gamma_I_model=g, gamma_A_model=gA, prob_sym_model=p),
            [N - I0, I0, 0.0, 0.0], 80.0,
            "I and A diverge: A less transmissible and clears faster"),

        "seis": (
            PriorSeis(**base, beta_model=b, gamma_model=g, sigma_model=s),
            [N - I0, I0, 0.0], 70.0,
            "latent delay plus endemic plateau in both E and I"),

        # Same beta/gamma as SIR: the visible difference is the delay and the E curve
        # peaking ahead of I.
        "seir": (
            PriorSeir(**base, beta_model=b, gamma_model=g, sigma_model=s),
            [N - I0, I0, 0.0, 0.0], 100.0,
            "E peaks before I -- the latent lag; peak later than SIR"),

        "seirs": (
            PriorSeirs(**base, beta_model=b, gamma_model=g,
                       sigma_model=s, omega_model=o),
            [N - I0, I0, 0.0, 0.0], 120.0,
            "latent lag and endemic settling combined"),

        # Same split as SIAR but fed from E, so all infections pass through E first.
        "seiar": (
            PriorSeiar(**base, beta_I_model=b, beta_A_model=bA,
                       gamma_I_model=g, gamma_A_model=gA,
                       sigma_model=s, prob_sym_model=p),
            [N - I0, I0, 0.0, 0.0, 0.0], 100.0,
            "split occurs out of E (incubation), not at incidence as in SIAR"),

        "sepiar": (
            PriorSepiar(**base, beta_I_model=b, beta_A_model=bA, beta_P_model=b,
                        kappa_model=kp, sigma_model=s,
                        gamma_I_model=g, gamma_A_model=gA, prob_sym_model=p),
            [N - I0, I0, 0.0, 0.0, 0.0, 0.0], 100.0,
            "four-stage cascade E -> P -> (I, A) with sequential peaks"),
    }


def solve(prior, z0: list[float], t_end: float):
    """Integrate the prior on [0, t_end]. Same solver settings as gen_synth_from_prior.py."""
    ts = jnp.linspace(0.0, t_end, 601, dtype=jnp.float32)
    sol = dfx.diffeqsolve(
        dfx.ODETerm(prior.derivs),
        dfx.Tsit5(),
        t0=0.0,
        t1=float(t_end),
        dt0=0.1,
        y0=jnp.asarray(z0, dtype=jnp.float32),
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-10),
        max_steps=1_000_000,
    )
    return ts, sol.ys


def check(name: str, prior, ts, ys) -> None:
    """Fail loudly rather than emit a bad figure."""
    assert bool(jnp.all(jnp.isfinite(ys))), f"{name}: non-finite trajectory"
    assert float(jnp.min(ys)) > -1e-3, f"{name}: negative compartment {float(jnp.min(ys)):.3e}"

    dev = float(jnp.max(jnp.abs(jnp.sum(ys, axis=-1) - N)))
    assert dev < 1e-2 * N, f"{name}: mass not conserved, max |sum(z) - N| = {dev:.3e}"

    names = list(prior.state_names)
    inf = ys[:, names.index("I")]
    peak_i = int(jnp.argmax(inf))
    print(f"  {name:8s} N dev {dev:.2e}   "
          f"peak I = {float(inf[peak_i]):6.1f} at t = {float(ts[peak_i]):5.1f}   "
          f"final I = {float(inf[-1]):6.1f}")


def plot(name: str, prior, ts, ys, compact: bool = False) -> Path:
    """
    Write <name>.pdf (full text width) or <name>_compact.pdf (side-by-side with a
    TikZ compartment diagram).

    The compact variant is REGENERATED at its display size rather than scaled down in
    LaTeX: matplotlib bakes font sizes in at save time, so a \\includegraphics that
    shrinks the full-width figure to fit half a line would render the labels at ~4pt.
    """
    figsize, label_fs, tick_fs, legend_fs, lw = (
        ((3.8, 2.9), 8, 7, 6, 1.4) if compact else ((6.5, 3.2), 10, 9, 8, 1.8)
    )
    fig, ax = plt.subplots(figsize=figsize)

    for i, s in enumerate(prior.state_names):
        ax.plot(ts, ys[:, i],
                color=COLOURS[s], linewidth=lw,
                # the full name does not fit beside a diagram
                label=s if compact else f"{s} ({FULL_NAME[s]})")

    ax.set_xlabel("time (days)", fontsize=label_fs)
    ax.set_ylabel("individuals", fontsize=label_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.set_xlim(float(ts[0]), float(ts[-1]))
    ax.set_ylim(0, N * 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=legend_fs, framealpha=0.9,
              handlelength=1.2, borderpad=0.3, labelspacing=0.25)
    fig.tight_layout(pad=0.4)

    out = OUT_DIR / (f"{name}_compact.pdf" if compact else f"{name}.pdf")
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"N = {N:.0f}, beta = {BETA}, gamma = {GAMMA} (R0 = {BETA/GAMMA:.0f}), "
          f"sigma = {SIGMA}, omega = {OMEGA}, kappa = {KAPPA}, prob_sym = {PROB_SYM}\n")

    for name, (prior, z0, t_end, feature) in build_priors().items():
        ts, ys = solve(prior, z0, t_end)
        check(name, prior, ts, ys)
        plot(name, prior, ts, ys, compact=False)
        plot(name, prior, ts, ys, compact=True)
        print(f"           {feature}")

    print(f"\nWrote {2 * len(build_priors())} figures -> {OUT_DIR}"
          f"\n  <name>.pdf         full text width"
          f"\n  <name>_compact.pdf side-by-side with a compartment diagram")


if __name__ == "__main__":
    main()
