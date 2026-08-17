"""
Parameter-correcting is not always process-correcting e.g. SIAR.

SIAR has a para affecting two processes;
Its process  vector is

    (incidence_p, incidence_notp, recovery_I, recovery_A)

with no separate incidence_tot entry -- the total is formed internally and split
immediately by the symptomatic fraction p:

    incidence_p    =      p  * (beta_I*S*I + beta_A*S*A)/N
    incidence_notp = (1 - p) * (beta_I*S*I + beta_A*S*A)/N

So beta_I feeds *both* branches. Correcting it rescales both, leaving the realised
symptomatic fraction incidence_p / (incidence_p + incidence_notp) equal to p.
Correcting the incidence_p process alone scales one branch, so that fraction moves.

This script evaluates both constructions at one (t, z) with the *same* network output,
so the comparison is exact arithmetic -- no training, no optimiser, no seeds.

Usage:
    python scripts/para_v_process_ude.py
"""
import sys
from pathlib import Path

# This script lives in scripts/, so the project root (which exposes the `src` package)
# is not on sys.path when run as `python scripts/para_v_process_ude.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import equinox as eqx

from src.models.ude import UDE
from src.priors.siar import PriorSiar
from src.priors.kinetic_params import FixedConstant


class ConstantNN(eqx.Module):
    """
    Deterministic stand-in for the correction network: ignores its input and always
    returns the same value. Both constructions then receive an identical m_theta, so
    any difference between them comes from the construction and not the network.
    """
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


def build_prior(pop, t_scale=1.0):
    """
    SIAR prior with fixed kinetic values, so every number printed below can be
    checked by hand.

    FixedConstant also keeps this clear of a separate issue: the BoundedConstant used
    in configs/priors/siar.yaml holds beta_I in (0.05, 2.0), and a perturbative
    correction has no way to respect that bound.
    """
    key = jax.random.PRNGKey(0)

    def fixed(value):
        return FixedConstant(t_scale=t_scale, key=key, value=value)

    return PriorSiar(
        N=pop,
        t_scale=t_scale,
        key=key,
        beta_I_model=fixed(1.0),
        beta_A_model=fixed(0.5),
        gamma_I_model=fixed(0.2),
        gamma_A_model=fixed(0.1),
        prob_sym_model=fixed(0.6),
    )


def build_ude(prior, pop, level, active_idx, m_theta, interaction_type="perturbative"):
    """
    A UDE wrapped around `prior` with one active correction index.

    UDE is a frozen equinox Module, and its __init__ wants SeriesData, a DataScaler
    and prediction configs that play no part here. object.__new__ makes an instance
    without running __init__ at all, and object.__setattr__ writes the fields past the
    frozen-dataclass check. Same approach as tests/test_ude_parameter_level.py.
    """
    ude = object.__new__(UDE)
    for name, val in [
        ("prior", prior),
        ("N", pop),
        ("nn_raw", (ConstantNN(jnp.asarray(m_theta)),)),
        ("active_idx", (active_idx,)),
        ("active_alpha", (1.0,)),
        ("interaction_level", level),
        ("interaction_type", interaction_type),
        ("nn_input_mode", "full_state"),
        ("autonomous", False),
    ]:
        object.__setattr__(ude, name, val)
    return ude


def print_siar():
    """The SIAR model, so the numbers below can be read without opening src/priors/."""
    print("             p * (beta_I*I + beta_A*A)/N        gamma_I")
    print("    S ------------------------------------> I ------------> R")
    print("     \\                                                      ^")
    print("      \\   (1-p) * (beta_I*I + beta_A*A)/N       gamma_A     |")
    print("       ------------------------------------> A -------------")
    print()
    print("  I symptomatic, A asymptomatic. Both drive transmission out of S,")
    print("  and p splits the resulting new infections between them.")
    print()
    print("  processes")
    print("    incidence_p     =      p  * (beta_I*S*I + beta_A*S*A)/N      S -> I")
    print("    incidence_notp  = (1 - p) * (beta_I*S*I + beta_A*S*A)/N      S -> A")
    print("    recovery_I      = gamma_I * I                                I -> R")
    print("    recovery_A      = gamma_A * A                                A -> R")
    print()
    print("  derivatives")
    print("    dS = -(incidence_p + incidence_notp)")
    print("    dI =   incidence_p    - recovery_I")
    print("    dA =   incidence_notp - recovery_A")
    print("    dR =   recovery_I     + recovery_A")
    print()
    print("  observable: incidence_p, the symptomatic arrivals S -> I")
    print()


def symptomatic_fraction(processes):
    """
    Fraction of new infections that become symptomatic:

        incidence_p / (incidence_p + incidence_notp)

    In the uncorrected prior this is exactly prob_sym. Whether a correction leaves it
    at prob_sym is the whole point of the comparison.
    """
    return float(processes[0] / (processes[0] + processes[1]))


def report(label, process_names, base, corrected):
    """Prior processes against corrected processes, plus the split they imply."""
    print(f"  {label}")
    for name, before, after in zip(process_names, base, corrected):
        print(f"      {name:<18} {float(before):10.4f}  ->  {float(after):10.4f}")
    print(f"      {'incidence total':<18} {float(base[0] + base[1]):10.4f}"
          f"  ->  {float(corrected[0] + corrected[1]):10.4f}")
    print(f"      {'symptomatic frac':<18} {symptomatic_fraction(base):10.4f}"
          f"  ->  {symptomatic_fraction(corrected):10.4f}")
    print()


def main():
    pop = 1000.0
    prior = build_prior(pop)

    t = jnp.asarray(0.0)
    z = jnp.asarray([900.0, 50.0, 40.0, 10.0])   # S, I, A, R
    m_theta = 0.5                                 # same network output for both arms

    # process order as returned by PriorSiar.base_flows
    process_names = ("incidence_p", "incidence_notp", "recovery_I", "recovery_A")
    param_names = prior.kinetic_parameter_names

    # beta_I is the first kinetic parameter and feeds both incidence branches;
    # incidence_p is the first process and feeds only one.
    base = jnp.stack(prior.base_flows(t, z))
    ude_para = build_ude(prior, pop, "parameter", 0, m_theta)
    ude_process = build_ude(prior, pop, "flow", 0, m_theta)

    processes_para = jnp.stack(ude_para.modulated_flows(t, z))
    processes_process = jnp.stack(ude_process.modulated_flows(t, z))

    print()
    print("SIAR: parameter-correcting vs process-correcting")
    print("=" * 62)
    print()
    print_siar()
    print("-" * 62)
    print(f"  state S,I,A,R = {[float(v) for v in z]},  N = {pop:.0f}")
    print("  kinetic parameters at t=0:")
    for name, val in prior.kinetic_parameters.items():
        print(f"    {name}: {float(val):.4f}")
    print(f"  perturbative correction, alpha = 1, m_theta = {m_theta}")
    print("=" * 62)
    print()

    report(f"parameter level -- corrects {param_names[0]} (feeds BOTH branches)",
           process_names, base, processes_para)
    report(f"process level   -- corrects {process_names[0]} (feeds ONE branch)",
           process_names, base, processes_process)

    prob_sym = float(prior.prob_sym_model(t))
    print("-" * 62)
    print(f"  prior symptomatic fraction p         = {prob_sym:.4f}")
    for label, processes in ((param_names[0], processes_para),
                             (process_names[0], processes_process)):
        frac = symptomatic_fraction(processes)
        moved = "unchanged" if abs(frac - prob_sym) < 1e-6 else "CHANGED"
        print(f"  fraction after correcting {label:<15} = {frac:.4f}   {moved}")
    print()
    print("  Correcting beta_I rescales both branches, so the split is untouched.")
    print("  Correcting incidence_p rescales one branch, so the split moves.")
    print("  Same rank-one budget, different mechanistic hypothesis.")
    print()


if __name__ == "__main__":
    main()
