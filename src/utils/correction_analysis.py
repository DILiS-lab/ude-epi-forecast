"""
Post-hoc analysis of a UDE's learned correction.

Everything here takes arrays, never a model. The same call works on a run being
analysed in-process and on a `.npz` loaded months later, which is the point:
these are evaluation-stage quantities, not model internals.

The two arrays this module is built around are

    base_values_traj   the uncorrected object at each active index
    correction_traj    the correction actually applied there

and they satisfy `base + correction == corrected` for every construction. So
nothing in here needs to know the interaction level, the link, alpha, or whether
the rule was multiplicative -- which is why these functions can live outside the
model rather than branching on its configuration.

Note on interpreting magnitudes: for a multiplicative construction the
correction is proportional to the object it corrects, so its absolute size
tracks the prior's magnitude as much as the network's behaviour. Prefer
`multiplier` there -- it is dimensionless and equals 1 when the network is doing
nothing. `correction` itself is the natural quantity only for additive
constructions, where both terms share units.
"""
from __future__ import annotations

import numpy as np


EPS = 1e-10


# --- derived trajectories ---------------------------------------------------

def corrected(base, correction):
    """The corrected object: what the integrator actually used."""
    return np.asarray(base) + np.asarray(correction)


def multiplier(base, correction, eps: float = EPS):
    """
    Corrected / base, elementwise.

    Dimensionless, and 1 wherever the network contributes nothing. This is the
    quantity to read for perturbative constructions; it is comparable across
    flows, across runs, and across priors of different magnitude, which the raw
    correction is not.
    """
    base = np.asarray(base)
    return corrected(base, correction) / (base + eps)


def relative_correction(base, correction, eps: float = EPS):
    """|correction| / |base|: how large the correction is relative to what it
    corrects. Equivalent to |multiplier - 1|."""
    base = np.asarray(base)
    return np.abs(np.asarray(correction)) / (np.abs(base) + eps)


# --- variation summaries ----------------------------------------------------

def relative_variation(x, eps: float = EPS) -> dict[str, float]:
    """
    Spread of a 1D trajectory, normalised by its mean magnitude.

    Distinguishes a correction that is genuinely constant from one that only
    looks constant because it is small.
    """
    x = np.asarray(x)
    scale = np.mean(np.abs(x))
    return {
        "mean":    float(np.mean(x)),
        "std":     float(np.std(x)),
        "ptp":     float(np.ptp(x)),
        "rel_std": float(np.std(x) / (scale + eps)),
        "rel_ptp": float(np.ptp(x) / (scale + eps)),
    }


def correction_variation(correction, labels=None, eps: float = EPS) -> dict[str, float]:
    """
    Relative variation of each active correction column.

    Keys are suffixed "_correction_rel_*" rather than "_rel_*" so a deriv-level
    correction named after a state does not collide with that state's own
    variation stats.
    """
    correction = np.asarray(correction)
    if labels is None:
        labels = [f"correction_{i}" for i in range(correction.shape[1])]

    out: dict[str, float] = {}
    for i, name in enumerate(labels):
        stats = relative_variation(correction[:, i], eps)
        out[f"{name}_correction_rel_std"] = stats["rel_std"]
        out[f"{name}_correction_rel_ptp"] = stats["rel_ptp"]
    return out


def state_variation(zs, state_names=None, eps: float = EPS) -> dict[str, float]:
    """Relative variation of each state over the solved trajectory."""
    zs = np.asarray(zs)
    if state_names is None:
        state_names = [f"z{i}" for i in range(zs.shape[1])]

    out: dict[str, float] = {}
    for i, name in enumerate(state_names):
        stats = relative_variation(zs[:, i], eps)
        out[f"{name}_rel_std"] = stats["rel_std"]
        out[f"{name}_rel_ptp"] = stats["rel_ptp"]
    return out


# --- conservation -----------------------------------------------------------

def population(compartments):
    """Total population at each timestep: the sum over compartments."""
    return np.asarray(compartments).sum(axis=1)


def population_drift(compartments, eps: float = EPS) -> dict[str, float]:
    """
    How far the total population moves over the trajectory, relative to its
    starting value.

    Exactly zero for any construction that assembles through B. A non-zero
    value at flow or parameter level means something is wrong; at deriv level it
    is the expected consequence of choosing a non-conservative correction.
    """
    N = population(compartments)
    N0 = N[0]
    return {
        "N_initial":      float(N0),
        "N_final":        float(N[-1]),
        "N_max_abs_drift": float(np.max(np.abs(N - N0))),
        "N_max_rel_drift": float(np.max(np.abs(N - N0)) / (np.abs(N0) + eps)),
    }


# --- one call for the analysis stage ----------------------------------------

def summarise(base, correction, labels=None, eps: float = EPS) -> dict[str, float]:
    """
    Scalar summary of a run's correction, for logging alongside the metrics.

    Trajectories are not included -- base_values_traj and correction_traj are
    already saved, and every derived trajectory above is one call away from
    them.
    """
    base = np.asarray(base)
    correction = np.asarray(correction)

    if labels is None:
        labels = [f"correction_{i}" for i in range(correction.shape[1])]

    out = correction_variation(correction, labels, eps)
    rel = relative_correction(base, correction, eps)
    mult = multiplier(base, correction, eps)

    for i, name in enumerate(labels):
        out[f"{name}_rel_correction_mean"] = float(np.mean(rel[:, i]))
        out[f"{name}_rel_correction_max"]  = float(np.max(rel[:, i]))
        out[f"{name}_multiplier_mean"]     = float(np.mean(mult[:, i]))
        out[f"{name}_multiplier_min"]      = float(np.min(mult[:, i]))
        out[f"{name}_multiplier_max"]      = float(np.max(mult[:, i]))
    return out
