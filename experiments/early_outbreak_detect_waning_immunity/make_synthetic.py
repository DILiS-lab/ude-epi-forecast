"""
Makes the two synthetic curves (waning on / off) with simbaML

1) define the SIRS model, with an extra state that counts the cases
2) solve it with simbaML, no noise
3) take daily differences to get the new cases per day
4) save as csv

Both curves use the same numbers, only omega (waning immunity, R -> S) differs.
omega = 0 gives SIR.

Needs simbaML: the run command is in waning_experiment_design.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from simba_ml.simulation import distributions, generators, species, system_model
from simba_ml.simulation import kinetic_parameters as kp

# population (smaller than ebola, so waning shows earlier), infected at the start, length in days
N =1_000_000
I0 =200
N_DAYS = 449
# relative path, so run from the repo root
OUT = Path("data/simbaml_synthetic")


def deriv(_t, y, p):
    """
    Right hand side of SIRS plus a case counter ( cumulative )

    Args:
        _t - time, not used (the rates are constant)
        y  - state (S, I, R, cases_so_far)
        p  - kinetic parameters, {"beta": ..., "gamma": ..., "omega": ...}

    Returns:
        dS, dI, dR, infection - one entry per state, same order as y
    """
    # cases_so_far doesn't feed back into the epidemic, so we ignore it here
    S, I, R, _ = y

    # flows between compartments (people per day)
    infection = p["beta"] * S * I / N   # S -> I
    recovery = p["gamma"] * I           # I -> R
    waning = p["omega"] * R             # R -> S

    dS = waning - infection
    dI = infection - recovery
    dR = recovery - waning
    # last entry: the solver adds up the infections, this gives cases_so_far
    return dS, dI, dR, infection


def make_curve(name, omega):
    """
    Solves the model for one omega and saves the new cases per day

    Args:
        name  - name of the csv file (without .csv)
        omega - waning rate per day, 1/180 = immune for 180 days on average

    Returns:
        None, writes OUT/<name>.csv with columns new_infections, time_idx
    """
    # NOTE: the order must match y in deriv
    start = {"S": N - I0, "I": I0, "R": 0, "cases_so_far": 0}
    # rates per day, beta/gamma = 1.2
    params = {"beta": 0.24, "gamma": 0.2, "omega": omega}

    # simbaML samples its inputs from distributions, Constant = always this value
    sm = system_model.SystemModel(
        name,
        [species.Species(k, distributions.Constant(v)) for k, v in start.items()],
        {k: kp.ConstantKineticParameter(distributions.Constant(v)) for k, v in params.items()},
        deriv=deriv,
        timestamps=distributions.Constant(N_DAYS + 1),  # one extra: N_DAYS daily differences
        rtol=1e-8,  # solver tolerance, simbaML's default is 1e-3
    )
    signal = generators.TimeSeriesGenerator(sm).generate_signal()

    # new cases per day = cases_so_far at the end of the day - at its start
    # NOTE: the daily drop in S would be wrong, waning puts people back into S
    new_cases = np.diff(signal["cases_so_far"])

    # save, days count from 0 like the ebola dataset
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"new_infections": new_cases, "time_idx": range(N_DAYS)})
    df.to_csv(OUT / f"{name}.csv", index=False)

    # quick check against the numbers in waning_experiment_design.md
    print(name, "day 0:", round(new_cases[0], 1), " day 280:", round(new_cases[280]))


make_curve("waning_exp_sirs", 1 / 180)  # waning on
make_curve("waning_exp_sir", 0.0)    # waning off
