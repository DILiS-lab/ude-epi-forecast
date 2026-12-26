"""
Does the influenza result depend on the population we gave the model (1 million), or on our training?

Fits SIR (no waning) and SIRS (waning) to the influenza inpatients with ordinary least squares, for
several populations, and compares the forecasts. No multistart framework, no network.

Run from the repo root (a few seconds):
    uv run python experiments/early_outbreak_detect_waning_immunity/influenza_population_check.py

Writes tables/influenza/population_check.csv. difference = MAE ratio with waning - without, negative = waning helps.
"""
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
DATA = pd.read_csv(HERE.parents[1] / "data/phase0/influenza_inpatients_weekly_60000000.csv")
DAYS, CASES = DATA.day.to_numpy(float), DATA.observation.to_numpy(float)

CUTOFFS = (105, 140, 175, 210, 245)     # from just before the peak (day 112) on
POPULATIONS = (7e5, 1e6, 1.5e6, 2e6, 4e6)
N_FORECAST = 5                          # weekly points = 35 days
# starts for beta, gamma (per day) and omega; I0 starts at 20
RATE_STARTS = ((0.2, 0.12), (0.3, 0.2), (0.5, 0.35), (0.15, 0.05))
OMEGA_STARTS = (1e-3, 2e-2)


def new_infections(log_params, population, days):
    """New infections per day. log_params = log of beta, gamma, I0 and, with waning, omega."""
    beta, gamma, i0 = np.exp(log_params[:3])
    omega = np.exp(log_params[3]) if len(log_params) > 3 else 0.0

    def deriv(z, _t):
        s, i = z
        infection = beta * s * i / population
        return omega * (population - s - i) - infection, infection - gamma * i

    s, i = odeint(deriv, [population - i0, i0], days, rtol=1e-7, mxstep=3000).T
    return beta * s * i / population


def fit_and_score(cutoff, population, waning):
    """Best of all starts by training error. Returns training R^2, MAE / persistence MAE, omega."""
    n_train = int((DAYS <= cutoff).sum())
    end = n_train + N_FORECAST
    train, future = CASES[:n_train], CASES[n_train:end]

    lower, upper = [0.02, 0.02, 1], [5, 1.5, 0.1 * population]
    starts = [[beta, gamma, 20] for beta, gamma in RATE_STARTS]
    if waning:      # same limits for omega as the experiment
        lower, upper = lower + [1e-6], upper + [5e-2]
        starts = [start + [omega] for start, omega in product(starts, OMEGA_STARTS)]

    def residuals(p):
        return (new_infections(p, population, DAYS[:n_train]) - train) / train.max()

    fits = [least_squares(residuals, np.log(start), bounds=(np.log(lower), np.log(upper)), max_nfev=60)
            for start in starts]
    best = min(fits, key=lambda fit: fit.cost)
    forecast = new_infections(best.x, population, DAYS[:end])[n_train:]
    r2 = 1 - np.mean((best.fun * train.max()) ** 2) / np.var(train)
    ratio = np.abs(forecast - future).mean() / np.abs(future - train[-1]).mean()
    return r2, ratio, np.exp(best.x[3]) if waning else 0.0


def compare(cutoff, population):
    r2_with, ratio_with, omega = fit_and_score(cutoff, population, waning=True)
    r2_without, ratio_without, _ = fit_and_score(cutoff, population, waning=False)
    return {"cutoff": cutoff, "population": int(population), "train_r2_with": r2_with,
            "train_r2_without": r2_without, "ratio_with": ratio_with, "ratio_without": ratio_without,
            "difference": ratio_with - ratio_without, "omega": omega}


if __name__ == "__main__":
    with Pool() as pool:
        table = pd.DataFrame(pool.starmap(compare, product(CUTOFFS, POPULATIONS), chunksize=1))
    out = HERE / "tables/influenza/population_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out, index=False)
    print(table.round(4).to_string(index=False))
    print(f"waning worse by more than 0.05: {(table.difference > 0.05).sum()} of {len(table)}, "
          f"better: {(table.difference < -0.05).sum()}")
