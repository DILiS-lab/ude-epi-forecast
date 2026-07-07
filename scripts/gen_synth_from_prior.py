"""
Generate synthetic data by integrating a prior ODE forward from a specified z0.

The saved observable is DAILY NEW CASES only (new infections per day = the outflow
from S = susceptibles lost between consecutive days), not the compartment states.
Output is written to data/synth_from_this_repo/<prior>_DD_MM_YYYY_HH_MM_SS.csv with
columns: new_cases, time_idx (1..n_days), day_idx.

Usage:
    python scripts/gen_synth_from_prior.py                                  # sir_quad default
    python scripts/gen_synth_from_prior.py priors=sir z0=[9999,1,0]
    python scripts/gen_synth_from_prior.py N=50000 n_days=200
"""
import sys
from datetime import datetime
from pathlib import Path

# This script lives in scripts/, so the project root (which exposes the `src` package)
# is not on sys.path when run as `python scripts/gen_synth_from_prior.py`. Add it so
# hydra can locate `src.priors.*` targets.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import diffrax as dfx
import pandas as pd
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from hydra.utils import instantiate


@hydra.main(version_base=None, config_path="../configs", config_name="scripts/gen_prior")
def main(cfg: DictConfig) -> None:
    prior_name = HydraConfig.get().runtime.choices.get("priors", "seir")
    # Optional stable output filename (cfg.out_name) for reproducible experiments;
    # otherwise fall back to a timestamped name.
    out_name = cfg.get("out_name", None)
    if out_name:
        fname = out_name if str(out_name).endswith(".csv") else f"{out_name}.csv"
    else:
        date_str = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
        fname = f"{prior_name}_{date_str}.csv"
    out = Path("data/synth_from_this_repo") / fname

    key = jax.random.PRNGKey(cfg.seed)
    pop = float(cfg.N)

    prior = instantiate(cfg.priors.prior, N=pop, t_scale=float(cfg.t_scale), key=key)

    print("Kinetic parameters at t=0:")
    for name, val in prior.kinetic_parameters.items():
        print(f"  {name}: {float(val):.4f}")

    z0 = jnp.array(cfg.z0, dtype=jnp.float32)
    # Integrate on [0, n_days] and save at integer days 0..n_days so that daily
    # new cases can be formed from consecutive-day differences (see below).
    ts = jnp.arange(0, cfg.n_days + 1, 1.0, dtype=jnp.float32)

    sol = dfx.diffeqsolve(
        dfx.ODETerm(prior.derivs),
        dfx.Tsit5(),
        t0=0.0,
        t1=float(cfg.n_days),
        dt0=0.5,
        y0=z0,
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-8),
        max_steps=100_000,
    )

    ys = sol.ys  # (n_days + 1, n_compartments), rows = days 0..n_days

    # Observable = daily NEW CASES only. In these SIR-type priors S only ever leaves
    # (all outflows from S are new infections), so the susceptibles lost between two
    # consecutive days is exactly the number of new infections on that day.
    s_idx = list(prior.state_names).index("S")
    S = ys[:, s_idx]
    new_cases = (S[:-1] - S[1:])          # length n_days, for days 1..n_days

    # Sanity: mass conservation of the generator and epidemic-curve summary.
    N_t = jnp.sum(ys, axis=-1)
    max_dev = float(jnp.max(jnp.abs(N_t / pop - 1.0)))
    attack_rate = float(jnp.sum(new_cases) / pop)
    peak = float(jnp.max(new_cases))
    peak_day = int(jnp.argmax(new_cases)) + 1
    print("\nGenerator sanity:")
    print(f"  max |sum(z)/N - 1|   : {max_dev:.2e}   (N conserved by construction)")
    print(f"  cumulative attack rate: {attack_rate:.3f}  (fraction of N ever infected)")
    print(f"  daily new-cases peak  : {peak:.1f}  ({peak/pop*100:.1f}% of N) on day {peak_day}")

    dates = pd.date_range(start=cfg.start_date, periods=cfg.n_days, freq="D")
    df = pd.DataFrame({
        "new_cases": new_cases.tolist(),
        "time_idx":  range(1, cfg.n_days + 1),
        "day_idx":   dates.strftime("%Y-%m-%d"),
    })

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nSaved {cfg.n_days} daily new-case timesteps -> {out}")
    print(df.iloc[:5].round(1))


if __name__ == "__main__":
    main()
