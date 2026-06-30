"""
Generate synthetic data by integrating a prior ODE forward from a specified z0.
Output is written to data/synth_from_this_repo/<prior>_DD_MM_YYYY_HH_MM_SS.csv

Usage:
    python scripts/gen_synth_from_prior.py
    python scripts/gen_synth_from_prior.py priors=sir z0=[9900,90,10]
    python scripts/gen_synth_from_prior.py priors=seird z0=[9940,40,10,0,10]
    python scripts/gen_synth_from_prior.py N=50000 n_days=200
"""
from datetime import datetime
from pathlib import Path
import jax
import jax.numpy as jnp
import diffrax as dfx
import pandas as pd
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from hydra.utils import instantiate


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="gen_prior")
def main(cfg: DictConfig) -> None:
    prior_name = HydraConfig.get().runtime.choices.get("priors", "seir")
    date_str   = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
    out = Path("data/synth_from_this_repo") / f"{prior_name}_{date_str}.csv"

    key = jax.random.PRNGKey(cfg.seed)
    pop = float(cfg.N)

    prior = instantiate(cfg.prior, N=pop, t_scale=float(cfg.t_scale), key=key)

    print("Kinetic parameters at t=0:")
    for name, val in prior.kinetic_parameters.items():
        print(f"  {name}: {float(val):.4f}")

    z0 = jnp.array(cfg.z0, dtype=jnp.float32)
    ts = jnp.arange(0, cfg.n_days, 1.0, dtype=jnp.float32)

    sol = dfx.diffeqsolve(
        dfx.ODETerm(prior.rhs),
        dfx.Tsit5(),
        t0=0.0,
        t1=float(cfg.n_days),
        dt0=0.5,
        y0=z0,
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-8),
        max_steps=100_000,
    )

    ys = sol.ys  # (n_days, n_compartments)

    dates = pd.date_range(start=cfg.start_date, periods=cfg.n_days, freq="D")
    compartment_cols = {name: ys[:, i].tolist() for i, name in enumerate(prior.state_names)}

    df = pd.DataFrame({
        **compartment_cols,
        "time_idx": range(cfg.n_days),
        "day_idx":  dates.strftime("%Y-%m-%d"),
    })

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nSaved {cfg.n_days} timesteps -> {out}")
    print(df[list(prior.state_names)].iloc[:5].round(1))


if __name__ == "__main__":
    main()
