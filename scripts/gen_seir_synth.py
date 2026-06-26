"""
Generate synthetic SEIR data using a configs/priors config.
Output filename is auto-generated as <prior-config-name>_synthetic_DD_MM_YYYY.csv

Usage:
    uv run python scripts/generate_seir_synthetic.py
    uv run python scripts/generate_seir_synthetic.py priors=seir_beta_logistic
    uv run python scripts/generate_seir_synthetic.py population.N=50000
    uv run python scripts/generate_seir_synthetic.py output_dir=data/other
    uv run python scripts/generate_seir_synthetic.py 'prior.beta_model.value=0.4' n_days=200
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


@hydra.main(version_base=None, config_path="../configs/scripts", config_name="gen_seir")
def main(cfg: DictConfig) -> None:
    prior_name = HydraConfig.get().runtime.choices.get("priors", "seir")
    date_str   = datetime.now().strftime("%d_%m_%Y")
    out = Path(cfg.output_dir) / f"{prior_name}_synthetic_{date_str}.csv"

    key = jax.random.PRNGKey(cfg.seed)
    pop = float(cfg.population.N)

    prior = instantiate(cfg.prior, N=pop, t_scale=float(cfg.t_scale), key=key)

    print("Kinetic parameters at t=0:")
    for name, val in prior.kinetic_parameters.items():
        print(f"  {name}: {float(val):.4f}")

    z0 = jnp.array([
        cfg.population.S0,
        cfg.population.E0,
        cfg.population.I0,
        cfg.population.R0,
    ], dtype=jnp.float32)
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

    ys = sol.ys  # (n_days, 4): S, E, I, R

    dates = pd.date_range(start=cfg.start_date, periods=cfg.n_days, freq="D")

    df = pd.DataFrame({
        "Suspectible": ys[:, 0].tolist(),
        "Exposed":     ys[:, 1].tolist(),
        "Infected":    ys[:, 2].tolist(),
        "Recovered":   ys[:, 3].tolist(),
        "time_idx":    range(cfg.n_days),
        "day_idx":     dates.strftime("%Y-%m-%d"),
    })

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nSaved {cfg.n_days} timesteps -> {out}")
    print(df[["Suspectible", "Exposed", "Infected", "Recovered"]].iloc[:5].round(1))


if __name__ == "__main__":
    main()
