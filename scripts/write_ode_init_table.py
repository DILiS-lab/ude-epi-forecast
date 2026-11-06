"""
Write a multistart's table of starts on its own: no training, no jobs.

    overrides (as for run_forecast.py) -> <out>/ode_init_<prior>.csv and .json

Composes the config the way a run would and calls the same callback a multistart sweep calls
before its jobs (WriteOdeInitTable in src/utils/hydra_callbacks.py), so the table is the one a
sweep with the same overrides would train from, and the same checks apply (start ranges inside
the bounds, hold_fixed names, something to sample). Useful to look at the starts, or plot them,
before spending a sweep on them; like the start-point tables in Philipps et al. (2025).

Usage:
    uv run python scripts/write_ode_init_table.py presets=lhs_sir_synthetic
    uv run python scripts/write_ode_init_table.py presets=lhs_seir_covid ode_init.n_starts=30 --out tables/
    uv run python scripts/write_ode_init_table.py presets=basic_run ode_init=multistart_random \\
        '+priors.prior.beta.start_dist={dist_type:log_uniform,min_value:0.08,max_value:0.3}'
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
# 3rd party
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# local (after the path insert, so this runs from any folder)
from src.utils.config_resolvers import register_config_resolvers  # noqa: E402
from src.utils.hydra_callbacks import WriteOdeInitTable  # noqa: E402


def main() -> None:
    """
    Compose the config from the overrides and write its table of starts into --out.

    Returns:
        None - writes ode_init_<prior>.csv and .json into --out; exits with a message if the
               setup can't give a table (not a multistart, or a failed check)
    """
    parser = argparse.ArgumentParser(description="Write a multistart's table of starts.")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. presets=lhs_sir_synthetic")
    # default anchored at the repo root, so the table lands in the repo's outputs/ from any folder
    parser.add_argument("--out", default=str(ROOT / "outputs" / "ode_init_table"),
                        help="folder for ode_init_<prior>.csv/.json (default: %(default)s)")
    args = parser.parse_args()
    out = Path(args.out).resolve()

    # the ${...} formulas the configs use
    register_config_resolvers()

    # return_hydra_config: the callback reads hydra.runtime.choices.priors (the prior's name)
    # and hydra.sweep.dir (where the table goes), as in a real multirun
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="config",
                      overrides=list(args.overrides),
                      return_hydra_config=True)

    # set here, not as an override: Hydra's override grammar rejects paths containing '~'
    # (e.g. iCloud Drive's .../com~apple~CloudDocs/...)
    with open_dict(cfg):
        cfg.hydra.sweep.dir = str(out)

    method = cfg.ode_init.method
    if not method.startswith("multistart"):
        sys.exit(f"ode_init.method is {method}: only a multistart has a table of starts. "
                 f"Add e.g. ode_init=multistart_latin_hyper_cube.")

    WriteOdeInitTable().on_multirun_start(cfg)

    prior_name = cfg.hydra.runtime.choices.priors
    print(f"{method}, {cfg.ode_init.n_starts} starts, ode_init_seed {cfg.ode_init.ode_init_seed}:")
    print(f"  {out / f'ode_init_{prior_name}.csv'}")
    print(f"  {out / f'ode_init_{prior_name}.json'}")


if __name__ == "__main__":
    main()
