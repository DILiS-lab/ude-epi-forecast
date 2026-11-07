"""
https://hydra.cc/docs/experimental/callbacks/


A callback is a function that automatedly does something when a condition is met
or specifically is called to occur at a certain time

"""
from pathlib import Path
from collections.abc import Mapping
import numpy as np
import jax
from hydra.experimental.callback import Callback

# local imports
from src.models.model_utils.initialisation_samplers import (
    KINETIC_PARAMETER_TARGET,
    INITIAL_CONDITION_TARGET,
    latin_hyper_cube_init,
    multi_rand_indep_init,
    sampled_parameters,
)
from src.models.model_utils.ode_init import ode_init_info, write_ode_init_record


class WriteOdeInitTable(Callback):
    """
    Hydra callback: writes the multistart's table of ODE starts into the sweep folder before the jobs run.
    """

    def on_multirun_start(self, config, **kwargs):
        """
        Hydra's hook, once before the multistart's jobs: write the table of starts.

        A failure here (e.g. a start_dist outside its bounds) means there is no table, so every
        job would fail the same way. Hydra only warns about an exception raised in a callback and
        launches the jobs anyway, so the error is turned into SystemExit, which Hydra doesn't
        catch: the multirun stops before any job, with the error as its message. Failures inside
        a job don't pass through here; the multirun carries on after those.

        Returns:
            None - writes ode_init_<prior>.csv and .json into the sweep folder

        Args:
            config - the multirun's config, composed once before the sweep
        """
        try:
            self._write_table(config)
        except Exception as e:  # pylint: disable=broad-except
            raise SystemExit(
                f"\nWriteOdeInitTable: no table of starts written, no jobs launched.\n"
                f"  {type(e).__name__}: {e}"
            ) from e



    def _write_table(self, config):
        """
        ----perform the following when multirun is activated----

        Write the table of ODE starts for this multistart into the sweep folder before any job.

        Builds the u table with the method's sampler, turns each
        sampled column into values with its start_dist, and repeats every other kinetic
        parameter's value in every row.

        Returns:
            None - writes into the sweep folder (config.hydra.sweep.dir):
                   ode_init_<prior>.csv  - row, then one column per kinetic parameter in yaml order
                   ode_init_<prior>.json - how the table was made (method, seed, per parameter
                                           why it starts where it does, the u table)

        Args:
            config - the multirun's config, composed once before the sweep


        sampled_params     = ["beta", "gamma"]
        prob_distributions = [LogUniform(0.15, 1.5), ...]

        zip(sampled_params, prob_distributions)
        #   -> ("beta", LogUniform(0.15, 1.5)), ... )      pairs item d of each list

        enumerate(zip(...))
        #   -> (0, ("beta", LogUniform(0.15, 1.5))),... )   index first

        """

        #---------------------------------#
        # 1. set the directory for the file
        #---------------------------------#

        save_dir = Path(config.hydra.sweep.dir)
        save_dir.mkdir(parents=True, exist_ok=True)


        #---------------------------------#
        # 2. list of what was sampled & it's probability distributions
        #---------------------------------#

        prior_cfg = config.priors.prior

        # None on the old z0 path (init_strategy + z0_constraint): those priors have no z0 key
        z0_cfg = config.priors.get("z0")


        # list["kinetics paras", ...] ,  list[ probdist (min = , max = ,...), ...   ]
        sampled_params, prob_dists = sampled_parameters(prior_cfg, z0_cfg)

        if not sampled_params:
            raise ValueError(
                f"ode_init={config.ode_init.method} but no parameter is samplable "
                f"(none has a start_dist)"
        )

        #---------------------------------#
        # 3.  the u table
        #---------------------------------#

        ode_init_seed = config.ode_init.ode_init_seed
        key = jax.random.PRNGKey(ode_init_seed)
        n_starts = config.ode_init.n_starts
        n_params = len(sampled_params)

        init_method = config.ode_init.method
        if init_method == "multistart_latin_hyper_cube":
            u_table = latin_hyper_cube_init(key, n_starts=n_starts, n_params=n_params)

        elif init_method == "multistart_random":
            u_table = multi_rand_indep_init(key, n_starts=n_starts, n_params=n_params)

        else:
            raise ValueError(f"Unknown ode_init_method recieved, got {init_method}")

        #---------------------------------#
        # 4.  values from dist
        #---------------------------------#

        # para will be the column
        # run number will be row
        table_values = {}
        for param_idx, (name, prob_dist) in enumerate(zip(sampled_params, prob_dists)):
            # u_table -
            # from_unit: maps [0,1) -> prob-dist for parameter value
            table_values[name] = prob_dist.from_unit(u_table[:, param_idx])


        columns = {}    # every kinetic parameter, in yaml order
        for name, block in prior_cfg.items():
            # only kinetic parameter blocks (as in sampled_parameters)
            if not (isinstance(block, Mapping) and block.get("_target_") == KINETIC_PARAMETER_TARGET):
                continue
            if name in table_values:
                # sampled: the drawn values from step 4
                columns[name] = np.asarray(table_values[name])
            else:
                # not sampled: its value, the same in every run
                columns[name] = np.full(n_starts, float(block.value))

        # z0 entries, after the kinetic ones (None on the old z0 path: no z0 columns)
        if z0_cfg is not None:
            for z0_name, z0_block in z0_cfg.items():
                # only IntegrationInitialCondition entries; MassConservation (S) gets no column
                if not (isinstance(z0_block, Mapping) and z0_block.get("_target_") == INITIAL_CONDITION_TARGET):
                    continue
                column = f"z0.{z0_name}"
                if column in table_values:
                    # sampled: the drawn values from step 4
                    columns[column] = np.asarray(table_values[column])
                else:
                    # not sampled: its value, the same in every run (e.g. z0.R = 0)
                    columns[column] = np.full(n_starts, float(z0_block.value))




        #---------------------------------#
        # 5. write the record: ode_init_<prior>.csv + .json (src/models/model_utils/ode_init.py)
        #---------------------------------#

        prior_name = config.hydra.runtime.choices.priors
        info = ode_init_info(prior_cfg=prior_cfg,
                             z0_cfg = z0_cfg,
                             prior_name=prior_name,
                             method=init_method,
                             ode_init_seed=ode_init_seed,
                             n_starts=n_starts,
                             sampled_params=sampled_params,
                             u_table=u_table)

        write_ode_init_record(save_dir, prior_name, columns, info)
