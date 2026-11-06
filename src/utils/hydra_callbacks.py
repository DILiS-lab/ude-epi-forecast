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
    multi_rand_indep_init,
    sampled_parameters,
)
from src.models.model_utils.ode_init import write_ode_init_record


class WriteOdeInitTable(Callback):
    """
    Hydra callback: writes the multistart's table of ODE starts into the sweep folder before the jobs run.
    """

    def on_multirun_start(self, config, **kwargs):
        """
        Hydra's hook, once before the multistart's jobs: write the table of starts.

        Returns:
            None - writes ode_init_<prior>.csv into the sweep folder

        Args:
            config - the multirun's config, composed once before the sweep
        """
        self._write_table(config)

    def _write_table(self, config):
        """
        ----perform the following when multirun is activated----

        Write the table of ODE starts for this multistart into the sweep folder before any job.

        Builds the u table with the random sampler, turns each
        sampled column into values with its start_dist, and repeats every other kinetic
        parameter's value in every row.

        Returns:
            None - writes into the sweep folder (config.hydra.sweep.dir):
                   ode_init_<prior>.csv  - row, then one column per kinetic parameter in yaml order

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

        # list["kinetics paras", ...] ,  list[ probdist (min = , max = ,...), ...   ]
        sampled_params, prob_dists = sampled_parameters(prior_cfg)

        #---------------------------------#
        # 3.  the u table
        #---------------------------------#

        ode_init_seed = config.ode_init.ode_init_seed
        key = jax.random.PRNGKey(ode_init_seed)
        n_starts = config.ode_init.n_starts
        n_params = len(sampled_params)

        u_table = multi_rand_indep_init(key, n_starts=n_starts, n_params=n_params)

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

        #---------------------------------#
        # 5. write the table: ode_init_<prior>.csv (src/models/model_utils/ode_init.py)
        #---------------------------------#

        prior_name = config.hydra.runtime.choices.priors
        write_ode_init_record(save_dir, prior_name, columns)
