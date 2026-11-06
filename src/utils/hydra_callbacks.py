"""
https://hydra.cc/docs/experimental/callbacks/


A callback is a function that automatedly does something when a condition is met
or specifically is called to occur at a certain time

"""
from pathlib import Path
from collections.abc import Mapping
import time
import numpy as np
import jax
from hydra.experimental.callback import Callback
# local imports
from src.models.model_utils.initialisation_samplers import (
    KINETIC_PARAMETER_TARGET,
    latin_hyper_cube_init,
    multi_rand_indep_init,
    sampled_parameters,
)
from src.models.model_utils.ode_init import ode_init_info, write_ode_init_record
from src.utils.hydra_aggregator import  (aggregate_name_from_config,
                                        make_aggregate_dir,
                                        aggregate_multirun,   # on_multirun_end
                                        horizon_aggregator
                                        )
from src.utils.printing_reporting import (printing_multirun_header,
                                          print_multirun_end,
                                          sweep_values)
from src.utils.plotting_aggregate import (plot_trajectory_comparison,
                                          plot_agg_trajectory_comparison_data_range,
                                          plot_training_curve_comparison)


# swept key (as Hydra names it) -> its sweep_summary.csv column, for the trajectory plots.
# A swept key not listed here (e.g. data.path) gets no trajectory plot.
SWEEP_KEY_TO_COLUMN = {
    "priors": "prior",
    "architecture": "model",
    "data": "data",
    "training": "training",
    "nn": "nn",
    "experiments.seed": "seed",
    "ode_init.row": "ode_init_row",
    "data.modelling_space.y_scaler": "y_scaler",
}


def plot_comparisons_by_sweep(result, swept_keys: list[str]) -> list[Path]:
    """
    For each swept key, plots comparing its values, runs coloured by value, into
    <aggregate>/plots/:
        trajectory_comparison_<axis>.png             observed vs predicted
        trajectory_comparison_data_range_<axis>.png  the same, y-axis fixed to the data
                                                      (a blown-up run can't squash the rest)
        training_curve_comparison_<axis>.png         training loss against epoch
    where <axis> is the swept axis's summary column, e.g. prior, seed.
    Made automatically at the end of a multirun. Trajectories are skipped when the runs'
    predictions have different lengths (preds_raw not stacked, e.g. rolling origin), training
    curves when the runs trained for different numbers of epochs.

    Returns:
        saved - the plot files written ([] if none)

    Args:
        result - the AggregateResult (uses result.summary, result.arrays, result.out_dir)
        swept_keys - what the multirun sweeps, e.g. ["priors", "experiments.seed"] (sweep_values)
    """
    plots_dir = result.out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for key in swept_keys:
        column = SWEEP_KEY_TO_COLUMN.get(key)
        if column is None or column not in result.summary.columns:
            continue
        if "preds_raw" in result.arrays:
            path = plots_dir / f"trajectory_comparison_{column}.png"
            plot_trajectory_comparison(result.summary, result.arrays, group_col=column,
                                       y_label="observed", show=False, save_path=path)
            range_path = plots_dir / f"trajectory_comparison_data_range_{column}.png"
            plot_agg_trajectory_comparison_data_range(result.summary, result.arrays,
                                                      group_col=column, y_label="observed",
                                                      show=False, save_path=range_path)
            saved += [path, range_path]
        if "train_loss" in result.arrays:
            path = plots_dir / f"training_curve_comparison_{column}.png"
            plot_training_curve_comparison(result.summary, result.arrays, group_col=column,
                                           show=False, save_path=path)
            saved.append(path)
    return saved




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

        # list["kinetics paras", ...] ,  list[ probdist (min = , max = ,...), ...   ]
        sampled_params, prob_dists = sampled_parameters(prior_cfg)

        if not sampled_params:
            raise ValueError(
                f"ode_init={config.ode_init.method} but no kinetic parameter is samplable "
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

        #---------------------------------#
        # 5. write the record: ode_init_<prior>.csv + .json (src/models/model_utils/ode_init.py)
        #---------------------------------#

        prior_name = config.hydra.runtime.choices.priors
        info = ode_init_info(prior_cfg=prior_cfg,
                            prior_name=prior_name,
                            method=init_method,
                            ode_init_seed=ode_init_seed,
                            n_starts=n_starts,
                            sampled_params=sampled_params,
                            u_table=u_table)

        write_ode_init_record(save_dir, prior_name, columns, info)


class AutomatedMultirunAggregator(Callback):
    """
    Performs multiple tasks only activates in multirun mode

    Registered in configs/config.yaml (hydra.callbacks.aggregate), so every multirun gets it.
    At the start: makes the aggregate folder and prints the multirun header.
    At the end: aggregates every run into that folder (sweep_summary.csv, sweep_status.csv,
    arrays.npz, plots, sweep.log). Never stops the sweep: a failure here only prints ✗.
    """
    def __init__(self):
        """
        Hydra builds this from hydra.callbacks.aggregate, also for single runs (keep it light).
        No settings: the aggregator and the trajectory plots follow from what is swept.
        """
    # don't need on_job_start or on_job_end  .
    # behavioir we want automatically occurs
        self.out_dir = None          # set in on_multirun_start
        self.t_start = None          # set in on_multirun_start; None if that hook failed early


    def on_multirun_start(self, config, **kwargs):
        """
        make aggregation folder, geader
        if multistart ODE initialisation - that callback is called in config.yaml

        Returns:
            None - sets self.out_dir to the aggregate folder and self.t_start to the start
                time, and prints the header

        Args:
            config - the multirun's config, composed once before the sweep (with its hydra section)
        """
        self.t_start = time.time()

        multirun_dir = Path(config.hydra.sweep.dir)

        # 1) make the name for the folder
        new_dir_name = aggregate_name_from_config(config)

        # 2) make the folder
        self.out_dir = make_aggregate_dir(multirun_dir, new_dir_name)

        # 3) header
        printing_multirun_header(config, self.out_dir)



    def on_multirun_end(self, config, **kwargs):
        """
        Must branch on type of sweep with rolling_origin - the preds trajectory are different lengths
        calls aggregation functions
        make aggreagted plots ( this may be depending on a flag e.g. --trajectory)

        later (call sweep evaluation scripts (WIS, DT warping, MAP etc))

        Returns:
            None
            Writes- sweep_summary.csv, sweep_status.csv, arrays.npz, plots/, sweep.log

        Args:

            config - the multirun's config (with its hydra section);
                    its sweep decides the
                    aggregator: experiments.train_end swept -> horizon_aggregator

        """
        multirun_dir = Path(config.hydra.sweep.dir)
        try:
            # rolling origin = train_end swept: prediction arrays differ in length (repo_todo 17)
            if "experiments.train_end" in sweep_values(config):
                aggregate_result = horizon_aggregator(multirun_dir, out_dir=self.out_dir)
            else:
                aggregate_result = aggregate_multirun(multirun_dir, out_dir=self.out_dir)
            # comparison plots per swept key (trajectories, data-range trajectories, training);
            # a plot that fails is skipped, the aggregation still counts
            try:
                plot_comparisons_by_sweep(aggregate_result, list(sweep_values(config)))
            except Exception as e:  # pylint: disable=broad-except
                print(f"comparison plots skipped: {type(e).__name__}: {e}")
            # closing box, matching the header: runs, failures, training time, results folder
            print_multirun_end(aggregate_result, self.t_start)
        except Exception as e:  # pylint: disable=broad-except
            # never stop the sweep: the runs are on disk, aggregation can be redone by hand
            print(f"\n✗ Aggregation failed: {type(e).__name__}: {e}\n"
                  f"  The runs are on disk. Rerun by hand: "
                  f"uv run python -m src.utils.hydra_aggregator {multirun_dir}")
        # chosen_scalers, chosen_arrays declare in hydra_aggregators.py


        return
