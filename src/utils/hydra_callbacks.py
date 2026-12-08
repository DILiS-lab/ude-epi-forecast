"""
https://hydra.cc/docs/experimental/callbacks/


A callback is a function that automatedly does something when a condition is met
or specifically is called to occur at a certain time

"""
from pathlib import Path
from collections.abc import Mapping
import shlex
import subprocess
import sys
import time
import numpy as np
import jax
from hydra.experimental.callback import Callback
from omegaconf import OmegaConf
# local imports
from src.models.model_utils.initialisation_samplers import (
    KINETIC_PARAMETER_TARGET,
    INITIAL_CONDITION_TARGET,
    latin_hyper_cube_init,
    multi_rand_indep_init,
    sampled_parameters,
)
from src.models.model_utils.ode_init import ode_init_info, write_ode_init_record
from src.utils.hydra_aggregator import  (aggregate_name_from_config,
                                        make_aggregate_dir,
                                        aggregate_multirun,   # on_multirun_end
                                        horizon_aggregator,
                                        plot_aggregate,      # on_multirun_end
                                        )
from src.utils.printing_reporting import (printing_multirun_header,
                                          print_multirun_end,
                                          sweep_values)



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


# resources of the Slurm aggregation job: a 2250-run sweep took about 9 minutes
SLURM_AGGREGATION_MEM = "16G"
SLURM_AGGREGATION_TIME = "02:00:00"


def uses_slurm(config) -> bool:
    """
    Whether the multirun was launched with the Slurm launcher (launchers=slurm).

    Returns:
        slurm - True if hydra.launcher is submitit's Slurm launcher

    Args:
        config - the multirun's config (with its hydra section)
    """
    target = OmegaConf.select(config, "hydra.launcher._target_", default=None)
    return target is not None and "SlurmLauncher" in str(target)


def slurm_aggregation_command(config, multirun_dir: Path, out_dir: Path | None,
                              aggregator: str) -> list[str]:
    """
    The sbatch command that aggregates a finished multirun on a compute node.

    The job runs the hand-aggregation entry point (python -m src.utils.hydra_aggregator) with the
    Python that launched the sweep (the repo's .venv, as submitit does for the runs; uv is not on
    the compute nodes' PATH), from the folder the sweep was launched in. Partition and account
    come from the launcher config, so they always match the runs.

    Returns:
        command - argument list for subprocess, e.g. ["sbatch", "--parsable", ..., "--wrap", "..."]

    Args:
        config       - the multirun's config (hydra.launcher.partition and
                       hydra.launcher.additional_parameters.account are read if set)
        multirun_dir - the sweep folder (hydra.sweep.dir)
        out_dir      - the aggregate folder made in on_multirun_start; None = the
                       aggregator names it
        aggregator   - "default" or "horizon" (experiments.train_end swept)

    Example:
        slurm_aggregation_command(cfg, Path("multirun/2026-11-29/16-31-55_x"),
                                  Path("multirun/2026-11-29/16-31-55_x/aggregate_x"), "horizon")
        -> ["sbatch", "--parsable", "--job-name=aggregate", "--mem=16G", "--time=02:00:00",
            "--chdir=<repo>", "--output=multirun/.../aggregate_%j.log", "--partition=small",
            "--account=dilis", "--wrap", "MPLBACKEND=Agg JAX_PLATFORMS=cpu <python> -m ..."]
    """
    job = (f"MPLBACKEND=Agg JAX_PLATFORMS=cpu {shlex.quote(sys.executable)} "
           f"-m src.utils.hydra_aggregator {shlex.quote(str(multirun_dir))} "
           f"--aggregator {aggregator}")
    if out_dir is not None:
        job += f" --out-dir {shlex.quote(str(out_dir))}"

    command = ["sbatch", "--parsable", "--job-name=aggregate",
               f"--mem={SLURM_AGGREGATION_MEM}", f"--time={SLURM_AGGREGATION_TIME}",
               f"--chdir={Path.cwd()}", f"--output={multirun_dir / 'aggregate_%j.log'}"]
    partition = OmegaConf.select(config, "hydra.launcher.partition", default=None)
    account = OmegaConf.select(config, "hydra.launcher.additional_parameters.account",
                               default=None)
    if partition:
        command.append(f"--partition={partition}")
    if account:
        command.append(f"--account={account}")
    return command + ["--wrap", job]


def submit_slurm_aggregation(config, multirun_dir: Path, out_dir: Path | None,
                             aggregator: str) -> str | None:
    """
    Submit the aggregation of a finished multirun as its own Slurm job.

    Returns:
        job_id - the Slurm job id, or None if sbatch is missing or refused the job (then the
            caller aggregates in place, so a sweep is never left unaggregated)

    Args:
        as slurm_aggregation_command
    """
    command = slurm_aggregation_command(config, multirun_dir, out_dir, aggregator)
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        detail = getattr(e, "stderr", "") or str(e)
        print(f"\n✗ Could not submit the aggregation to Slurm ({detail.strip()}); "
              f"aggregating here instead.")
        return None
    # --parsable prints "<job id>" or "<job id>;<cluster>"
    return done.stdout.strip().split(";")[0]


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

        # Stop if the sweep folder already holds numbered run folders (0/, 1/, ...) from an
        # earlier sweep: this sweep would overwrite them and the aggregate would mix both.
        # Only a fixed hydra.sweep.dir can cause this; the default folder is timestamped.
        # Check run folders, not folder existence: WriteOdeInitTable creates the folder first.
        # sys.exit, not raise: Hydra turns callback exceptions into warnings and carries on.
        old_runs = [p for p in multirun_dir.glob("*") if p.is_dir() and p.name.isdigit()]
        if old_runs:
            sys.exit(f"✗ {multirun_dir} already holds {len(old_runs)} run folders from an earlier sweep.\n"
                     f"  Stopped: this sweep would overwrite them and the aggregate would mix both sweeps.\n"
                     f"  Fix: remove the fixed hydra.sweep.dir from the preset, or move/delete the folder.")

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

        With launchers=slurm the aggregation runs as its own Slurm job instead (see
        submit_slurm_aggregation): this process sits on the login node.

        Returns:
            None
            Writes- sweep_summary.csv, sweep_status.csv, arrays.npz, plots/, sweep.log
            (with Slurm: submits the job that writes them, log in <sweep>/aggregate_<job id>.log)

        Args:

            config - the multirun's config (with its hydra section);
                    its sweep decides the
                    aggregator: experiments.train_end swept -> horizon_aggregator

        """
        multirun_dir = Path(config.hydra.sweep.dir)

        # on a cluster the aggregation is a Slurm job of its own: this process runs on the login
        # node, where long computations get killed. If submitting fails, aggregate here instead.
        if uses_slurm(config):
            aggregator = "horizon" if "experiments.train_end" in sweep_values(config) else "default"
            job_id = submit_slurm_aggregation(config, multirun_dir, self.out_dir, aggregator)
            if job_id is not None:
                print(f"\n Aggregation submitted to Slurm as job {job_id}\n"
                      f"  log: {multirun_dir / f'aggregate_{job_id}.log'}\n"
                      f"  watch it: squeue -j {job_id}")
                return

        try:
            # rolling origin = train_end swept: prediction arrays differ in length (repo_todo 17)
            if "experiments.train_end" in sweep_values(config):
                aggregate_result = horizon_aggregator(multirun_dir, out_dir=self.out_dir)
            else:
                aggregate_result = aggregate_multirun(multirun_dir, out_dir=self.out_dir)
            # comparison plots per swept key (trajectories, data-range trajectories, training);
            # a plot that fails is skipped, the aggregation still counts
            plot_aggregate(aggregate_result, list(sweep_values(config)))
            # closing box, matching the header: runs, failures, training time, results folder
            print_multirun_end(aggregate_result, self.t_start)
        except Exception as e:  # pylint: disable=broad-except
            # never stop the sweep: the runs are on disk, aggregation can be redone by hand
            print(f"\n✗ Aggregation failed: {type(e).__name__}: {e}\n"
                  f"  The runs are on disk. Rerun by hand: "
                  f"uv run python -m src.utils.hydra_aggregator {multirun_dir}")
        # chosen_scalers, chosen_arrays declare in hydra_aggregators.py


        return
