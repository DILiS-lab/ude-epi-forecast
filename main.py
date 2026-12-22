"""
Script to run the full forcasting pipeline

Pipeline (run_experiment, called by main):
1)  load config via hydra; start log, run_info.json , uncommitted.diff
2) start experiment tracking (wandb & mlflow)
3)  load and clean data
4)  split and scale data
5)  choose the ODE start (yaml values or this job's multistart row)
6)  build model (incl. initial condition z0)
7)  training; run_report.txt (training table from the history)
8)  analysis (metrics, peaks, diagnostics)
9) plot master panel
10) log results to wandb & mlflow
11) save results npz

"""
# pylint: disable=trailing-whitespace
# pylint: disable=wrong-import-position

# standard imports
import sys
import os
import math
import time
import traceback
#os.environ["JAX_DISABLE_JIT"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # reduce backend info logs
import logging
from pathlib import Path
# third-party
import jax
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf
# local
from src.data import load_preprocess, build_exp_data
from src.utils.post_run_analysis import build_run_analysis
from src.utils.save_run import save_run, get_run_info, get_uncommitted_diff, update_run_info
from src.utils.hydra_aggregator import write_run_summary
from src.utils.track_resources import resource_snapshot, calc_resources
import src.utils.printing_reporting as pr
import src.utils.run_logging as log
from src.models.model_builder import build_model
from src.models.model_utils.ude_consistency import link_name
from src.models.model_utils.ode_init import build_ode_init, model_ode_start, run_key
from src.training.train_orchestrator import train_orchestrator
from src.training.training_utils import save_model
from src.utils.run_logging import Tee
from src.utils.config_resolvers import register_config_resolvers
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

# custom ${...} formulas used in the configs (add, eq, nn_in_size)
register_config_resolvers()




def run_experiment(cfg:DictConfig, run_dir: Path)->tuple[dict,dict]:
    """
    Performs one experiment on the chosen dataset
    cfg = master config file composed by Hydra

    The run records (run_info.json, uncommitted.diff) are written by main() before this is
    called; this only adds the model's start values to run_info.json.

    Returns:
        history - training history (per-epoch loss and the tracked values)
        analysis - metrics, diagnostics and arrays from build_run_analysis; save_run picks
            the keys it stores from here

    Args:
        cfg - the composed config for this run
        run_dir - the folder Hydra made for this run (main() passes it in)
    """
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    #--------------------------------------------------#
    # Experiment tracking initialisation
    #--------------------------------------------------#

    callbacks = []
    if cfg.experiments.wandb.enabled:
        callbacks.append(log.init_wandb(cfg))
    if cfg.experiments.mlflow.enabled:
        callbacks.append(log.init_mlflow(cfg))

    # single callback that fans out to all active trackers
    log_callback = (lambda m, step=None: [cb(m, step=step) for cb in callbacks]) if callbacks else None


    #--------------------------------------------------#
    # Random Number Control
    #--------------------------------------------------#

    # experiments.seed, plus the row for a multistart (each start gets its own network weights)
    key = run_key(cfg)


    #--------------------------------------------------#
    #  Preprocessing and data handling
    #--------------------------------------------------#

    raw = load_preprocess(cfg.data)

    # split & scale
    exp_data = build_exp_data(cfg, raw)

    #--------------------------------------------------#
    # Build the neural differential equation
    #--------------------------------------------------#

    # this run's ODE start: its row of the multistart table, or {} for the yaml values
    kinetic_start, z0_start = build_ode_init(cfg)
    model = build_model(cfg, exp_data=exp_data, key=key, z0_start=z0_start,
                        kinetic_start=kinetic_start)

    # record the kinetic parameters and z0 entries the model actually starts from
    update_run_info(run_dir, start=model_ode_start(model))


    #-------------------------------------------------#
    # Reporting initial configuration
    #-------------------------------------------------#

    pr.print_initial_diags(
                        cfg=cfg,
                        model_input=exp_data.training,
                        model=model,
                        exp_data=exp_data
                        )


    #--------------------------------------------------#
    # Training
    #--------------------------------------------------#

    t_train = time.time()
    model, history = train_orchestrator(
                            cfg=cfg,
                            model_input=exp_data.training,
                            model=model,
                            log_callback=log_callback,
                                        )
    train_seconds = time.time() - t_train

    model_path = run_dir / "model.eqx"
    save_model(model, model_path)

    # the training table (one row every training.print_every epochs), from the history
    report_path = run_dir / "run_report.txt"
    if pr.write_run_report(report_path, cfg=cfg, model=model, history=history,
                           train_seconds=train_seconds):
        print(f"Training table: {report_path}")

    #--------------------------------------------------#
    # After training analysis
    #--------------------------------------------------#

    analysis, wandb_store = build_run_analysis(
                            cfg=cfg,
                            exp_data=exp_data,
                            model=model,
                                )


    pr.print_final_diags(
                        model=model,
                        analysis=analysis,
                        )



    #--------------------------------------------------#
    # Plotting
    #--------------------------------------------------#

    if cfg.experiments.plotting.master_panel:
        from src.utils.plotting import plot_master_panel  # lazy: matplotlib
        plot_master_panel(
                        cfg=cfg,
                        model=model,
                        exp_data=exp_data,
                        history=history,
                        analysis=analysis,
                        plots_dir=plots_dir,
                        show=cfg.experiments.plotting.show,
                        )

    # always saved (also in sweeps without a master panel); skipped for a NODE
    from src.utils.plotting import save_latent_states  # lazy: matplotlib
    save_latent_states(cfg=cfg, model=model, analysis=analysis, plots_dir=plots_dir)


    #--------------------------------------------------#
    # Post-run logging
    #--------------------------------------------------#

    if cfg.experiments.wandb.enabled:
        log.log_run_wandb(
                    cfg=cfg,
                    wandb_store=wandb_store,
                    plots_dir=plots_dir,
                        )

    if cfg.experiments.mlflow.enabled:
        log.log_run_mlflow(
                    wandb_store=wandb_store,
                    plots_dir=plots_dir,
                        )


    return history, analysis


def run_label() -> str:
    """
    "Run <job number>/<total>" for the finish line of a multirun job

    The job number is Hydra's job.num (0-based, same as the run folder and run_num in
    sweep_summary.csv). The total multiplies the number of values of each sweep in the
    preset's hydra.sweeper.params; sweeps given on the command line aren't in there, so
    the total misses them. Jobs run in parallel finish in any order, so this is which run
    finished, not how many have.

    Returns:
        label - e.g. "Run 12/30  ", or "" in a single run (no job.num)

    Example:
        sweeper.params {train_end: 15,29,43,57,71, seed: 0,1,2}, job 12 -> "Run 12/15  "
    """
    try:
        hydra_cfg = HydraConfig.get()
        job_num = hydra_cfg.job.num
        params = hydra_cfg.sweeper.params or {}
        overrides = OverridesParser.create().parse_overrides(
            [f"{key}={value}" for key, value in params.items()])
        total = math.prod(len(list(o.sweep_string_iterator())) if o.is_sweep_override() else 1
                          for o in overrides)
        return f"Run {job_num}/{total}  "
    except Exception:  # pylint: disable=broad-except
        return ""


@hydra.main(config_path = "configs", config_name = "config", version_base=None)
def main(cfg: DictConfig)->float:
    """
    run experiment

    Entry point for every run. Hydra calls this once for a single run, and once per
    job in a multirun (each job gets its own folder and its own composed cfg).
    Never raises: a failure is printed and recorded in run_info.json (status "failed", error),
    so a multirun carries on and still gets aggregated.

    doesn't print logs to terminal during multirun

    Returns:
        None - everything is written into the run folder (results npz, run_info.json, run.log)

    Args:
        cfg - the composed config for this run (Hydra builds it from configs/config.yaml,
            the preset and any command-line overrides)
    """
    # the folder Hydra made for this run, e.g. outputs/<date>/<preset>_<time>/
    # or multirun/<date>/<time>/3/ for job 3 of a multirun
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    preset_name = str(cfg.preset_name)

    # everything printed during the run goes into run_dir/run.log. buffering=1: the log is
    # written line by line, so it is up to date even if the run is killed part way.

    log_file = open(run_dir / "run.log", "w", encoding="utf-8", buffering=1)  # pylint: disable=consider-using-with

    # Printing to terminal is determinded by where sys.stdout goes either
    # 1) terminal & log file  or 2) log file
    if cfg.experiments.print_to_terminal:
        # default: everything to the terminal and run.log (Tee writes to both)
        sys.stdout, sys.stderr = Tee(sys.__stdout__, log_file), Tee(sys.__stderr__, log_file)
    else:
        # experiments.print_to_terminal: false output goes only to run.log;
        # the terminal keeps the ✓ / ✗ line (and in a multirun the header and closing box)
        sys.stdout = sys.stderr = log_file

    t_start = time.time()
    # CPU time and peak memory at the start, so this run's own use can be computed at the end
    resources_start = resource_snapshot()

    # run records, written before the experiment starts, so every run has them
    (run_dir / "uncommitted.diff").write_text(get_uncommitted_diff(), encoding="utf-8")
    run_info = get_run_info()
    # "completed" / "failed" are set below; still "running" afterwards = killed from outside
    # (read by the aggregator's read_status)
    run_info["status"] = "running"
    # the link the UDE construction applies, as this code defines it (the summary reads it from here)
    run_info["link"] = link_name(OmegaConf.select(cfg, "architecture.model.construction", default="none"))
    update_run_info(run_dir, **run_info)

    try:
        # train, forecast and analyse (data -> model -> training -> metrics and plots)
        history, analysis = run_experiment(cfg, run_dir)

        # write the results npz into run_dir; the aggregator reads it later
        save_run(cfg=cfg, history=history, analysis=analysis, run_dir=run_dir)
        # this run's one-row summary (its row of sweep_summary.csv), next to its results
        write_run_summary(run_dir)

        # after saving, so a crash while saving counts as failed
        update_run_info(run_dir, status="completed")

        # one summary line straight to the terminal (sys.__stdout__ skips the log copy)
        elapsed = time.time() - t_start

        sys.__stdout__.write(
            f"\n{run_label()}✓ Run finished in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={preset_name}\n\n"
        )
        # what a tuning sweeper (Optuna) minimises: the final training loss
        # (not a forecast metric, which would tune on the test window)
        return float(history["train/loss"][-1])
    except Exception as e:  # pylint: disable=broad-except
        # a failed run doesn't exit: needed so a multirun carries on

        update_run_info(run_dir, status="failed", error=f"{type(e).__name__}: {e}")
        # the full traceback (where it failed), in its own file: only failed runs have one,
        # and the terminal and run.log keep just the short message
        (run_dir / "fail_traceback.log").write_text(traceback.format_exc(), encoding="utf-8")
        log_file.write(f"\nRun failed: {type(e).__name__}: {e}\n"
                       f"Full traceback: {run_dir / 'fail_traceback.log'}\n")
        elapsed = time.time() - t_start
        sys.__stdout__.write(
            f"\n✗ Run failed in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={preset_name}\n"
            f"  {type(e).__name__}: {e}\n\n"
        )
    finally:
        # runs whether the run finished or failed:
        # wall time, CPU time and peak memory of this run into run_info.json (failed runs too)
        update_run_info(run_dir, resources=calc_resources(resources_start))
        # close any open W&B / MLflow runs, so the next job in a multirun starts clean
        log.end_active_runs()
        # stop copying output to run.log and close it
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        log_file.close()

    # only reached when the run failed (the try returns on success):
    # inf, so Optuna ranks the trial worst and carries on. Not nan: the hydra-optuna-sweeper
    # plugin crashes on a nan (its study.tell with state COMPLETE raises, then its fallback
    # tell with state FAIL raises again), which ends the whole sweep without aggregating.
    return float("inf")

if __name__ == "__main__":
    main()          # pylint: disable=no-value-for-parameter
