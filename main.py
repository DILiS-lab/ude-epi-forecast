"""
Script to run the full forcasting pipeline

Pipeline:
1)  load config via hydra,
2)  preprocess data
3)  split data
4)  build model input
5)  instantiate initial condition
6)  instantiate model
7)  training
8)  analysis
9)  logging (wandb & mlflow)
10) local save
"""
# pylint: disable=trailing-whitespace
# pylint: disable=wrong-import-position

# standard imports
import sys
import os
#os.environ["JAX_DISABLE_JIT"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # reduce backend info logs
import logging
from pathlib import Path
import json
from functools import partial
# third-party
import jax
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
# local
from src.data import load_preprocess, build_exp_data
from src.utils.post_run_analysis import build_run_analysis
from src.utils.plotting import plot_master_panel
from src.utils.save_run import save_run, get_run_info, get_uncommitted_diff, update_run_info
from src.utils.run_resources import resource_snapshot, calc_resources
import src.utils.printing_reporting as pr
import src.utils.run_logging as log
from src.models.model_builder import build_model
from src.models.model_utils.ude_consistency import link_name
from src.models.model_utils.ode_init import build_ode_init, model_kinetic_start
from src.training.train_orchestrator import train_orchestrator
from src.training.training_utils import save_model, save_checkpoint
from src.utils.run_logging import Tee
from src.utils.config_resolvers import register_config_resolvers
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

# custom ${...} formulas used in the configs (add, eq, nn_in_size)
register_config_resolvers()




def run_experiment(cfg:DictConfig )->tuple[dict,dict]:
    """
    Performs one experiment on the chosen dataset
    cfg = master config file composed by Hydra
    """
    jax.clear_caches()
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    #--------------------------------------------------#
    # Run info
    # makes run_info.json
    # makes uncommited.diff - git uncommited changes
    #--------------------------------------------------#

    diff = get_uncommitted_diff()
    with open(run_dir / "uncommitted.diff", "w", encoding="utf-8") as f:
        f.write(diff)

    run_info = get_run_info()
    # the link the UDE construction applies, as this code defines it (the summary reads it from here)
    run_info["link"] = link_name(OmegaConf.select(cfg, "architecture.model.construction", default="none"))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)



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

    checkpoint_callback = partial(save_checkpoint, path=run_dir / "checkpoint.eqx")


    #--------------------------------------------------#
    # Random Number Control
    #--------------------------------------------------#

    seed = int(cfg.experiments.seed)
    key  = jax.random.PRNGKey(seed)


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
    ode_start = build_ode_init(cfg)
    model = build_model(cfg, exp_data=exp_data, key=key, ode_start=ode_start)

    # record the kinetic parameters the model actually starts from
    run_info["start"] = model_kinetic_start(model)
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)


    #-------------------------------------------------#
    # Reporting initial configuration
    #-------------------------------------------------#

    if cfg.experiments.print.enabled:
        pr.print_initial_diags(
                            cfg=cfg,
                            model_input=exp_data.training,
                            model=model,
                            exp_data=exp_data
                            )


    #--------------------------------------------------#
    # Training
    #--------------------------------------------------#

    model, history = train_orchestrator(
                            cfg=cfg,
                            model_input=exp_data.training,
                            model=model,
                            log_callback=log_callback,
                            checkpoint_callback = checkpoint_callback,
                                        )

    model_path = run_dir / "model.eqx"
    save_model(model, model_path)

    #--------------------------------------------------#
    # After training analysis
    #--------------------------------------------------#

    analysis, wandb_store = build_run_analysis(
                            cfg=cfg,
                            exp_data=exp_data,
                            model=model,
                                )


    if cfg.experiments.print.enabled:
        pr.print_final_diags(
                            model=model,
                            analysis=analysis,
                            )



    #--------------------------------------------------#
    # Plotting
    #--------------------------------------------------#

    if cfg.experiments.plotting.master_panel:
        plot_master_panel(
                        cfg=cfg,
                        model=model,
                        exp_data=exp_data,
                        history=history,
                        analysis=analysis,
                        plots_dir=plots_dir,
                        show=cfg.experiments.plotting.show,
                        )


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






@hydra.main(config_path = "configs", config_name = "config", version_base=None)
def main(cfg: DictConfig)->None:
    """
    run experiment

    Entry point for every run. Hydra calls this once for a single run, and once per
    job in a multirun (each job gets its own folder and its own composed cfg).

    Args:
        cfg - the composed config for this run (Hydra builds it from configs/config.yaml,
            the preset and any command-line overrides)
    """
    # the folder Hydra made for this run, e.g. outputs/<date>/<preset>_<time>/
    # or multirun/<date>/<time>/3/ for job 3 of a multirun
    run_dir = Path(HydraConfig.get().runtime.output_dir)

    # copy everything printed during the run into run_dir/run.log as well as the terminal
    # (Tee writes to both). buffering=1: the log is written line by line, so it is
    # up to date even if the run is killed part way.
    log_file = open(run_dir / "run.log", "w", encoding="utf-8", buffering=1)  # pylint: disable=consider-using-with
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log_file), Tee(sys.__stderr__, log_file)

    import time
    t_start = time.time()
    # CPU time and peak memory at the start, so this run's own use can be computed at the end
    resources_start = resource_snapshot()
    try:
        # train, forecast and analyse (data -> model -> training -> metrics and plots)
        history, analysis = run_experiment(cfg)

        # write the results npz into run_dir; the aggregator reads it later
        save_run(cfg=cfg, history=history, analysis=analysis, run_dir=run_dir)

        # one summary line straight to the terminal (sys.__stdout__ skips the log copy)
        elapsed = time.time() - t_start
        sys.__stdout__.write(
            f"\n✓ Run finished in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={getattr(cfg, 'preset_name', '-')}\n\n"
        )
    except Exception as e:  # pylint: disable=broad-except
        # never re-raise: a job that raises makes Hydra skip on_multirun_end,
        # so the whole sweep would go unaggregated.
        # The failure is recorded in run_info.json.
        # The error type and message are printed (the full traceback is not).
        elapsed = time.time() - t_start
        sys.__stdout__.write(
            f"\n✗ Run failed in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={getattr(cfg, 'preset_name', '-')}\n"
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

if __name__ == "__main__":
    main()          # pylint: disable=no-value-for-parameter
