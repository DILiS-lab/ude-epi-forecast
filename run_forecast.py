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
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
# local
from src.data import load_preprocess, build_exp_data
from src.utils.post_run_analysis import build_run_analysis
from src.utils.plotting import plot_master_panel
from src.utils.save_run import save_run, get_run_info
import src.utils.printing_reporting as pr
import src.utils.run_logging as log
from src.training.train_orchestrator import train_orchestrator
from src.training.training_utils import save_model, save_checkpoint
from src.utils.run_logging import Tee
from src.models.model_utils.ude_consistency import register_interaction_resolvers
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

# for configs, specifically good for NCDEs e.g. hidden_dim + control_dim
OmegaConf.register_new_resolver("add", lambda x, y: x + y, replace=True)
OmegaConf.register_new_resolver("multi", lambda x, y: x * y, replace=True)

# string equality, e.g. for a kinetic parameter's trainable flag comparing
# itself against a single sweep_trainable_param override (configs/presets/trainable_param_scan.yaml)
OmegaConf.register_new_resolver("eq", lambda a, b: a == b, replace=True)


# correction MLP's in_size depends on autonomous and nn_input_mode:
# autonomous=True drops t entirely (make_nn_input returns z alone, in_size=
# latent_dim, regardless of mode); else "time" drops z entirely (in_size=1);
# else (full_state/normalized_state) keeps the latent_dim+1 shape. Without this,
# overriding either field alone silently mismatches mlp.in_size and crashes
# with a raw dot_general shape error at first call.
OmegaConf.register_new_resolver(
    "nn_in_size",
    lambda autonomous, mode, latent_dim: (
        latent_dim if autonomous else (1 if mode == "time" else latent_dim + 1)
    ),
    replace=True,
)

# final_activation (NN output range) is derived from (interaction_level,
# interaction_type) so config can't set a range that contradicts the interaction.
register_interaction_resolvers()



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
    #--------------------------------------------------#
    run_info = get_run_info()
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

    train_input = exp_data.training



    #--------------------------------------------------#
    # Build the neural differential equation
    #--------------------------------------------------#
    # we pass train_input to initial condition constructor
    # The two-step build is because hydra converts objects passed as instantiate
    # kwargs into DictConfig -- target_scaler arrives as a DictConfig
    model_ctor = instantiate(cfg.architecture.model,  _partial_=True)

    model = model_ctor(
        key=key,
        model_input=train_input,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )



    #-------------------------------------------------#
    # Reporting initial configuration
    #-------------------------------------------------#

    if cfg.experiments.print.enabled:
        pr.print_initial_diags(
                            cfg=cfg,
                            model_input=train_input,
                            model=model,
                            exp_data=exp_data
                            )


    #--------------------------------------------------#
    # Training
    #--------------------------------------------------#

    model, history = train_orchestrator(
                            cfg=cfg,
                            model_input=train_input,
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
    """
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    log_file = open(run_dir / "run.log", "w", encoding="utf-8")  # pylint: disable=consider-using-with
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log_file), Tee(sys.__stderr__, log_file)
    import time
    t_start = time.time()
    try:
        history, analysis = run_experiment(cfg)

        save_run(cfg=cfg, history=history, analysis=analysis, run_dir=run_dir)
        elapsed = time.time() - t_start
        sys.__stdout__.write(
            f"\n✓ Run finished in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={getattr(cfg, 'preset_name', '-')}\n\n"
        )
    except Exception as e:  # pylint: disable=broad-except
        elapsed = time.time() - t_start
        sys.__stdout__.write(
            f"\n✗ Run failed in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={getattr(cfg, 'preset_name', '-')}\n"
            f"  {type(e).__name__}: {e}\n\n"
        )
    finally:
        log.end_active_runs()
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        log_file.close()

# __name__ == "run_forcast"
if __name__ == "__main__":
    main()          # pylint: disable=no-value-for-parameter
