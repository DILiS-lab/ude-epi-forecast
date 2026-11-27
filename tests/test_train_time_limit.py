"""
Wall-clock limit in the training runner (training.max_train_minutes).

A run that hits the limit must stop training and still return normally with its model and
history, flagged by history["train/stopped_by_time"] = 1, so a stuck run in a sweep ends like
any other run instead of being killed by SLURM. In curriculum mode the limit must end the
whole run, not just the current stage.

The model is a local stub (as in test_curriculum.py), so a failure points at the runner.
"""

import jax.numpy as jnp
import equinox as eqx
import optax
from omegaconf import OmegaConf

from src.data.data_structures import make_series_data
from src.training.train_runner import training_runner


N_POINTS = 50
NUM_EPOCHS = 200


class LineStub(eqx.Module):
    """One trainable scalar, so train_step has a gradient to apply."""
    w: jnp.ndarray

    def __call__(self, model_input, args=None):
        return self.w * model_input.ts


def stub_loss(model, *, model_input, args=None):
    pred = model(model_input, args)
    return jnp.mean((pred - model_input.y) ** 2)


def make_input(n=N_POINTS):
    ts_raw = jnp.arange(n, dtype=jnp.float32)
    return make_series_data(ts_raw=ts_raw, y=2.0 * ts_raw / (n - 1),
                            t0_raw=0.0, grid_step=1.0, t_scale=float(n - 1))


def run(**training_overrides):
    training = {
        "num_epochs": NUM_EPOCHS,
        "patience": None,        # no early stopping: only the time limit can end the run early
        "early_stop_tol": 1e-12,
        "loss": "mse",
        "print_every": 0,
        "diag_every": 0,
    }
    training.update(training_overrides)
    cfg = OmegaConf.create({"training": training})
    model = LineStub(w=jnp.asarray(0.0))
    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    _, history = training_runner(model=model, model_input=make_input(), cfg=cfg,
                                 opt_state=opt_state, optimizer=optimizer, loss_fn=stub_loss)
    return history


def test_limit_reached_stops_after_one_epoch_and_flags_it():
    # a limit of 0 minutes has passed by the end of the first epoch
    history = run(max_train_minutes=0)
    assert history["train/final_epoch"] == 0
    assert len(history["train/loss"]) == 1
    assert history["train/stopped_by_time"] == 1


def test_limit_ends_every_curriculum_stage_not_just_the_current_one():
    # 4 stages; without leaving the stage loop, each stage would run one epoch (4 in total)
    history = run(max_train_minutes=0,
                  curriculum={"start_fraction": 0.25, "step_fraction": 0.25})
    assert len(history["train/loss"]) == 1
    assert history["train/stopped_by_time"] == 1


def test_no_limit_spends_the_whole_budget_unflagged():
    history = run(max_train_minutes=None)
    assert len(history["train/loss"]) == NUM_EPOCHS
    assert history["train/stopped_by_time"] == 0
