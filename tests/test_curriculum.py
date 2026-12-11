"""
Curriculum staging in the training runner.

Curriculum mode is activated by the presence of a `training.curriculum`
block, and the runner is what turns that block into a list of stage caps
and divides `num_epochs` between them. These tests pin that behaviour:
which stages get built, how the epoch budget is split, that standard
training builds no stages, and that bad combinations fail loudly.

The model here is a local stub, so a failure points at the runner rather
than at any real model or prior.
"""

import jax.numpy as jnp
import equinox as eqx
import optax
import pytest
from omegaconf import OmegaConf

from src.data.data_structures import make_series_data
from src.training.train_runner import training_runner
from src.training.train_step import train_step


N_POINTS = 50

class LineStub(eqx.Module):
    """One trainable scalar, so train_step has a gradient to apply."""
    w: jnp.ndarray

    def __call__(self, model_input, args=None):
        return self.w * model_input.ts


def stub_loss(model, *, model_input, args=None):
    pred = model(model_input, args)
    return jnp.mean((pred - model_input.y) ** 2)


def make_input(n=N_POINTS):
    # days 0..n-1 scaled to [0, 1], as time_scaling: max does
    ts_raw = jnp.arange(n, dtype=jnp.float32)
    return make_series_data(ts_raw=ts_raw, y=2.0 * ts_raw / (n - 1),
                            t0_raw=0.0, grid_step=1.0, t_scale=float(n - 1))


def make_cfg(*, num_epochs, curriculum=None, **overrides):
    training = {
        "num_epochs": num_epochs,
        "loss": "mse",
        "print_every": 0,        # keeps the test quiet
        "diag_every": 0,         # skips diagnostics, so the stub needs no .solve
    }
    training.update(overrides)
    if curriculum is not None:
        training["curriculum"] = curriculum
    return OmegaConf.create({"training": training})


def run(cfg):
    model = LineStub(w=jnp.asarray(0.0))
    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    _, history = training_runner(
        model=model,
        model_input=make_input(),
        cfg=cfg,
        opt_state=opt_state,
        optimizer=optimizer,
        loss_fn=stub_loss,
    )
    return history


def stage_caps_in_order(history):
    """The distinct stage caps, in the order the runner visited them."""
    caps = []
    for cap in history["train/stage_cap"]:
        if not caps or cap != caps[-1]:
            caps.append(int(cap))
    return caps


# --------------------------------------------------------------------------
# which stages get built
# --------------------------------------------------------------------------

def test_curriculum_builds_even_stages():
    cfg = make_cfg(num_epochs=8,
                   curriculum={"start_fraction": 0.4, "step_fraction": 0.2})
    assert stage_caps_in_order(run(cfg)) == [20, 30, 40, 50]


def test_curriculum_last_stage_reaches_full_dataset():
    """A step that does not divide the remainder still ends on train_total."""
    cfg = make_cfg(num_epochs=8,
                   curriculum={"start_fraction": 0.4, "step_fraction": 0.24})
    caps = stage_caps_in_order(run(cfg))
    assert caps == [20, 32, 44, 50]
    assert caps[-1] == N_POINTS


def test_curriculum_step_defaults_to_one():
    cfg = make_cfg(num_epochs=6,
                   curriculum={"start_fraction": 0.96, "step_fraction": 0.02})
    assert stage_caps_in_order(run(cfg)) == [48, 49, 50]


# --------------------------------------------------------------------------
# how num_epochs is divided
# --------------------------------------------------------------------------

def test_num_epochs_is_the_total_not_per_stage():
    """8 epochs over 4 stages is 2 each, not 8 each."""
    cfg = make_cfg(num_epochs=8,
                   curriculum={"start_fraction": 0.4, "step_fraction": 0.2})
    history = run(cfg)
    assert history["train/stage"] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert history["train/n_train"] == [20, 20, 30, 30, 40, 40, 50, 50]
    assert history["train/final_epoch"] == 7


def test_remainder_goes_to_the_final_stage():
    """10 epochs over 4 stages is 2/2/2/4, and still totals 10."""
    cfg = make_cfg(num_epochs=10,
                   curriculum={"start_fraction": 0.4, "step_fraction": 0.2})
    history = run(cfg)
    assert history["train/stage"] == [0, 0, 1, 1, 2, 2, 3, 3, 3, 3]
    assert len(history["train/loss"]) == 10
    assert history["train/final_epoch"] == 9


def test_standard_training_spends_the_whole_budget_on_one_stage():
    history = run(make_cfg(num_epochs=3))
    assert "train/stage_cap" not in history
    assert "train/stage" not in history
    assert "train/n_train" not in history
    assert len(history["train/loss"]) == 3
    assert history["train/final_epoch"] == 2


# --------------------------------------------------------------------------
# guards on bad combinations
# --------------------------------------------------------------------------

def test_start_fraction_rounding_below_two_points_raises():
    """0.02 of 50 points is 1 point — too few to fit, and not silently clamped."""
    cfg = make_cfg(num_epochs=8, curriculum={"start_fraction": 0.02, "step_fraction": 0.2})
    with pytest.raises(ValueError, match="below the minimum"):
        run(cfg)


@pytest.mark.parametrize("frac", [0.0, -0.1, 1.5])
def test_fractions_outside_the_unit_interval_raise(frac):
    cfg = make_cfg(num_epochs=8,
                   curriculum={"start_fraction": frac, "step_fraction": 0.2})
    with pytest.raises(ValueError, match=r"must be in \(0, 1\]"):
        run(cfg)


def test_step_fraction_rounding_to_zero_raises():
    """A step that rounds to no points would never advance the stages."""
    cfg = make_cfg(num_epochs=8,
                   curriculum={"start_fraction": 0.4, "step_fraction": 0.001})
    with pytest.raises(ValueError, match="rounds to 0"):
        run(cfg)


def test_fewer_epochs_than_stages_raises():
    """
    The case this actually guards: a short debug budget meeting a fine-grained
    curriculum. Without it the early stages get zero epochs, only the last one
    trains, and the run silently becomes standard training on the full dataset.
    """
    cfg = make_cfg(num_epochs=3, curriculum={"start_fraction": 0.4, "step_fraction": 0.2})
    with pytest.raises(ValueError, match="no epochs"):
        run(cfg)


def test_fine_grained_curriculum_on_a_debug_budget_raises():
    """0.4/0.02 of 50 points is start 20 step 1, so 31 stages; 10 epochs cannot cover it."""
    cfg = make_cfg(num_epochs=10, curriculum={"start_fraction": 0.4, "step_fraction": 0.02})
    with pytest.raises(ValueError, match="only the final stage would train"):
        run(cfg)


# --------------------------------------------------------------------------
# a stage runs as one scan
# --------------------------------------------------------------------------

def test_scan_matches_per_step_loop():
    """
    The runner scans train_step over a stage (train_epochs); that must give the same
    parameters and losses as calling train_step once per epoch.
    """
    n_epochs = 25
    model_input = make_input()
    optimizer = optax.adam(1e-2)
    model0 = LineStub(w=jnp.asarray(0.0))

    model, opt_state, losses = model0, optimizer.init(eqx.filter(model0, eqx.is_array)), []
    for _ in range(n_epochs):
        model, opt_state, loss = train_step(model, opt_state, optimizer, stub_loss,
                                            model_input=model_input)
        losses.append(float(loss))

    trained, history = training_runner(
        model=model0,
        model_input=model_input,
        cfg=make_cfg(num_epochs=n_epochs),
        opt_state=optimizer.init(eqx.filter(model0, eqx.is_array)),
        optimizer=optimizer,
        loss_fn=stub_loss,
    )
    assert history["train/loss"] == losses
    assert float(trained.w) == float(model.w)
    assert history["train/epoch"] == [float(e) for e in range(n_epochs)]


def test_log_callback_gets_every_epoch_after_training():
    """W&B / MLflow get one row per epoch, as before, with the counters as ints."""
    rows = []
    model = LineStub(w=jnp.asarray(0.0))
    optimizer = optax.adam(1e-3)
    _, history = training_runner(
        model=model,
        model_input=make_input(),
        cfg=make_cfg(num_epochs=8,
                     curriculum={"start_fraction": 0.4, "step_fraction": 0.2}),
        opt_state=optimizer.init(eqx.filter(model, eqx.is_array)),
        optimizer=optimizer,
        loss_fn=stub_loss,
        log_callback=lambda row, step=None: rows.append((step, row)),
    )
    assert [step for step, _ in rows] == list(range(8))
    assert [row["train/stage"] for _, row in rows] == [0, 0, 1, 1, 2, 2, 3, 3]
    for key in ("train/epoch", "train/stage", "train/stage_cap", "train/n_train"):
        assert all(type(row[key]) is int for _, row in rows), key
    assert set(rows[0][1]) == {"train/loss", "train/rmse", "train/epoch",
                               "train/n_train", "train/stage", "train/stage_cap"}
    assert [row["train/loss"] for _, row in rows] == history["train/loss"]
