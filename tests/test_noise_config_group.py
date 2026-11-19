"""
Noise model config group (configs/noise/).

One choice, noise=<name>, sets both the wrapper around the architecture's prediction map
(built in BaseODE) and the likelihood the training configs read via
loss: ${noise.likelihood}. check_loss_matches_predictor catches a hand-made mismatch at
startup (a noise likelihood without its wrapper runs silently with nonsense).
"""
import os

import jax
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# importing run_forecast registers the ${...} resolvers the configs use
import run_forecast  # noqa: F401
from src.data import load_preprocess, build_exp_data
from src.models.model_builder import build_model
from src.models.model_utils.prediction_maps import (
    HeteroscedasticNoise, NegBinNoise, PredictFlow,
)
from src.training.loss_functions import check_loss_matches_predictor

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
BASE = ["architecture=process_perturbative", "priors=sir", "data=early_covid_no_scaling"]


def _compose(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=overrides)


def _build(cfg):
    exp_data = build_exp_data(cfg, load_preprocess(cfg.data))
    return build_model(cfg, exp_data=exp_data, key=jax.random.PRNGKey(0), ode_start={})


@pytest.mark.parametrize("noise, loss", [
    ("none", "mse"), ("poisson", "poisson_nll"), ("negbin", "neg_binom"),
    ("lognormal", "lognormal_nll"), ("heteroscedastic", "nll"),
])
def test_noise_choice_sets_the_training_loss(noise, loss):
    """loss: ${noise.likelihood} in the training config resolves to the noise model's
    likelihood, as a plain string (the loss registry path)."""
    cfg = _compose(BASE + [f"noise={noise}"])

    assert cfg.training.loss == loss


def test_noise_none_keeps_the_architecture_map():
    """Default noise: the predictor is the architecture's map, not wrapped."""
    model = _build(_compose(BASE))

    assert isinstance(model.predictor, PredictFlow)


def test_noise_negbin_wraps_the_architecture_map():
    """noise=negbin wraps the architecture's PredictFlow; the mean map is the built object,
    not a DictConfig (hydra converts objects passed straight to instantiate)."""
    model = _build(_compose(BASE + ["noise=negbin"]))

    assert isinstance(model.predictor, NegBinNoise)
    assert isinstance(model.predictor.mean_map, PredictFlow)


def test_heteroscedastic_preset_builds_heteroscedastic_noise():
    """presets=heteroscedastic (process_perturbative + override /noise: heteroscedastic) gives
    HeteroscedasticNoise around PredictFlow and the nll loss."""
    cfg = _compose(["presets=heteroscedastic"])
    model = _build(cfg)

    assert isinstance(model.predictor, HeteroscedasticNoise)
    assert isinstance(model.predictor.mean_map, PredictFlow)
    assert cfg.training.loss == "nll"


def _combined(*fns):
    return OmegaConf.create({"_target_": "src.training.loss_functions.CombinedLoss",
                             "terms": [{"fn": f, "weight": 1.0} for f in fns]})


@pytest.mark.parametrize("loss_cfg, predictor", [
    ("neg_binom", PredictFlow(flow_index=0)),
    ("nll", NegBinNoise(mean_map=PredictFlow(flow_index=0))),
    (_combined("lognormal_nll", "l2_reg"), NegBinNoise(mean_map=PredictFlow(flow_index=0))),
], ids=["negbin-on-plain-map", "nll-on-negbin", "combined-lognormal-on-negbin"])
def test_likelihood_without_its_predictor_raises(loss_cfg, predictor):
    """A noise likelihood with the wrong (or no) noise wrapper fails at startup."""
    with pytest.raises(ValueError, match="needs prediction map"):
        check_loss_matches_predictor(loss_cfg, predictor)


def test_regularisers_alongside_the_likelihood_pass():
    """CombinedLoss(likelihood + regularisers) with the matching wrapper passes silently."""
    check_loss_matches_predictor(_combined("neg_binom", "l2_reg", "deriv_nn_reg"),
                                 NegBinNoise(mean_map=PredictFlow(flow_index=0)))


def test_point_loss_on_noise_wrapper_warns_only(capsys):
    """mse on a NegBinNoise model is a valid warm-up stage: no error, a printed warning
    that log_r is not trained by this loss."""
    check_loss_matches_predictor("mse", NegBinNoise(mean_map=PredictFlow(flow_index=0)))

    assert "does not train" in capsys.readouterr().out
