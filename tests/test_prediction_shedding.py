"""
Wastewater observation map (PredictShedding).

PredictShedding observes the shedding compartments times one learnable shedding rate,
y = rho * sum(z[idx]), e.g. rho * (E + I) for SEIRS. rho is stored as log_rho, so it
stays positive and must be a trainable leaf of the model; if it were static, training
would silently keep rho at rho_init.

Model-level checks (the ww_infA preset, including that rho is trainable) are in
test_preset_ww_infA.py.
"""
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import ListConfig

from src.models.model_utils.prediction_maps import PredictShedding

# (number of states, shedding compartments) for different model structures
SHEDDING_CASES = pytest.mark.parametrize("n_states, idx", [
    (3, [1]),       # SIR:     I
    (4, [2]),       # SEIR(S): I only
    (4, [1,2]),     # SEIR(S): E + I
    (4, [1,2,3]),   # SEIR(S): E + I + R
    (5, [1,2,3]),   # SEIAR:   E + I + A
], ids=["SIR-I", "SEIR-I", "SEIR-EI", "SEIR-EIR", "SEIAR-EIA"])


@SHEDDING_CASES
def test_shedding_is_rho_times_shedding_compartments(n_states, idx):
    """PredictShedding returns rho * sum(z[idx]), one value per time point, for different
    model structures and sets of shedding compartments."""
    # values for each compartment for 3 timepoints
    zs = jnp.arange(1, 3 * n_states + 1, dtype=jnp.float32).reshape(3, n_states)
    predictor = PredictShedding(idx=idx, rho_init=300.0)

    predicted = predictor(None, zs, None)

    expected = 300.0 * sum(zs[:, i] for i in idx)
    np.testing.assert_allclose(predicted, expected, rtol=1e-6)
    assert predicted.shape == (3,)


def test_rho_is_stored_in_log_space():
    """rho_init is stored as log_rho = log(rho_init) and the rho property recovers rho_init,
    so rho stays positive during training."""
    predictor = PredictShedding(idx=[1, 2], rho_init=300.0)

    np.testing.assert_allclose(predictor.log_rho, np.log(300.0), rtol=1e-6)
    np.testing.assert_allclose(predictor.rho, 300.0, rtol=1e-6)


@SHEDDING_CASES
def test_idx_from_hydra_listconfig_is_a_tuple_of_ints(n_states, idx):
    """An idx given as a hydra ListConfig is converted to a tuple of plain ints, because idx
    is a static (hashable) field."""
    del n_states
    predictor = PredictShedding(idx=ListConfig(idx), rho_init=1.0)

    assert predictor.idx == tuple(idx)
    assert all(type(i) is int for i in predictor.idx)
