"""
Tests for check_kinetic_params_not_corrected_and_trainable (ude_consistency.py).

The check prints a warning when the network corrects a kinetic parameter that
is also trainable: the trained value and the network's correction can then
trade off against each other, so neither is identifiable on its own.

The prior here is a minimal stand-in (not a real compartment model), so a
failure can only come from the check itself.
"""
from src.models.model_utils.ude_consistency import (
    check_kinetic_params_not_corrected_and_trainable,
)


# --- test helpers --------------------------------------------------------------

class _FakeKineticParam:
    """Stand-in kinetic parameter: only the `trainable` flag matters here."""
    def __init__(self, trainable):
        self.trainable = trainable


class _FakePrior:
    """Stand-in prior with kinetic parameters beta (index 0) and gamma (index 1)."""
    def __init__(self, beta_trainable, gamma_trainable=False):
        self.kinetic_parameter_names = ["beta", "gamma"]
        self.beta = _FakeKineticParam(beta_trainable)
        self.gamma = _FakeKineticParam(gamma_trainable)


def _warning_printed(capsys):
    """True if the check printed its warning (it prints rather than raises)."""
    return "Warning" in capsys.readouterr().out


# --- tests ---------------------------------------------------------------------

def test_warns_when_the_corrected_parameter_is_trainable(capsys):
    prior = _FakePrior(beta_trainable=True)
    check_kinetic_params_not_corrected_and_trainable(prior, "parameter", active_idx=(0,))
    out = capsys.readouterr().out
    assert "Warning" in out
    assert "beta" in out


def test_no_warning_when_the_corrected_parameter_is_fixed(capsys):
    prior = _FakePrior(beta_trainable=False)
    check_kinetic_params_not_corrected_and_trainable(prior, "parameter", active_idx=(0,))
    assert not _warning_printed(capsys)


def test_no_warning_at_process_or_derivative_level(capsys):
    """Only a parameter-level construction corrects a kinetic parameter, so a
    trainable beta does not matter at the other levels."""
    prior = _FakePrior(beta_trainable=True)
    check_kinetic_params_not_corrected_and_trainable(prior, "process", active_idx=(0,))
    check_kinetic_params_not_corrected_and_trainable(prior, "deriv", active_idx=(0,))
    assert not _warning_printed(capsys)


def test_only_the_corrected_parameters_are_checked(capsys):
    """
    testing to make sure the warning about (trainable and NN on same parameter)
    doesn't accidentally go off on any trainable parameter
    """
    prior = _FakePrior(beta_trainable=False, gamma_trainable=True)
    check_kinetic_params_not_corrected_and_trainable(prior, "parameter", active_idx=(0,))
    assert not _warning_printed(capsys)
