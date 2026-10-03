"""
Unit tests for src/models/model_utils/ude_consistency.py

check_kinetic_params_not_corrected_and_trainable is tested with a minimal fake
prior (not a real CompartmentModelBase), so a failure here can only be caused by
the guard's own logic, not by prior/hydra construction.
"""
from src.models.model_utils.ude_consistency import (
    check_kinetic_params_not_corrected_and_trainable,
)


class _FakeKineticParam:
    def __init__(self, trainable):
        self.trainable = trainable


class _FakePrior:
    def __init__(self, **kinetic_models):
        self.kinetic_parameter_names = list(kinetic_models.keys())
        for name, kp in kinetic_models.items():
            setattr(self, name, kp)


def test_warns_when_targeted_param_is_trainable(capsys):
    prior = _FakePrior(beta=_FakeKineticParam(trainable=True),
                        gamma=_FakeKineticParam(trainable=False))
    check_kinetic_params_not_corrected_and_trainable(prior, "parameter", active_idx=(0,))
    out = capsys.readouterr().out
    assert "Warning" in out
    assert "beta" in out


def test_allows_when_targeted_param_is_fixed():
    prior = _FakePrior(beta=_FakeKineticParam(trainable=False),
                        gamma=_FakeKineticParam(trainable=False))
    check_kinetic_params_not_corrected_and_trainable(prior, "parameter", active_idx=(0,))


def test_noop_for_non_parameter_interaction_level():
    # trainable=True must not matter for flow/deriv levels -- the guard only
    # applies when the NN is directly correcting a kinetic parameter.
    prior = _FakePrior(beta=_FakeKineticParam(trainable=True))
    check_kinetic_params_not_corrected_and_trainable(prior, "process", active_idx=(0,))
    check_kinetic_params_not_corrected_and_trainable(prior, "deriv", active_idx=(0,))


def test_only_checks_active_idx():
    # gamma is trainable but not targeted (only index 0, beta, is active) -- must not raise.
    prior = _FakePrior(beta=_FakeKineticParam(trainable=False),
                        gamma=_FakeKineticParam(trainable=True))
    check_kinetic_params_not_corrected_and_trainable(prior, "parameter", active_idx=(0,))


def test_interaction_level_is_case_insensitive(capsys):
    prior = _FakePrior(beta=_FakeKineticParam(trainable=True))
    check_kinetic_params_not_corrected_and_trainable(prior, "Parameter", active_idx=(0,))
    out = capsys.readouterr().out
    assert "Warning" in out
