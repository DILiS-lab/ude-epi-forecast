"""
Tests that invalid UDE constructions cannot be built.

The point of naming constructions (rather than letting interaction_level and
interaction_type be chosen independently) is that invalid pairings become
unrepresentable. These tests pin that down from both directions:

  - the factory rejects any name outside CONSTRUCTIONS, including pairings that
    look plausible but were deliberately excluded;
  - if a bogus interaction_type reaches UDE.interaction anyway -- by bypassing
    the factory, as this file does -- it raises rather than silently doing
    nothing.

The second matters because interaction() dispatches on a string. Without the
final `else`, an unrecognised type would fall through the loop leaving the
object untouched, and the run would look like a working pure-prior fit.
"""
import jax.numpy as jnp
import equinox as eqx
import pytest

from src.models.ude import UDE
from src.models.model_utils.ude_consistency import (
    CONSTRUCTIONS,
    construction_factory,
)


class ConstantNN(eqx.Module):
    """Stand-in for a correction network: ignores its input, returns a fixed
    value, so the interaction's arithmetic is the only thing under test."""
    value: jnp.ndarray

    def __call__(self, x):
        return jnp.asarray(self.value)


def _bare_ude(interaction_type, link=lambda u: u, alpha=1.0, nn_value=0.5):
    """A UDE carrying just enough state for interaction() to run.

    Built with object.__new__ so an arbitrary interaction_type can be injected
    without going through construction_factory -- which is the only way to
    reach interaction()'s error path.
    """
    ude = object.__new__(UDE)
    for name, val in [
        ("active_idx", (0,)),
        ("active_alpha", (alpha,)),
        ("nn_raw", (ConstantNN(jnp.asarray(nn_value)),)),
        ("interaction_type", interaction_type),
        ("link", link),
    ]:
        object.__setattr__(ude, name, val)
    return ude


# --- the factory rejects everything outside CONSTRUCTIONS --------------------

def test_gating_is_not_a_construction():
    """gating was dropped from the framework; asking for it must fail loudly."""
    with pytest.raises(ValueError):
        construction_factory("gating")


def test_process_gating_is_not_a_construction():
    with pytest.raises(ValueError):
        construction_factory("process_gating")


def test_derivative_perturbative_is_not_a_construction():
    """The deriv level is additive-only: a conservative derivative correction
    lies in im(B) and is then a process correction, so the level earns its
    place only as the non-conservative option."""
    with pytest.raises(ValueError):
        construction_factory("derivative_perturbative")


def test_derivative_replacement_is_not_a_construction():
    """Replacement exists at process level, where assembly through B protects
    conservation. At deriv level there is no B, so it is excluded."""
    with pytest.raises(ValueError):
        construction_factory("derivative_replacement")


def test_unknown_construction_names_the_valid_options():
    """The error has to be actionable -- a bare KeyError would not be."""
    with pytest.raises(ValueError) as excinfo:
        construction_factory("not_a_construction")
    message = str(excinfo.value)
    assert "process_perturbative" in message
    assert "process_replacement" in message


def test_construction_lookup_is_case_insensitive():
    assert construction_factory("PROCESS_REPLACEMENT") == \
        construction_factory("process_replacement")


# --- every declared construction is well formed -----------------------------

def test_every_construction_resolves_to_a_usable_triple():
    """Guards against a malformed CONSTRUCTIONS entry: each must give a level,
    a type, and a callable link."""
    for name in CONSTRUCTIONS:
        level, itype, link, link_inv = construction_factory(name)
        # additive corrects in an unconstrained coordinate, so it is the one
        # type that needs the link's inverse
        if itype == "additive":
            assert callable(link_inv), name
        assert level in ("process", "parameter", "deriv"), name
        assert itype in ("perturbative", "additive", "replacement", None), name
        assert callable(link), name


def test_only_the_permissible_pairings_are_declared():
    """Pins the set itself, so adding a construction is a deliberate edit here
    rather than something that slips in unnoticed."""
    pairings = {
        (level, itype)
        for level, itype, _, _ in CONSTRUCTIONS.values()
        if itype is not None
    }
    assert pairings == {
        ("process", "perturbative"),
        ("process", "replacement"),
        ("parameter", "perturbative"),
        ("parameter", "additive"),
        ("deriv", "additive"),
    }


# --- a bogus type reaching interaction() raises rather than no-opping --------

def test_interaction_rejects_an_unknown_type():
    ude = _bare_ude("gating")
    with pytest.raises(ValueError):
        ude.interaction([1.0, 2.0], (jnp.asarray(0.5),))


def test_interaction_rejects_none_as_a_type():
    """`none` carries interaction_type None; it must never reach interaction()."""
    ude = _bare_ude(None)
    with pytest.raises(ValueError):
        ude.interaction([1.0, 2.0], (jnp.asarray(0.5),))


def test_unknown_type_does_not_silently_pass_the_object_through():
    """The failure mode this guards: falling through the dispatch would return
    the object unmodified, which is indistinguishable from a pure-prior run."""
    ude = _bare_ude("perturbativ")   # typo, one character short
    with pytest.raises(ValueError):
        ude.interaction([3.0], (jnp.asarray(1.0),))
