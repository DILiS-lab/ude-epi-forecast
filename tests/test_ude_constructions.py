"""
Tests for the named UDE constructions (CONSTRUCTIONS in ude_consistency.py):
each name maps to the interaction level and type it stands for, and a name
that is not in the table is rejected.
"""
import pytest

from src.models.model_utils.ude_consistency import CONSTRUCTIONS, construction_factory


@pytest.mark.parametrize("name, level, itype", [
    ("process_perturbative", "process",   "perturbative"),
    ("parameter_additive",   "parameter", "additive"),
    ("derivative_additive",  "deriv",     "additive"),
])
def test_construction_names_map_to_their_level_and_type(name, level, itype):
    assert construction_factory(name) == (level, itype)


def test_none_is_a_pure_prior_with_no_interaction_type():
    _, itype = construction_factory("none")
    assert itype is None


def test_names_are_case_insensitive():
    assert construction_factory("Process_Perturbative") == CONSTRUCTIONS["process_perturbative"]


@pytest.mark.parametrize("name", ["gating", "process_gating", "derivative_perturbative",
                                  "derivative_replacement", "parameter_replacement"])
def test_unnamed_pairings_are_rejected(name):
    with pytest.raises(ValueError, match="Unknown construction"):
        construction_factory(name)
