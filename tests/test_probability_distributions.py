"""
Unit tests for src/models/model_utils/probability_distributions.py

Classes are instantiated.

parameterisation;
    (  lower  <  min_value  <  max_value  <  upper    )

np.testing.assert_allclose() - correct for float equivalence checking

Tests:
    test_from_unit_is_increasing        - larger u gives a larger value, for every distribution
    test_log_uniform_is_uniform_in_log  - log of the value is uniform in u
    test_log_uniform_midpoint           - u = 0.5 maps to the geometric mean
    test_log_normal_median              - u = 0.5 maps to the median on an interval centred on it

"""
import numpy as np
import pytest
from src.models.model_utils.probability_distributions import Uniform, LogUniform, LogNormal

DISTS = [
    Uniform(min_value=0.1, max_value=0.9),
    LogUniform(min_value=0.1, max_value=0.9),
    LogNormal(min_value=0.15, max_value=0.6, median=0.3, log_std=0.5),
]


# lambda so we can have [Uniform] , [LogUniform]
@pytest.mark.parametrize("dist", DISTS, ids=lambda d: type(d).__name__)
def test_from_unit_is_increasing(dist):
    """
    A larger u gives a larger value. LHS relies on this: evenly spread u's must give
    evenly spread starts.
    """
    us = np.linspace(0.0, 0.99, 10)
    values = np.array([float(dist.from_unit(u)) for u in us])
    assert np.all(np.diff(values) > 0)


# loops over u = entries in the list
@pytest.mark.parametrize("u", [0.0, 0.3, 0.5, 0.9])
def test_log_uniform_is_uniform_in_log(u):
    """
    tests that exp of log uniform is uniform up to tol
    """
    min_value, max_value = 0.1, 0.9
    dist = LogUniform(min_value=min_value, max_value=max_value)
    expected = np.exp(np.log(min_value) + u * (np.log(max_value) - np.log(min_value)))
    np.testing.assert_allclose(float(dist.from_unit(u)), expected, rtol=1e-6)


def test_log_uniform_midpoint():
    """
    just tests the log uniform dist is made correct
    u = 0.5 (midpoint) maps to geometric mean
    """
    min_value, max_value = 0.1, 0.9
    dist = LogUniform(min_value=min_value, max_value=max_value)
    np.testing.assert_allclose(float(dist.from_unit(0.5)), np.sqrt(min_value * max_value), rtol=1e-6)



def test_log_normal_median():
    """
    On an interval centred on the median in log space (median/2 to median*2),
    u = 0.5 maps exactly to the median.
    """
    median = 0.3
    dist = LogNormal(min_value=median / 2, max_value=median * 2, median=median, log_std=0.5)
    np.testing.assert_allclose(float(dist.from_unit(0.5)), median, rtol=1e-6)
