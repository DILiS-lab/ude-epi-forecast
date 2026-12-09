# tests
"""
Unit tests for post_run_analysis

List of tests;

a)  test_r2_is_one_for_a_perfect_fit - pred = obs gives R^2 = 1
b)  test_r2_is_zero_for_predicting_the_mean - pred = mean(obs) everywhere gives R^2 = 0
    (the residual is then exactly the variance of obs)
"""
import numpy as np

from src.utils.post_run_analysis import r2_coefficient_of_determination


# a small rise-and-fall, like a wave of daily cases
OBS = np.array([3., 10., 40., 90., 120., 80., 35., 12.])


def test_r2_is_one_for_a_perfect_fit():
    r2 = r2_coefficient_of_determination(OBS, OBS.copy())

    np.testing.assert_allclose(r2, 1.0)


def test_r2_is_zero_for_predicting_the_mean():
    pred = np.full_like(OBS, OBS.mean())

    r2 = r2_coefficient_of_determination(OBS, pred)

    np.testing.assert_allclose(r2, 0.0, atol=1e-12)
