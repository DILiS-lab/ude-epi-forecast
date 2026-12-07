"""
Tests for plot_latent_states (src/utils/plotting.py): one panel per latent state, two per row.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.utils.plotting import plot_latent_states


@pytest.mark.parametrize("labels", [["S", "I", "R"], ["S", "E", "I", "A", "R"]])
def test_one_panel_per_state_two_per_row(labels):
    """
    An odd number of states fills ceil(n/2) rows of two panels and hides the spare one;
    each shown panel is titled with its state, in order.
    """
    ts = np.arange(10.0)
    compartments = np.random.default_rng(0).random((10, len(labels)))

    fig = plot_latent_states(ts, compartments, labels, split_time=6.0)

    assert len(fig.axes) == 2 * int(np.ceil(len(labels) / 2))
    shown = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in shown] == labels
    plt.close(fig)


def test_shape_mismatch_raises():
    """
    Compartments on a different time axis than ts (e.g. the daily grid vs the observation days)
    are refused instead of being plotted against the wrong times.
    """
    with pytest.raises(ValueError, match="expected"):
        plot_latent_states(np.arange(10.0), np.zeros((12, 3)), ["S", "I", "R"])
