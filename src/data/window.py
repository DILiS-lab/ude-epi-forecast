"""
Need to slice data window for curriculum
"""
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray
from src.data.data_structures import SeriesData

def slice_window(window: SeriesData,
                 idx: slice) -> SeriesData:
    """
    """
    return SeriesData(
        ts=window.ts[idx],
        y=window.y[idx],
    )


def subsample_window(window: SeriesData,
                     key: PRNGKeyArray,
                     n_drop: int) -> SeriesData:
    """
    Randomly drop n_drop observations, preserving time order.
    Use for observation-dropout / irregular-sampling training.
    Not compatible with NCDE (control path requires contiguous points).
    """
    T = int(window.ts.shape[0])
    n_keep = max(2, T - n_drop)
    idx = jax.random.choice(key, T, shape=(n_keep,), replace=False)
    idx = jnp.sort(idx)
    return SeriesData(
        ts=window.ts[idx],
        y=window.y[idx],
    )