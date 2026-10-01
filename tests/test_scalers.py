# tests
import numpy as np
import jax.numpy as jnp
from src.data.data_scalings import MaxScaler



def test_max_scaler_roundtrip():
    y = jnp.array([1., 2., 4., 8.])

    scaler = MaxScaler.fit(y)
    y_scaled = scaler.transform(y)
    y_back = scaler.inverse_transform(y_scaled)

    np.testing.assert_allclose(y, y_back, rtol=1e-6, atol=1e-6)


def test_max_scaler_transform_divides_by_max():
    y = jnp.array([1., 2., 4., 8.])

    scaler = MaxScaler.fit(y)

    np.testing.assert_array_equal(scaler.transform(y), y / 8.0)


def test_max_scaler_roundtrip_all_zero_data():
    # max_val == 0: transform falls back to no scaling, and inverse_transform
    # must use the same fallback rather than multiplying by 0
    y = jnp.zeros(4)
    x = jnp.array([1., 2., 3.])

    scaler = MaxScaler.fit(y)
    x_back = scaler.inverse_transform(scaler.transform(x))

    np.testing.assert_array_equal(x, x_back)