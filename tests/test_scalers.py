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