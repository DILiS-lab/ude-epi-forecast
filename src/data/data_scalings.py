"""
Collection of scaling objects for preprocessing data
"""
from __future__ import annotations
from typing import Self
from abc import abstractmethod
import dataclasses
import numpy as np
import jax.numpy as jnp
import equinox as eqx

class DataScaler(eqx.Module):
    """
    Base structure
    """
    # Value-based hash/eq so DataScaler can be stored as eqx.field(static=True): JAX requires
    # static fields to be hashable, and two scalers fitted to the same data (e.g. one per start
    # of a multistart, each building its own) must compare equal, or every start would trace
    # and compile its training again. Fields are floats, None or numpy arrays.
    def _key(self) -> tuple:
        """
        Returns:
            key - the class and every field; an array as (shape, dtype, bytes)
        """
        out: list = [type(self).__qualname__]
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if hasattr(v, "__array__"):
                a = np.asarray(v)
                out.append((f.name, a.shape, str(a.dtype), a.tobytes()))
            else:
                out.append((f.name, v))
        return tuple(out)

    def __hash__(self) -> int:
        return hash(self._key())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DataScaler) and self._key() == other._key()

    @classmethod
    @abstractmethod
    def fit(cls, data: np.ndarray)-> Self:
        """
        fit
        """
        raise NotImplementedError

    @abstractmethod
    def transform(self,
                  data: np.ndarray,
                  )-> np.ndarray:
        """
        Transform from raw to scaled data
        """
        raise NotImplementedError

    @abstractmethod
    def inverse_transform(self,
                          data: np.ndarray,
                          )-> np.ndarray:
        """
        Transform back to raw data
        """
        raise NotImplementedError





class IdentityScaler(DataScaler):
    """
    does nothing
    """
    max_val: float = 1.0

    @classmethod
    def fit(cls, data: np.ndarray)-> Self:
        """
        does nothing
        """
        del data
        return cls()

    def transform(self,
                  data:np.ndarray,
                  )-> np.ndarray:
        """
        does nothing
        """
        data = jnp.asarray(data, dtype=jnp.float32)
        return data

    def inverse_transform(self,
                          data: np.ndarray,
                          )-> np.ndarray:
        """
        does nothing
        """
        data = jnp.asarray(data, dtype=jnp.float32)
        return data


class MinMaxScaler(DataScaler):
    """
    Docstring for MinMaxScaler
    """
    min_val: np.ndarray
    max_val: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray)->Self:
        """
        Docstring for fit
        """
        data = np.asarray(data, dtype=np.float32)
        min_val = np.min(data, axis=0)
        max_val = np.max(data, axis=0)

        return cls(min_val=min_val, max_val=max_val)

    def transform(self,
                  data: np.ndarray,)->np.ndarray:
        """
        Docstring for transform
        """
        if self.min_val is None:
            raise ValueError("Scaler not fitted yet.")

        denom = self.max_val - self.min_val
        denom = jnp.where(denom == 0, 1.0, denom)
        data = jnp.asarray(data, dtype=jnp.float32)
        return (data - self.min_val) / denom


    def inverse_transform(self,
                          data: np.ndarray,)-> np.ndarray:
        """
        Docstring for inverse_transform
        """
        if self.min_val is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        return data * (self.max_val - self.min_val) + self.min_val





class MaxScaler(DataScaler):
    """
    Docstring for MaxScaler
    """
    max_val: float

    @classmethod
    def fit(cls, data: np.ndarray)->Self:
        """
        Docstring for fit
        """
        data = np.asarray(data, dtype=np.float32)
        max_val = float(np.max(data, axis=0))
        return cls(max_val=max_val)

    def _denom(self) -> jnp.ndarray:
        """
        Scale shared by transform and inverse_transform, so that one undoes the
        other exactly. All-zero data (max_val == 0) falls back to no scaling.
        """
        return jnp.where(self.max_val == 0, 1.0, self.max_val)

    def transform(self, data: np.ndarray,
                  )-> np.ndarray:
        """
        Docstring for transform
        """
        if self.max_val is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        return data / self._denom()

    def inverse_transform(self, data: np.ndarray,
                          )-> np.ndarray:
        """
        Docstring for inverse_transform
        """
        if self.max_val is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        return data * self._denom()




class StandardScaler(DataScaler):
    """
    Docstring for StandardScaler
    """
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray)-> Self:
        """
        Calculate fit for
        """
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        # Avoid division by zero
        std = np.where(std == 0, 1.0, std)

        # Return new instance with fitted values
        return cls(mean=mean, std=std)

    def transform(self,
                  data: np.ndarray,
                  )-> np.ndarray:
        """
        Docstring for transform
        """
        if self.mean is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        return (data - self.mean) / self.std

    def inverse_transform(self,
                          data: np.ndarray,
                          )-> np.ndarray:
        """
        Docstring for inverse_transform
        """
        if self.mean is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        return data * self.std + self.mean


class LogStdScaler(DataScaler):
    """
    Applies
    x_log = log10(1+x)
    x_out = (x_log - mean) /std

    Inverse
    x = 10^(x_out * std + mean) -1

    Added one to the data to avoid log(0)
    """
    mean: np.ndarray
    std: np.ndarray
    eps: float = 1e-10

    @classmethod
    def fit(cls, data: np.ndarray)-> Self:
        """
        fit data
        """
        data = np.asarray(data, dtype=np.float32)
        if np.any(data < 0):
            raise ValueError("Log standard only defined on positive data")
        data_log = np.log10(1.0 + data)
        mean = np.mean(data_log, axis=0)
        std = np.std(data_log, axis=0)
        return cls(mean=mean, std=std)

    def transform(self,
                  data: np.ndarray,
                  )-> np.ndarray:
        """
        forward
        """
        if self.mean is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        data_log = jnp.log10(1.0 + data)
        std_safe = jnp.maximum(self.std, self.eps)
        scaled_data = (data_log - self.mean) / std_safe
        return scaled_data

    def inverse_transform(self,
                          data: np.ndarray,
                          )-> np.ndarray:
        """
        back
        """
        if self.mean is None:
            raise ValueError("Scaler not fitted yet.")
        data = jnp.asarray(data, dtype=jnp.float32)
        data_log = data * self.std + self.mean
        data_raw = jnp.power(10.0, data_log) - 1.0
        data_raw_safe = jnp.maximum(data_raw, 0.0)
        return data_raw_safe




SCALER_REGISTRY: dict[str,type[DataScaler]] = {
    "standard" : StandardScaler,
    "max" : MaxScaler,
    "minmax" : MinMaxScaler,
    # identity / no scaling
    "identity" : IdentityScaler,
    # log
    "log_standard": LogStdScaler,
}



## return = type[DataScaler]
# since it returns the class not an instance
def scaler_factory(choice: str)-> type[DataScaler]:
    """
    Simple function to allow string calling of
    observation scaling
    """
    choice = choice.lower()
    if choice not in SCALER_REGISTRY:
        raise ValueError(f"Unknown scaler choice: {choice}")
    return SCALER_REGISTRY[choice]
