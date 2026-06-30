"""
Init for preprocessing 

layer 1 : load dataset + clean
layer 2 : split + scale
layer 3 : build model input 
"""


#  Data structures
from .data_structures import (
    RawTimeSeries,
    SplittingStruct,
    ExpData,
    SeriesData,
)


# Layer 1: raw data
from .preprocess import (

    # layer 1 pipeline function
    load_preprocess,

    # helpers
    _dataset_subset,
    _data_config_check,
    _build_raw_series,
    _dataframe_cleaning,
    _convert_to_fractions,
    _normalize_time_value,
)

# --- Scalers ---
from .data_scalings import (
    DataScaler,
    IdentityScaler,
    StandardScaler,
    MinMaxScaler,
    MaxScaler,
    LogStdScaler,
    scaler_factory,
    )


# Layer 2: experiment setup (split + scale)
from .experiment_setup import build_exp_data

# Full pipeline convenience entry point
from .data_loader import run_preprocessing, load_dataset


__all__ = [
    # layer 1
    "load_preprocess",
    # layer 2
    "build_exp_data",
    # full pipeline
    "run_preprocessing",
    "load_dataset",
    # data structures
    "RawTimeSeries",
    "SplittingStruct",
    "ExpData",
    "SeriesData",
    # scaler classes
    "DataScaler",
    "IdentityScaler",
    "StandardScaler",
    "MinMaxScaler",
    "MaxScaler",
    "LogStdScaler",
    # scaler factory
    "scaler_factory",
]
