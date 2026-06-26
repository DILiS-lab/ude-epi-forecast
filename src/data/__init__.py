"""
Init for preprocessing 

layer 1 : load dataset + clean
layer 2 : split + scale
layer 3 : build model input 
"""


#  Data structures
from .data_structures import (
    RawTimeSeries,
    DatasetMetaData,
    SplittingStruct,
    ExpData,
    SeriesData,
)


# Layer 1: raw data
from .preprocess import (

    # layer 1 pipeline functions
    load_and_preprocess,
    preprocessing_orchestrator,

    # helpers
    _dataset_subset,
    _data_config_check,
    _build_raw_series,
    _convert_time_bounds,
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
from .data_pipeline import run_preprocessing


__all__ = [
    # layer 1
    "load_and_preprocess",
    # layer 2
    "build_exp_data",
    # full pipeline
    "run_preprocessing",
    # data structures
    "RawTimeSeries",
    "DatasetMetaData",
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
