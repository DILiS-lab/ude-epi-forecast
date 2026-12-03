"""
Need to make unit tests for the preprocessing functions

1) if a datasethas 1) NaN row and 2) no time_col , we make a time col,
    but need to recall the indexing correctly
2) the dataset window counts those original row positions
3) fractions: y_model = counts / population

"""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
# local
from src.data import load_preprocess


# make a fictious dataset configuration file
def make_data_cfg(path, time_col=None):
    """
    Fictious data config for data_layer (load_preprocess)
    """
    return OmegaConf.create({
        "path": str(path),
        "col": "new_cases",
        "time": {"time_col": time_col},          # None: the row index is the time
        "modelling_space": {"observation_space": "counts"},
    })







def test_make_time_gapped_indexing_correctly(tmp_path):
    """
    check for previous bug
    e.g. bad reporting of y_raw
    If the dataset has no time column we make one
    but we must remember if there was a row with NaN
    """

    # fictious path of what actually happens during our pipeline
    path = tmp_path / "gap.csv"
    cfg = make_data_cfg(path)
    pd.DataFrame({"new_cases": [10, 12, None, 15, 18]}).to_csv(path, index=False)
    cfg.window = None
    # assembles it's own time axis
    raw = load_preprocess(cfg)

     # what we should get
    expected_ts  = [0,1,3,4]   # missing index 2
    expected_y_raw = [10,12,15,18] # no NaN ( as expected )


    np.testing.assert_array_equal(raw.ts_raw , expected_ts)
    np.testing.assert_array_equal(raw.y_raw, expected_y_raw)


def test_window_selects_by_original_row_position(tmp_path):
    """
    The dataset window [start, end] is applied to the time axis, so with no time
    column it counts original row positions, gaps included.
    """
    path = tmp_path / "gap.csv"
    # row 2 is missing, so the time axis after cleaning is [0, 1, 3, 4]
    pd.DataFrame({"new_cases": [10, 12, None, 15, 18]}).to_csv(path, index=False)

    cfg = make_data_cfg(path)
    cfg.window = {"start": 2, "end": 4}   # keep rows 2..4 of the original file

    raw = load_preprocess(cfg)

    # row 2 is gone, so the window holds rows 3 and 4 with their own values.
    # Before the fix the time axis was [0, 1, 2, 3]: the window kept times 2 and 3,
    # i.e. 15 at time 2 and 18 at time 3, both one step too early.
    np.testing.assert_array_equal(raw.ts_raw, [3, 4])
    np.testing.assert_array_equal(raw.y_raw, [15, 18])


def test_fractions_divide_counts_by_population(tmp_path):
    """
    With observation_space "fractions", y_model is the counts divided by the
    population; y_raw stays in counts.
    """
    path = tmp_path / "counts.csv"
    pd.DataFrame({"new_cases": [10, 20]}).to_csv(path, index=False)

    cfg = make_data_cfg(path)
    cfg.modelling_space.observation_space = "fractions"
    # population is read in two places: the config check reads
    # modelling_space.population, the conversion reads data.population
    # (the real configs set one from the other, e.g. covid_counts_max.yaml)
    cfg.modelling_space.population = 100
    cfg.population = 100

    raw = load_preprocess(cfg)

    # 10 / 100 and 20 / 100; float division, so compare with a tolerance
    np.testing.assert_allclose(raw.y_model, [0.1, 0.2])
    # the raw series is untouched, still in counts
    np.testing.assert_array_equal(raw.y_raw, [10, 20])