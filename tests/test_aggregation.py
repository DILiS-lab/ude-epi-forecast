# tests
"""
Unit tests for aggregation functions and behaviour
- hydra_aggreagator, AutomatedMultirunAggregator

Each run in a swweep returns a status

Status      run_info.json             results,config   run_summary.csv
complete    {"status": "completed"}   yes              yes, via write_run_summary(run_dir)
failed      {"status": "failed"}      no               no
killed      {"status": "running"}     no               no
missing     no file                   no               no
old run     {}, or no file            yes              no



List of tests;

_fake_run - helper: one fake run folder for a given status (table above), no training

a)  test_update_run_info_keeps_earlier_fields - each run_info.json update keeps the other fields;
    the first one creates the file
b)  test_horizon_aggregator_puts_runs_on_one_time_grid - rolling origin: runs of different
    lengths on one day grid, NaN outside a run's window and for a failed run; train_end column
c)  test_load_sweep_records_how_every_run_ended - a record per launched run with its status
    and error; only completed runs loaded; an old run with results counts as completed
d)  test_old_run_without_run_summary_is_aggregated - summary_table builds the row of a run
    from before run_summary.csv
e)  test_summary_status_and_arrays_line_up - summary = completed runs, status = all runs,
    array rows in the summary's run order
f)  test_aggregating_twice_gives_the_same_result - same folder, same tables, run folders keep
    their plots, no copies made
g)  test_callback_picks_the_aggregator_and_never_raises - train_end swept -> horizon, else
    default; a failing aggregation prints ✗ and doesn't raise
h)  test_sweep_values_single_value_cancels_a_preset_sweep - priors=sir on the command line
    cancels the preset's priors sweep
i)  test_multistart_preset_registers_both_callbacks - lhs_sir_synthetic composes with both the
    aggregate and the ode_init_table callbacks

1)  test_scalar_or_nan_reads_scalar - a scalar in the npz comes back as a float
2)  test_scalar_or_nan_missing_key_returns_nan - a key the run didn't save gives NaN
3)  test_scalar_or_nan_vector_returns_nan - an array (not a scalar) gives NaN
4)  test_select_reads_nested_value - _select reads a nested config key
5)  test_select_missing_value_returns_default - a missing key gives "none"
6)  test_construction_columns_for_a_named_construction - level and type from CONSTRUCTIONS
7)  test_construction_columns_for_a_run_saved_before_constructions - old runs: level and type
    read from the config fields
8)  test_construction_columns_for_a_pure_prior - construction none: all "none"
9)  test_construction_columns_for_an_mlp - no model block: all "none"
10) test_sweep_values_reads_preset_and_command_line_sweeps - swept keys from preset and command
    line; a plain override is not a sweep; the command line replaces the preset's list
11) test_comparison_plots_made_per_swept_axis - three comparison plots per swept key with a
    summary column, none for a key without one
12) test_short_error_names_known_errors_and_keeps_one_line_of_others - max_steps gets its short
    name, any other error its first line
13) test_copy_plots_sorts_completed_runs_by_plot_and_keeps_the_originals - one folder per plot
    name under plots/runs/, only completed runs, runs keep theirs, twice works
14) test_copy_plots_refuses_to_guess_between_aggregate_folders - two aggregate_* folders and no
    out_dir: stops and names them
15) test_status_table_has_a_column_per_swept_setting - swept settings are columns, also for a
    failed run; a setting all runs share is not
"""
import json
import pytest
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from hydra import compose, initialize_config_dir

from src.utils import hydra_callbacks
from src.utils.config_resolvers import register_config_resolvers
from src.utils.hydra_aggregator import (scalar_or_nan, _select, _construction_columns,
                                        write_run_summary, horizon_aggregator, load_sweep,
                                        aggregate_multirun, copy_plots, plot_by_train_end)
from src.utils.save_run import update_run_info

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
from src.utils.printing_reporting import sweep_values, short_error



def _fake_run(sweep_dir, num, status= "completed", * , old=False, error="",
              n_t=10, train_end=None, n_epochs=5):
    """
    One numbered run folder <sweep_dir>/<num>/, as main.py leaves it for that status
    (see the table above). No training.

    Returns:
        run_dir - the folder that was made

    Args:
        sweep_dir - the fake multirun folder (tmp_path)
        num - the job number, e.g. 3 for <sweep_dir>/3/
        status - "completed" | "failed" | "killed" | "missing"
        old - completed run from before run_summary.csv and status existed
        error - the error message a failed run saves
        n_t - number of time points the run predicts (days 0 .. n_t-1)
        train_end - written into the config as experiments.train_end (rolling-origin runs);
            None = not set
        n_epochs - length of the training loss curve (shorter = the run stopped early)
    """
    # 1) the run folder and its hydra_config/ folder
    run_dir = Path(sweep_dir) / str(num)
    hydra_dir = run_dir / "hydra_config"
    hydra_dir.mkdir(parents=True)

    # 2) overrides.yaml for every status (status_table reads it for failed runs too)
    OmegaConf.save(OmegaConf.create([f"experiments.seed={num}"]), hydra_dir / "overrides.yaml")

    # 3) run_info.json from the status; a "missing" run never wrote one
    if old:
        run_info = {}                     # from before run_info.json had a status field
    elif status == "completed":
        run_info = {"status": "completed"}
    elif status == "failed":
        run_info = {"status": "failed", "error": error}
    elif status == "killed":
        run_info = {"status": "running"}  # main never got to write completed / failed
    else:
        run_info = None
    if run_info is not None:
        (run_dir / "run_info.json").write_text(json.dumps(run_info), encoding="utf-8")

    # 4) completed or old only: config.yaml and the results npz
    if status == "completed":
        # the two keys extract_scalar_row reads directly; the rest have defaults
        experiments = {"seed": num}
        if train_end is not None:
            experiments["train_end"] = train_end   # read by horizon_aggregator
        OmegaConf.save(OmegaConf.create({"training": {"num_epochs": 5},
                                         "experiments": experiments}),
                       hydra_dir / "config.yaml")
        # ** because "train/loss" has a slash, so it can't be a keyword argument
        np.savez(run_dir / "testing_mlp_results.npz", **{
            "train/loss": np.linspace(1.0, 0.1, n_epochs),
            "preds_raw": np.full(n_t, float(num)),   # differs per run, so rows can be told apart
            "ts_raw": np.arange(n_t, dtype=float),
            "y_raw": np.ones(n_t),
        })

    # 5) completed only, not old: the run's summary row, as main.py writes it after save_run
    if status == "completed" and not old:
        write_run_summary(run_dir)

    return run_dir


def test_update_run_info_keeps_earlier_fields(tmp_path):
    """
    main.py writes run_info.json in steps (run records, start, status, resources): each update
    adds or replaces its own fields and keeps the rest; the first update creates the file.
    If an update dropped earlier fields, a run would lose its status and the aggregator
    would count it as no_results.
    """
    update_run_info(tmp_path, status="running")       # no run_info.json yet: created
    update_run_info(tmp_path, start={"beta": 0.3})
    update_run_info(tmp_path, status="completed")     # replaced, start kept

    info = json.loads((tmp_path / "run_info.json").read_text(encoding="utf-8"))
    assert info == {"status": "completed", "start": {"beta": 0.3}}


def test_horizon_aggregator_puts_runs_on_one_time_grid(tmp_path):
    """
    Rolling origin: train_end slides, so the runs predict different numbers of days.
    predictions_grid.csv puts every launched run on one day grid (NaN outside a run's window,
    a failed run all NaN); train_end is a summary column; rolling_origin_summary.csv is written.
    """
    _fake_run(tmp_path, 0, n_t=6, train_end=4)      # predicts days 0-5, value 0.0
    _fake_run(tmp_path, 1, n_t=8, train_end=6)      # predicts days 0-7, value 1.0
    _fake_run(tmp_path, 2, "failed", error="ValueError: boom")

    result = horizon_aggregator(tmp_path)

    assert list(result.summary["train_end"]) == [4, 6]
    assert (result.out_dir / "rolling_origin_summary.csv").exists()

    grid = pd.read_csv(result.out_dir / "predictions_grid.csv", index_col=0)
    assert grid.shape == (3, 8)                     # 3 launched runs, days 0-7
    assert grid.loc[0, "5"] == 0.0                  # inside run 0's window
    assert np.isnan(grid.loc[0, "7"])               # past run 0's window
    assert grid.loc[1, "7"] == 1.0
    assert grid.loc[2].isna().all()                 # the failed run


def test_rolling_origin_gets_ensemble_plots_per_cut_off(tmp_path):
    """
    Rolling origin: predictions only stack within one cut-off, so each cut-off gets its own
    trajectory and loss plots. A run that stopped early (3 of 5 epochs) is NaN-padded into
    train_loss instead of dropping the loss plots.
    """
    _fake_run(tmp_path, 0, n_t=6, train_end=4)
    _fake_run(tmp_path, 1, n_t=6, train_end=4, n_epochs=3)   # stopped early
    _fake_run(tmp_path, 2, n_t=8, train_end=6)
    _fake_run(tmp_path, 3, n_t=8, train_end=6)

    result = horizon_aggregator(tmp_path)
    assert result.arrays["train_loss"].shape == (4, 5)
    assert np.isnan(result.arrays["train_loss"][1, 3:]).all()     # padded after epoch 3

    saved = plot_by_train_end(result, ["experiments.train_end", "experiments.seed"])
    assert sorted(path.name for path in saved) == sorted(
        f"{kind}_seed_train_end_{k}.png" for k in (4, 6)
        for kind in ("trajectory_aggregated", "trajectory_aggregated_data_range",
                     "loss_aggregated"))
    assert all(path.exists() for path in saved)


def test_load_sweep_records_how_every_run_ended(tmp_path):
    """
    Every launched run gets a record with its status (read_status), failed ones included,
    so no run is silently dropped; only completed runs are loaded. A run from before
    run_info.json had a status, with a results file, counts as completed.
    """
    _fake_run(tmp_path, 0)
    _fake_run(tmp_path, 1, "failed", error="ValueError: boom")
    _fake_run(tmp_path, 2, "killed")
    _fake_run(tmp_path, 3, "missing")
    _fake_run(tmp_path, 4, old=True)

    records = load_sweep(tmp_path)

    assert [(rec.run_num, rec.status, rec.error) for rec in records] == [
        (0, "completed", ""),
        (1, "failed", "ValueError: boom"),
        (2, "killed", ""),
        (3, "missing", ""),
        (4, "completed", ""),
    ]
    assert [rec.run is not None for rec in records] == [True, False, False, False, True]


def test_old_run_without_run_summary_is_aggregated(tmp_path):
    """
    Runs from before run_summary.csv existed are aggregated: summary_table builds their row.
    (Before the 2026-11-07 fix they were marked no_results and old sweeps aggregated to nothing.)
    """
    _fake_run(tmp_path, 0, old=True)

    result = aggregate_multirun(tmp_path)

    assert list(result.summary["run_num"]) == [0]
    assert list(result.status["status"]) == ["completed"]


def test_summary_status_and_arrays_line_up(tmp_path):
    """
    sweep_summary.csv has the completed runs, sweep_status.csv every launched run, and row i
    of each stacked array belongs to run arrays["run_num"][i], the same order as the summary.
    The plots rely on that order.
    """
    _fake_run(tmp_path, 0)
    _fake_run(tmp_path, 1, "failed", error="ValueError: boom")
    _fake_run(tmp_path, 2)
    _fake_run(tmp_path, 3, "killed")

    result = aggregate_multirun(tmp_path)

    assert list(result.summary["run_num"]) == [0, 2]
    assert list(result.status["run_num"]) == [0, 1, 2, 3]
    assert list(result.arrays["run_num"]) == [0, 2]
    # _fake_run fills preds_raw with the run number, so each row says whose it is
    assert result.arrays["preds_raw"][:, 0].tolist() == [0.0, 2.0]


def test_aggregating_twice_gives_the_same_result(tmp_path):
    """
    Aggregating a sweep again (by hand, from a notebook) reuses the folder and rewrites the
    same tables; it copies no plots (copy_plots is called by hand), the run folders keep theirs.
    """
    _fake_run(tmp_path, 0)
    _fake_run(tmp_path, 1, "failed", error="ValueError: boom")
    plots_dir = tmp_path / "0" / "plots"
    plots_dir.mkdir()
    (plots_dir / "master_panel.png").write_bytes(b"not a real png")

    first = aggregate_multirun(tmp_path)
    first_summary = (first.out_dir / "sweep_summary.csv").read_text(encoding="utf-8")
    second = aggregate_multirun(tmp_path)

    assert second.out_dir == first.out_dir
    assert (second.out_dir / "sweep_summary.csv").read_text(encoding="utf-8") == first_summary
    assert (plots_dir / "master_panel.png").exists()                       # the run kept it
    assert not (second.out_dir / "plots" / "runs").exists()                # no copies


def test_callback_picks_the_aggregator_and_never_raises(tmp_path, monkeypatch, capsys):
    """
    on_multirun_end uses horizon_aggregator when experiments.train_end is swept (rolling
    origin) and aggregate_multirun otherwise. If aggregation fails it prints ✗ and returns:
    the runs are on disk and Hydra would only warn about an exception from a callback.
    """
    called = []

    def fake_default(multirun_dir, out_dir):
        called.append("default")

    def fake_horizon(multirun_dir, out_dir):
        called.append("horizon")

    # stand-ins, so only the choice of aggregator is tested (no folders, plots or printing)
    monkeypatch.setattr(hydra_callbacks, "aggregate_multirun", fake_default)
    monkeypatch.setattr(hydra_callbacks, "horizon_aggregator", fake_horizon)
    monkeypatch.setattr(hydra_callbacks, "plot_aggregate", lambda result, keys: None)
    monkeypatch.setattr(hydra_callbacks, "print_multirun_end", lambda result, t_start: None)

    def multirun_config(task):
        # the parts of the multirun config the callback reads (no HydraConfig needed)
        return OmegaConf.create({"hydra": {
            "sweep": {"dir": str(tmp_path)},
            "sweeper": {"params": None},
            "overrides": {"task": task},
        }})

    callback = hydra_callbacks.AutomatedMultirunAggregator()
    callback.on_multirun_end(multirun_config(["experiments.seed=0,1"]))
    callback.on_multirun_end(multirun_config(["experiments.train_end=20,30"]))
    assert called == ["default", "horizon"]

    def failing_aggregator(multirun_dir, out_dir):
        raise RuntimeError("disk full")

    monkeypatch.setattr(hydra_callbacks, "aggregate_multirun", failing_aggregator)
    callback.on_multirun_end(multirun_config(["experiments.seed=0,1"]))   # must not raise
    assert "✗ Aggregation failed: RuntimeError: disk full" in capsys.readouterr().out


def test_sweep_values_single_value_cancels_a_preset_sweep():
    """
    A preset sweeps priors, the command line says priors=sir: Hydra runs one prior (a later
    single value replaces an earlier sweep), so priors is not swept. Before the 2026-11-07 fix
    the header still counted every prior and comparison plots were made for it.
    """
    cfg = OmegaConf.create({"hydra": {
        "sweeper": {"params": {"priors": "si,sir"}},
        "overrides": {"task": ["priors=sir", "experiments.seed=1,2"]},
    }})
    assert sweep_values(cfg) == {"experiments.seed": ["1", "2"]}


def test_multistart_preset_registers_both_callbacks():
    """
    A multistart preset gets the aggregation callback from config.yaml and the start-table
    callback from its ode_init group. They sit under different keys (aggregate,
    ode_init_table), so composing the preset keeps both.
    """
    register_config_resolvers()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=["presets=lhs_sir_synthetic"],
                      return_hydra_config=True)

    callbacks = cfg.hydra.callbacks
    assert callbacks.aggregate._target_ == "src.utils.hydra_callbacks.AutomatedMultirunAggregator"
    assert callbacks.ode_init_table._target_ == "src.utils.hydra_callbacks.WriteOdeInitTable"




def test_scalar_or_nan_reads_scalar():
    arrays = {"forecast/rmse": np.array(0.25)}
    assert scalar_or_nan(arrays, "forecast/rmse") == 0.25


def test_scalar_or_nan_missing_key_returns_nan():
    arrays = {}
    assert np.isnan(scalar_or_nan(arrays, "missing"))


def test_scalar_or_nan_vector_returns_nan():
    arrays = {"train/loss": np.array([1.0, 0.5])}
    assert np.isnan(scalar_or_nan(arrays, "train/loss"))


def test_select_reads_nested_value():
    cfg = OmegaConf.create({"models": {"model": {"interaction_type": "multiplicative"}}})
    assert _select(cfg, "models.model.interaction_type") == "multiplicative"


def test_select_missing_value_returns_default():
    cfg = OmegaConf.create({"models": {"name": "mlp"}})
    assert _select(cfg, "models.model.interaction_type") == "none"


def test_construction_columns_for_a_named_construction():
    cfg = OmegaConf.create({"architecture": {"model": {"construction": "parameter_additive"}}})
    assert _construction_columns(cfg) == {
        "construction": "parameter_additive",
        "interaction_level": "parameter",
        "interaction_type": "additive",
    }


def test_construction_columns_for_a_run_saved_before_constructions():
    """Old runs carry the level and type fields directly and no construction."""
    cfg = OmegaConf.create({"architecture": {"model": {
        "interaction_level": "process", "interaction_type": "perturbative"}}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "process",
        "interaction_type": "perturbative",
    }


def test_construction_columns_for_a_pure_prior():
    cfg = OmegaConf.create({"architecture": {"model": {"construction": "none"}}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "none",
        "interaction_type": "none",
    }


def test_construction_columns_for_an_mlp():
    cfg = OmegaConf.create({"architecture": {"name": "mlp"}})
    assert _construction_columns(cfg) == {
        "construction": "none",
        "interaction_level": "none",
        "interaction_type": "none",
    }


def test_sweep_values_reads_preset_and_command_line_sweeps():
    """Swept keys come from the preset (hydra.sweeper.params) and the command line;
    a plain override (data=covid) is not a sweep; the command line replaces the preset's list."""
    cfg = OmegaConf.create({"hydra": {
        "sweeper": {"params": {"priors": "si,sir"}},
        "overrides": {"task": ["presets=x", "experiments.seed=1,2", "data=covid"]},
    }})
    assert sweep_values(cfg) == {"priors": ["si", "sir"], "experiments.seed": ["1", "2"]}

    cfg.hydra.overrides.task.append("priors=sir,seir")
    assert sweep_values(cfg)["priors"] == ["sir", "seir"]


def test_comparison_plots_made_per_swept_axis(tmp_path):
    """Each swept key with a summary column gets its three comparison plots, named after the
    column; a swept key with no column gets none."""
    from types import SimpleNamespace
    import pandas as pd
    from src.utils.plotting_aggregate import plot_comparisons_by_sweep

    n_runs, n_t, n_epochs = 4, 10, 5
    result = SimpleNamespace(
        out_dir=tmp_path,
        summary=pd.DataFrame({"prior": ["sir", "sir", "seir", "seir"], "seed": [0, 1, 0, 1],
                              "forecast_rel_rmse": [0.1, 0.2, 0.3, 0.4]}),
        arrays={"ts_raw": np.arange(n_t, dtype=float), "y_raw": np.ones(n_t),
                "preds_raw": np.ones((n_runs, n_t)), "train_loss": np.ones((n_runs, n_epochs))},
    )
    saved = plot_comparisons_by_sweep(result, ["priors", "experiments.seed", "not.a.column"])

    names = sorted(path.name for path in saved)
    assert names == sorted([
        "trajectory_comparison_prior.png", "trajectory_comparison_data_range_prior.png",
        "training_curve_comparison_prior.png",
        "trajectory_comparison_seed.png", "trajectory_comparison_data_range_seed.png",
        "training_curve_comparison_seed.png",
    ])
    assert all(path.exists() for path in saved)


def test_short_error_names_known_errors_and_keeps_one_line_of_others():
    """A known error (Diffrax max_steps, buried in a JAX traceback) gets its short name;
    any other error keeps only its first line."""
    jax_error = ("EquinoxRuntimeError: Above is the stack outside of JIT.\n  File ...\n"
                 "equinox.EquinoxRuntimeError: The maximum number of solver steps was reached. "
                 "Try increasing `max_steps`.\n")
    assert short_error(jax_error) == "max_steps reached"
    assert short_error("ValueError: boom\nmore detail") == "ValueError: boom"
    assert short_error("") == ""


def test_copy_plots_sorts_completed_runs_by_plot_and_keeps_the_originals(tmp_path):
    """copy_plots (called by hand) finds the sweep's aggregate folder, makes one folder per
    plot file name and copies only completed runs' plots in as run_<n>.png; the runs keep
    theirs, so calling it twice works."""
    for run_num, status in [(0, "completed"), (1, "failed"), (2, "completed")]:
        run_dir = tmp_path / str(run_num)
        (run_dir / "plots").mkdir(parents=True)
        (run_dir / "run_info.json").write_text(json.dumps({"status": status}), encoding="utf-8")
        (run_dir / "plots" / "master_panel_mlp.png").write_bytes(b"not a real png")
        (run_dir / "plots" / "loss.png").write_bytes(b"not a real png")
    (tmp_path / "aggregate_x").mkdir()

    copy_plots(tmp_path)
    runs_dir = copy_plots(tmp_path)

    assert runs_dir == tmp_path / "aggregate_x" / "plots" / "runs"
    assert (tmp_path / "0" / "plots" / "master_panel_mlp.png").exists()    # the run kept it
    assert sorted(p.name for p in runs_dir.iterdir()) == ["loss", "master_panel_mlp"]
    assert sorted(p.name for p in (runs_dir / "loss").iterdir()) == ["run_0.png", "run_2.png"]


def test_copy_plots_refuses_to_guess_between_aggregate_folders(tmp_path):
    """With two aggregations of the sweep and no out_dir, copy_plots stops and names them."""
    (tmp_path / "aggregate_a").mkdir()
    (tmp_path / "aggregate_b").mkdir()
    with pytest.raises(ValueError, match="aggregate_a, aggregate_b"):
        copy_plots(tmp_path)


def test_status_table_has_a_column_per_swept_setting(tmp_path):
    """
    2 cut-offs x 2 starts, the last run failed: sweep_status.csv has a column for each of the two
    swept settings, filled for the failed run too, and none for data, which all runs share.
    """
    for num, (train_end, row) in enumerate([(25, 0), (25, 1), (37, 0), (37, 1)]):
        run_dir = _fake_run(tmp_path, num, "failed" if num == 3 else "completed", error="boom")
        OmegaConf.save(OmegaConf.create(["data=covid", f"experiments.train_end={train_end}",
                                         f"ode_init.row={row}"]),
                       run_dir / "hydra_config" / "overrides.yaml")

    status = aggregate_multirun(tmp_path).status

    assert list(status.columns) == ["run_num", "status", "error", "experiments.train_end",
                                    "ode_init.row", "overrides"]
    assert status["experiments.train_end"].tolist() == [25, 25, 37, 37]
    assert status["ode_init.row"].tolist() == [0, 1, 0, 1]
