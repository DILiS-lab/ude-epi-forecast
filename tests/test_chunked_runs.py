"""
Several multistart rows per job (ode_init.rows_per_job > 1), optionally in threads
(ode_init.workers > 1): main._run_chunk.

    test_multistart_subdir                       - job folder: "<num>" as before, or "chunk_<num>"
    test_chunk_rows                              - a job's rows, the last job's block cut at n_starts
    test_row_folder_num                          - a row's folder: the row, or the job's own block
                                                   when another parameter is swept too
    test_threads_refuse_trackers_and_plots       - W&B / MLflow / master panel on with workers > 1
    test_thread_router_routes_per_thread         - each thread's prints reach its own stream
    test_chunked_sweep_matches_one_row_per_job   - 4 rows as 2 jobs x 2 rows x 2 workers give
                                                   the same results, status, run.log per row
    test_chunked_sweep_with_a_second_swept_parameter - rows x 2 train_fractions: one folder per
                                                   run, none overwritten, all aggregated
    test_chunked_lstm_seeds_match_one_row_per_job - the same for an LSTM seed ensemble
                                                   (ode_init=multistart_seeds, no table)
"""
import json
import pickle
import subprocess
import threading
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import main
from src.utils.config_resolvers import multistart_subdir


def test_multistart_subdir():
    assert multistart_subdir(1, 3) == "3"                  # folders as before
    assert multistart_subdir(4, 3) == "chunk_3"


@pytest.mark.parametrize("row, rows_per_job, n_starts, expected", [
    (0, 4, 10, [0, 1, 2, 3]),
    (8, 4, 10, [8, 9]),          # the last job's block stops at n_starts
    (5, 1, 10, [5]),
])
def test_chunk_rows(row, rows_per_job, n_starts, expected):
    cfg = OmegaConf.create({"ode_init": {"row": row, "rows_per_job": rows_per_job,
                                         "n_starts": n_starts}})
    assert main._chunk_rows(cfg) == expected


def test_row_folder_num():
    # only the rows swept: job j starts at row j * rows_per_job, so the folder is the row
    assert [main._row_folder_num(1, row, 2, 2) for row in (2, 3)] == [2, 3]
    # a second swept parameter: job 1 repeats rows 0, 1 (other train_end) and gets its own block
    assert [main._row_folder_num(1, row, 0, 2) for row in (0, 1)] == [2, 3]


def _experiments(wandb=False, mlflow=False, master_panel=False):
    return OmegaConf.create({"ode_init": {"workers": 2}, "experiments": {
        "wandb": {"enabled": wandb}, "mlflow": {"enabled": mlflow},
        "plotting": {"master_panel": master_panel}}})


@pytest.mark.parametrize("on", ["wandb", "mlflow", "master_panel"])
def test_threads_refuse_trackers_and_plots(on):
    with pytest.raises(ValueError, match="not thread-safe"):
        main._check_thread_safe(_experiments(**{on: True}))
    main._check_thread_safe(_experiments())          # all off: fine


def test_thread_router_routes_per_thread():
    default, streams = StringIO(), [StringIO(), StringIO()]
    router = main._ThreadRouter("stdout", default)

    def work(i):
        router.set(streams[i])
        for _ in range(200):
            router.write(f"{i}\n")
        router.clear()
        router.write(f"done {i}\n")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert streams[0].getvalue() == "0\n" * 200
    assert streams[1].getvalue() == "1\n" * 200
    assert sorted(default.getvalue().splitlines()) == ["done 0", "done 1"]
    # submitit pickles what it finds, sys.stdout included
    assert pickle.loads(pickle.dumps(router)).name == "stdout"


UDE_LHS = ("presets=lhs_seir_covid",)
# the LSTM baseline as a seed ensemble (no table of starts)
LSTM_SEEDS = ("architecture=lstm", "ode_init=multistart_seeds", "experiments=forecast",
              "data=covid_counts_max", "experiments.train_end=30", "experiments.horizon=69",
              "noise=log_normal", "training.loss=obs_nll")


def _sweep(sweep_dir, *extra, base=UDE_LHS):
    repo_root = Path(__file__).resolve().parents[1]
    cmd = ["uv", "run", "python", "main.py", "-m",
           *base, "ode_init.n_starts=4",
           "training.num_epochs=10", "training.print_every=5",
           f"hydra.sweep.dir={sweep_dir}",
           "experiments.wandb.enabled=false", "experiments.mlflow.enabled=false",
           "experiments.print_to_terminal=false",
           "experiments.plotting.master_panel=false", "experiments.plotting.show=false",
           *extra]
    result = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    return result


@pytest.mark.integration
def test_chunked_sweep_matches_one_row_per_job(tmp_path):
    one, chunk = tmp_path / "one", tmp_path / "chunk"
    _sweep(one)
    _sweep(chunk, "ode_init.rows_per_job=2", "ode_init.workers=2")

    # one folder per job as before; with chunks the jobs' folders are chunk_<n>, rows keep <row>/
    assert sorted(p.name for p in one.iterdir() if p.is_dir() and p.name.isdigit()) == list("0123")
    assert sorted(p.name for p in chunk.iterdir() if p.name.startswith("chunk_")) == ["chunk_0", "chunk_1"]

    for row in range(4):
        a = np.load(next((one / str(row)).glob("*_results.npz")))
        b = np.load(next((chunk / str(row)).glob("*_results.npz")))
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=f"row {row}: {key}")

        info_a = json.loads((one / str(row) / "run_info.json").read_text())
        info_b = json.loads((chunk / str(row) / "run_info.json").read_text())
        assert info_a["status"] == info_b["status"] == "completed"
        assert info_a["start"] == info_b["start"]          # the row's start values
        assert set(info_b["resources"]) == {"wall_time_s", "thread_cpu_time_s", "process_peak_mem_mb"}

        # every row has its own run.log with only its own output
        log = (chunk / str(row) / "run.log").read_text()
        assert log.count("Model initial solution") == 1
        assert f"{chunk / str(row) / 'run_report.txt'}" in log
        assert (chunk / str(row) / "run_report.txt").exists()
        # its saved config is its own row
        saved = OmegaConf.load(chunk / str(row) / "hydra_config" / "config.yaml")
        assert saved.ode_init.row == row

    info = json.loads((chunk / "chunk_1" / "chunk_info.json").read_text())
    assert info["rows"] == [2, 3] and info["rows_completed"] == 2 and info["workers"] == 2
    assert "rows 2..3" in (chunk / "chunk_1" / "chunk.log").read_text()

    # the aggregation finds the 4 row folders, and not the chunk folders
    for sweep in (one, chunk):
        status = pd.read_csv(next(sweep.glob("aggregate_*")) / "sweep_status.csv")
        assert sorted(status["run_num"]) == [0, 1, 2, 3]
        assert set(status["status"]) == {"completed"}


@pytest.mark.integration
def test_chunked_sweep_with_a_second_swept_parameter(tmp_path):
    """
    Rows swept together with another parameter: every (train_fraction, row) gets its own
    folder (before _row_folder_num, both fractions wrote into <sweep>/<row>/ and overwrote
    each other), and the aggregation finds all of them.
    """
    sweep = tmp_path / "sweep"
    _sweep(sweep, "ode_init.rows_per_job=2", "ode_init.workers=2",
           "experiments.train_fraction=0.5,0.6")

    folders = sorted(int(p.name) for p in sweep.iterdir() if p.is_dir() and p.name.isdigit())
    assert folders == list(range(8))                       # 4 rows x 2 fractions
    runs = set()
    for num in folders:
        saved = OmegaConf.load(sweep / str(num) / "hydra_config" / "config.yaml")
        runs.add((saved.experiments.train_fraction, saved.ode_init.row))
    assert runs == {(f, row) for f in (0.5, 0.6) for row in range(4)}

    status = pd.read_csv(next(sweep.glob("aggregate_*")) / "sweep_status.csv")
    assert sorted(status["run_num"]) == list(range(8))
    assert set(status["status"]) == {"completed"}


@pytest.mark.integration
def test_chunked_lstm_seeds_match_one_row_per_job(tmp_path):
    one, chunk = tmp_path / "one", tmp_path / "chunk"
    _sweep(one, base=LSTM_SEEDS)
    _sweep(chunk, "ode_init.rows_per_job=2", "ode_init.workers=2", base=LSTM_SEEDS)

    for sweep in (one, chunk):
        assert not list(sweep.glob("ode_init_*.csv"))           # no table of starts
    preds = []
    for row in range(4):
        a = np.load(next((one / str(row)).glob("*_results.npz")))
        b = np.load(next((chunk / str(row)).glob("*_results.npz")))
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=f"row {row}: {key}")
        preds.append(a["preds_raw"])
    # the rows really are different members (their keys differ)
    assert not np.array_equal(preds[0], preds[1])

    status = pd.read_csv(next(chunk.glob("aggregate_*")) / "sweep_status.csv")
    assert sorted(status["run_num"]) == [0, 1, 2, 3]
    assert set(status["status"]) == {"completed"}
