"""
Since Jax is meant to be fully reproducible
we should be able to run the full pipeline twice, with the same seed,
and get the same final numbers for every saved array

we do this by
1) run full pipeline ( which stores results to an npz)
2) run full pipeline again (stores results)
3) load and convert to dict
4) compare final numbers for each key in dict


each run returns a dict like this ....

    first = {
    "train/loss":  array([...5 values...]),   # loss after each epoch
    "preds_raw":   array([...100 values...]),  # the model's predictions
    ...                                        # about 50 entries in total
}


"""
import subprocess
from pathlib import Path
import numpy as np
import pytest

# tests/ is a subdir of repo root
REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_basic_pipeline(run_dir,test_seed)-> dict[str, np.ndarray]:
    """
    Run run_forecast.py on basic_run (5 epochs, silent, local save) into run_dir,
    and return the saved results as a dict of arrays.


    Why subprocess?
    ---------------
    Hydra's @main decorator is designed to be called once per process
    Running it in a subprocess sidesteps that entirely and tests the real entry point.
    it's basically like running the pipeline twice independently from the CLI, i.e.
    the Jax compiled functions are NOT kept between the two runs

    """


    # commands for CLI run of full pipeline with overrides (turn off logging,plotting)
    # run_dir is the temproary dir that pytest makes
    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=basic_run",
        "architecture=ude_flow", # different seeds needs it to be a UDE
        # not multirun
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",  # f:= replace with input
        # minimal training
        "training.num_epochs=5", "training.patience=10", "training.print_every=10",
        # logging and plotting
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print.enabled=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
        "experiments.local_save.enabled=true",
        # fixed seed, going to try on two seeds just to increase rigour
        f"experiments.seed={test_seed}",    # f:= replace with input
    ]

    # runs cmd as a program  from REPO_ROOT
    # capture_output : don't print output to test log
    subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, check=False)
    (results_file,) = run_dir.glob("*_results.npz")   # exactly one

    # loads the results and converts to dict
    with np.load(results_file) as npz:
        return dict(npz)
    # each run returns a dict of results





@pytest.mark.integration
@pytest.mark.parametrize("test_seed", [0, 1]) # two seeds
def test_pipeline_gives_the_same_results_twice(tmp_path,test_seed):
    """
    run the pipeline twice for each seed
    """
    first = _run_basic_pipeline(tmp_path / "first",
                                test_seed=test_seed)  # run 1, saved in its own folder
    second = _run_basic_pipeline(tmp_path / "second",
                                 test_seed=test_seed) # run 2, same settings

    # now we just compare first and second results

    # results should have the same list of keys
    assert first.keys() == second.keys()
    for key in first: # e.g. train/loss

        np.testing.assert_array_equal(first[key], second[key], err_msg=key)
        # automatically prints the difference if it exists






@pytest.mark.integration
def test_pipeline_diff_seed_give_diff_results(tmp_path):
    """
    run the pipeline once for each seed
    """
    seed_one = 0
    seed_two = 1
    first = _run_basic_pipeline(tmp_path / "seed_one",
                                test_seed=seed_one)   # run 1, saved in its own folder
    second = _run_basic_pipeline(tmp_path / "seed_two",
                                 test_seed=seed_two) # run 2,

    # not every result will be touched by the seed
    differing = [key for key in first if not np.array_equal(first[key], second[key])]
    assert differing, "seeds 0 and 1 gave identical results: the seed is not reaching the model"
