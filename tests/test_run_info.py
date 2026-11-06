# Tests for what a run records about itself:
#   - uncommitted.diff : get_uncommitted_diff(), the text of `git diff HEAD`
#   - run_info.json    : get_run_info(), here only the new host / Slurm fields
#
# Both functions ask git about "the repository in the current working directory".
# If the tests ran inside the real ude-epidemiology repo, the answers would depend on
# whatever happens to be uncommitted on your machine right now, so a test could pass
# for one person and fail for another. To avoid that, every test runs inside a tiny
# throwaway git repo that pytest creates in a temporary folder (the `repo` fixture).
import subprocess
import pytest
from src.utils.save_run import get_uncommitted_diff, get_run_info


def _git(repo, *args):
    """
    Run one git command inside `repo`, e.g. _git(repo, "add", "prior.yaml").

    The `-c user.name=... -c user.email=...` options set a name and email for this
    one command only. `git commit` refuses to run without them, and a fresh machine
    (e.g. CI) may not have them configured. They never touch your global git config.

    check=True makes the test fail immediately if the git command itself fails,
    so a broken setup can't be mistaken for a bug in the code being tested.
    capture_output=True keeps git's messages out of the pytest output.

    Args:
    repo - folder of the git repo to run the command in
    args - the git subcommand and its arguments, e.g. "commit", "-m", "first"
    """
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@test",
                    *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """
    A throwaway git repo with one committed file, set as the working directory.

    How the pytest pieces work:
    - `tmp_path` is a built-in pytest fixture: a new, empty folder for each test,
      deleted by pytest afterwards. Each test therefore starts from the same state.
    - `monkeypatch` is a built-in pytest fixture that changes things for the duration
      of one test and undoes them afterwards. Here `monkeypatch.chdir` makes the temp
      folder the working directory, so the git commands inside get_uncommitted_diff()
      and get_run_info() look at this repo, not the real one.
    - A test asks for this fixture by naming it as an argument, e.g.
      `def test_...(repo):`, and receives the returned path.

    The repo contains one file, prior.yaml, committed with the line "beta: 0.1".
    So right after this fixture the working copy matches the commit exactly
    (a "clean" repo), and a test can then make an edit and see what is recorded.

    Returns:
    tmp_path - path of the repo
    """
    _git(tmp_path, "init")                                  # make the folder a git repo
    (tmp_path / "prior.yaml").write_text("beta: 0.1\n")     # create a file
    _git(tmp_path, "add", "prior.yaml")                     # stage it
    _git(tmp_path, "commit", "-m", "first")                 # commit it: now HEAD has beta: 0.1
    monkeypatch.chdir(tmp_path)                             # run the rest of the test from here
    return tmp_path


# --------------------------------------------------------------------------------
# uncommitted.diff
# --------------------------------------------------------------------------------

def test_uncommitted_diff_is_empty_for_a_clean_repo(repo):
    # Nothing has been edited since the commit, so `git diff HEAD` prints nothing.
    # An empty uncommitted.diff therefore means "this run used exactly the commit".
    assert get_uncommitted_diff() == ""


def test_uncommitted_diff_can_be_applied_to_rebuild_the_run(repo):
    # The reason uncommitted.diff exists: someone with only the commit and the run
    # folder should be able to get back the exact code the run used. If the diff
    # did not contain the edit, step 3 could not restore it, so this test also
    # checks that edits to tracked files are recorded.
    #
    # 1. Edit the file and save the diff, as run_forecast.py does at the start of a run.
    (repo / "prior.yaml").write_text("beta: 1.0\n")
    (repo / "uncommitted.diff").write_text(get_uncommitted_diff())

    # 2. Throw the edit away: `git checkout -- prior.yaml` restores the committed
    #    version (beta: 0.1). This is the "clean checkout of the commit" situation.
    _git(repo, "checkout", "--", "prior.yaml")

    # 3. Apply the saved diff. If uncommitted.diff is a valid patch, this re-creates
    #    the edit; if it were incomplete or malformed, `git apply` would fail and,
    #    because of check=True in _git, so would the test.
    _git(repo, "apply", "uncommitted.diff")

    # 4. The file is back to what the run used.
    assert (repo / "prior.yaml").read_text() == "beta: 1.0\n"


# --------------------------------------------------------------------------------
# run_info.json: where the run happened
# --------------------------------------------------------------------------------

def test_run_info_host_is_local_off_slurm(repo, monkeypatch):
    # On a laptop there is no Slurm, so the variable SLURM_JOB_ID does not exist.
    # delenv removes it for this test in case it happens to be set (e.g. when the
    # tests themselves run inside a Slurm job); raising=False means "it's fine if it
    # wasn't set in the first place". monkeypatch restores it after the test.
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    run_info = get_run_info()

    # Without Slurm (a laptop, or a cluster with another scheduler) we record only
    # "local_or_not_slurm", not the machine's hostname, which can contain personal
    # names (e.g. a laptop named after its owner).
    assert run_info["host"] == "local_or_not_slurm"
    assert run_info["slurm_job_id"] is None


def test_run_info_records_slurm_node_and_job(repo, monkeypatch):
    # Inside a Slurm job, Slurm sets these environment variables. setenv fakes them
    # for this test only, so we can test the cluster case on a laptop.
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURMD_NODENAME", "node07")

    run_info = get_run_info()

    # The node and job ID are what you need to find a failed job's Slurm log.
    assert run_info["host"] == "node07"
    assert run_info["slurm_job_id"] == "12345"
