"""
Tests for the literature kinetic parameter ranges (issue #85).

configs/priors/kinetic_parameters/kinetic_parameter_ranges.yaml holds the numbers; the per-parameter
yamls next to it (sigma.yaml, ...) turn them into a KineticParameter block; configs/priors/
seir_literature.yaml uses them for SEIR.

Tests:
    test_ranges_match_doc                         - every number equals the doc's section 4 block
    test_broad_range_inside_hard_bounds           - start ranges lie strictly inside the bounds
    test_every_parameter_file_has_a_range         - every parameter yaml has an entry in the ranges file
    test_parameter_file_builds_kinetic_parameter  - each parameter yaml resolves and instantiates
    test_seir_literature_takes_the_ranges         - composed prior: bounds and start_dist from the file
    test_seir_literature_override_wins            - a command-line override beats the file
    test_seir_literature_builds_prior             - the composed prior instantiates
    test_seir_literature_multistart_samples_all   - a multistart samples beta, gamma, sigma
    test_seir_literature_pipeline                 - full pipeline, short training (integration)
"""
import re
import subprocess
from pathlib import Path

import hydra
import jax
import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# importing run_forecast registers the ${...} resolvers the configs use
import run_forecast  # noqa: F401
from src.models.model_utils.initialisation_samplers import sampled_parameters
from src.priors.kinetic_params import KineticParameter

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO_ROOT / "configs")
KP_DIR = REPO_ROOT / "configs" / "priors" / "kinetic_parameters"
RANGES_FILE = KP_DIR / "kinetic_parameter_ranges.yaml"
DOC = REPO_ROOT / "documents" / "parameter_ranges" / "kinetic_parameter_ranges.md"

# the doc writes "loguniform", the code's probability_distribution_factory "log_uniform"
DOC_DIST_TYPE = {"loguniform": "log_uniform", "uniform": "uniform"}

RANGES = yaml.safe_load(RANGES_FILE.read_text())
PARAMETERS = list(RANGES)
# the per-parameter yamls next to the ranges file (beta.yaml, ...)
PARAMETER_FILES = {p.stem for p in KP_DIR.glob("*.yaml")} - {RANGES_FILE.stem}


def _doc_blocks() -> dict[str, dict]:
    """
    The doc's Part 2 decision blocks: every ```yaml block with a `parameter:` key.

    Returns:
        blocks - parameter name -> parsed block
    """
    blocks = {}
    for text in re.findall(r"```yaml\n(.*?)```", DOC.read_text(), flags=re.DOTALL):
        block = yaml.safe_load(text)
        if isinstance(block, dict) and "parameter" in block:
            blocks[block["parameter"]] = block
    return blocks


def _compose_seir_literature(overrides=()):
    """
    Returns:
        cfg - the full config with priors=seir_literature, as run_forecast.py sees it
    """
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="config", overrides=["priors=seir_literature", *overrides])


@pytest.mark.parametrize("name", PARAMETERS)
def test_ranges_match_doc(name):
    """
    The ranges file is a copy of the doc's section 4 numbers; a change to one without the other fails.
    """
    block = _doc_blocks()[name]
    entry = RANGES[name]
    assert entry["dist_type"] == DOC_DIST_TYPE[block["init_dist"]]
    assert [entry["broad_min"], entry["broad_max"]] == pytest.approx(block["range_broad"])
    assert [entry["hard_min"], entry["hard_max"]] == pytest.approx(block["hard_bounds"])


@pytest.mark.parametrize("name", PARAMETERS)
def test_broad_range_inside_hard_bounds(name):
    """
    KineticParameter and the multistart samplers both reject a start_dist that reaches the bounds.
    """
    e = RANGES[name]
    assert e["hard_min"] < e["broad_min"] < e["broad_max"] < e["hard_max"]


def test_every_parameter_file_has_a_range():
    """
    Every parameter yaml has an entry in the ranges file (not every entry needs a yaml: one is
    added with the first prior that uses the parameter).
    """
    assert PARAMETER_FILES <= set(PARAMETERS)


@pytest.mark.parametrize("name", sorted(PARAMETER_FILES))
def test_parameter_file_builds_kinetic_parameter(name):
    """
    Each parameter yaml, placed where a prior puts it, resolves to the file's numbers and
    instantiates.
    """
    cfg = OmegaConf.create({
        "priors": {
            "kinetic_parameter_ranges": RANGES,
            "prior": {name: OmegaConf.load(KP_DIR / f"{name}.yaml")},
        }
    })
    block = cfg.priors.prior[name]
    e = RANGES[name]
    assert (block.lower, block.upper) == (e["hard_min"], e["hard_max"])
    assert block.start_dist.dist_type == e["dist_type"]
    assert (block.start_dist.min_value, block.start_dist.max_value) == (e["broad_min"], e["broad_max"])

    # a value from the middle of the start range, trainable, as a prior yaml would set it
    value = 0.5 * (e["broad_min"] + e["broad_max"])
    kp = hydra.utils.instantiate(block, value=value, trainable=True, key=jax.random.PRNGKey(0))
    assert isinstance(kp, KineticParameter)
    assert float(kp()) == pytest.approx(value, rel=1e-5)


def test_seir_literature_takes_the_ranges():
    """
    beta, gamma, sigma: bounds and start_dist from the ranges file; value and trainable from
    seir_literature.yaml (seir.yaml's values).
    """
    prior = _compose_seir_literature().priors.prior
    expected_values = {"beta": 0.1, "gamma": 0.5, "sigma": 0.1}
    for name, value in expected_values.items():
        block, e = prior[name], RANGES[name]
        assert (block.lower, block.upper) == (e["hard_min"], e["hard_max"])
        assert OmegaConf.to_container(block.start_dist, resolve=True) == {
            "dist_type": e["dist_type"], "min_value": e["broad_min"], "max_value": e["broad_max"]}
        assert block.value == value
        assert block.trainable is True


def test_seir_literature_override_wins():
    """
    A command-line override still beats the ranges file.
    """
    prior = _compose_seir_literature(["priors.prior.sigma.upper=4.0"]).priors.prior
    assert prior.sigma.upper == 4.0


def test_seir_literature_builds_prior():
    """
    The composed prior instantiates the way UDE builds it, starting at the yaml values.
    """
    prior_cfg = _compose_seir_literature().priors.prior
    prior = hydra.utils.instantiate(prior_cfg, N=1.0, key=jax.random.PRNGKey(0))
    values = {k: float(v) for k, v in prior.kinetic_parameters.items()}
    assert values == pytest.approx({"beta": 0.1, "gamma": 0.5, "sigma": 0.1}, rel=1e-5)


def test_seir_literature_multistart_samples_all():
    """
    Every kinetic parameter has a start_dist, so a multistart samples all three.
    """
    prior_cfg = _compose_seir_literature(["ode_init=multistart_latin_hyper_cube"]).priors.prior
    names, _ = sampled_parameters(prior_cfg)
    assert names == ["beta", "gamma", "sigma"]


@pytest.mark.integration
def test_seir_literature_pipeline(tmp_path):
    """
    basic_run with priors=seir_literature runs end to end (short training).
    """
    run_dir = tmp_path / "SEIR_LITERATURE"
    cmd = [
        "uv", "run", "python", "run_forecast.py",
        "presets=basic_run",
        "priors=seir_literature",
        "hydra.mode=RUN",
        f"hydra.run.dir={run_dir}",
        "training.num_epochs=5",
        "training.patience=100",
        "training.print_every=999999",
        "experiments.wandb.enabled=false",
        "experiments.mlflow.enabled=false",
        "experiments.print_to_terminal=false",
        "experiments.plotting.master_panel=false",
        "experiments.plotting.show=false",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, f"Pipeline failed:\n{result.stderr}"
    assert "✓ Run finished" in result.stdout
