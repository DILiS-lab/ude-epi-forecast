"""
Ablation: does the correction network's input choice (t only, z only, or
t+z) change what it learns?

Trains three otherwise-identical UDE models -- same architecture, data,
seed -- differing only in what the correction network sees:
    t   nn_input_mode="time",       autonomous=False   (time only)
    z   autonomous=True                                 (state only;
                                                           nn_input_mode is
                                                           ignored when
                                                           autonomous=True,
                                                           see make_nn_input)
    tz  nn_input_mode="full_state", autonomous=False   (both)

Reports final training loss, forecast rel_rmse, and each correction's
relative variation (correction_variation) side by side, so "does the input
choice make a difference" is read off numbers, not eyeballed plots.

Usage:
    uv run python scripts/nn_input_ablation.py
    uv run python scripts/nn_input_ablation.py architecture=ude_derivs
    uv run python scripts/nn_input_ablation.py architecture=ude_parameter data=seir_syn
"""
import sys
import jax
from hydra import compose, initialize
from hydra.utils import instantiate

import run_forecast  # noqa: F401  -- side effect: registers the nn_in_size resolver

from src.data import load_preprocess, build_exp_data
from src.training.train_orchestrator import train_orchestrator
from src.utils.post_run_analysis import build_run_analysis
from src.models.model_utils.model_diagnostics import ude_diagnostics


MODES = {
    "t":  ["architecture.model.autonomous=false", "architecture.model.nn_input_mode=time"],
    "z":  ["architecture.model.autonomous=true",  "architecture.model.nn_input_mode=full_state"],
    "tz": ["architecture.model.autonomous=false", "architecture.model.nn_input_mode=full_state"],
}

BASE_OVERRIDES = [
    "architecture=ude_flow",
    "priors=seir",
    "data=covid_counts_max",
    "experiments=frac_holdout",
    "solvers=tsit5",
    "training=minimal_debug",
    "launchers=local",
]


def run_one(mode_name: str, mode_overrides: list[str], extra_overrides: list[str], seed: int = 0) -> dict:
    with initialize(config_path="../configs", version_base=None):
        cfg = compose(
            config_name="config",
            overrides=BASE_OVERRIDES + mode_overrides + extra_overrides,
        )

    raw, dates = load_preprocess(cfg.data)
    exp_data = build_exp_data(cfg, raw, dates)
    train_input = exp_data.training

    key = jax.random.PRNGKey(seed)
    model_ctor = instantiate(cfg.architecture.model, _partial_=True)
    model = model_ctor(
        key=key,
        model_input=train_input,
        t_scale=float(exp_data.t_scale),
        target_scaler=exp_data.target_scaler,
        N_model=float(exp_data.N_scaled),
    )

    model, history = train_orchestrator(cfg=cfg, model_input=train_input, model=model, log_callback=None)
    analysis, _ = build_run_analysis(cfg=cfg, exp_data=exp_data, model=model, lightweight=True)
    diag = ude_diagnostics(model, model_input=train_input)

    result = {
        "mode":            mode_name,
        "final_loss":      float(history["train/loss"][-1]),
        "train_rel_rmse":  float(analysis["train/rel_rmse"]),
        "forecast_rel_rmse": float(analysis["forecast/rel_rmse"]),
    }
    for k, v in diag.items():
        if "_correction_rel_" in k:
            result[k] = float(v)
    return result


def main() -> None:
    extra_overrides = sys.argv[1:]
    results = [run_one(name, overrides, extra_overrides) for name, overrides in MODES.items()]

    all_keys = ["final_loss", "train_rel_rmse", "forecast_rel_rmse"]
    correction_keys = sorted({k for r in results for k in r if "_correction_rel_" in k})
    all_keys += correction_keys

    header = f"{'mode':<6}" + "".join(f"{k:>26}" for k in all_keys)
    print(header)
    print("-" * len(header))
    for r in results:
        row = f"{r['mode']:<6}"
        for k in all_keys:
            row += f"{r.get(k, float('nan')):>26.5f}"
        print(row)


if __name__ == "__main__":
    main()
