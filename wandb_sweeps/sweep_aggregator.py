"""
After doing a hydra multirun/sweep we need a way to combine all the data fles which are in subdirectories
"""

from __future__ import annotations
import pandas as pd
import wandb


def sweep_aggregator(
    *,
    entity: str,
    project: str = "neural_ode",
    sweep_id: str | None = None,
    group: str | None = None,
    out_csv: str = "sweep_summary.csv",
) -> pd.DataFrame:
    """
    takes in 
    """
    api = wandb.Api()

    filters = {}
    if sweep_id is not None:
        filters["sweep"] = sweep_id
    if group is not None:
        filters["group"] = group

    runs = api.runs(f"{entity}/{project}", filters=filters)

    rows = []
    for run in runs:
        if run.state != "finished":
            continue

        cfg = run.config
        summary = run.summary_metrics

        rows.append({
            "run_id": run.id,
            "name": run.name,
            "group": run.group,
            "state": run.state,

            # hyperparameters
            "width_size": cfg.get("models", {}).get("mlp", {}).get("width_size"),
            "depth": cfg.get("models", {}).get("mlp", {}).get("depth"),
            "alpha_nn": cfg.get("models", {}).get("model", {}).get("alpha_nn"),
            "seed": cfg.get("experiments", {}).get("seed"),

            # metrics
            "train_final_loss": summary.get("train/loss"),
            "forecast_rmse": summary.get("forecast/rmse"),
            "forecast_rel_rmse": summary.get("forecast/rel_rmse"),
            "forecast_mae": summary.get("forecast/mae"),
            "peak_rel_diff": summary.get("forecast_peak/rel_diff"),
            "num_params": summary.get("model/num_trainable"),
            "hydra_output_dir": summary.get("hydra_output_dir"),
        })

    df = pd.DataFrame(rows)

    if len(df) > 0 and "forecast_rel_rmse" in df:
        df = df.sort_values("forecast_rel_rmse", ascending=True)

    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    df = sweep_aggregator(
        entity="YOUR_WANDB_ENTITY",
        project="neural_ode",
        sweep_id="YOUR_SWEEP_ID",
        out_csv="sweep_summary.csv",
    )
    print(df.head(20))