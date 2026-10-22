"""
Collect the N-conservation experiment runs and produce the paper figures.

Every arm (pure prior, process / derivative / parameter, plus the repair arm) is run
once per seed. This reads every run in the given Hydra sweep dirs, recomputes
N(t) = sum of compartments from `compartments_raw` (physical units), and draws each
arm as its median across seeds with a shaded percentile band (BAND, default 5-95%):

    fig1_conservation.png  - relative N drift for every arm on one axis.
    fig2_fit.png           - observed daily new cases vs each arm's prediction.
    fig3_correction.png    - each arm's learned NN correction vs its true target.
    fig4_compartments.png  - S/I/R (and total N) trajectories per arm.
    summary.md / .csv      - per-arm fit and conservation metrics across seeds.

A run counts as failed if it saved no results file (run_forecast.py catches the
exception and moves on) or its prediction / compartments are not finite. Failed runs
are left out of the medians and counted in the summary.

The median of S, I, R and N is taken separately at each time point, so the median
curves need not come from any single run and need not sum exactly to the median N.

Usage (see run.sh, which points at the fixed sweep dirs those presets write to):
    uv run python experiments/n_conservation/collect_and_plot.py \\
        multirun/nconservation multirun/nconservation_repair
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent / "figures"

# This script lives two levels below the project root, so `src` isn't importable
# without adding the root to sys.path (same fix as scripts/gen_synth_from_prior.py).
sys.path.insert(0, str(ROOT))
import jax                                     # noqa: E402
import jax.numpy as jnp                        # noqa: E402
import diffrax as dfx                          # noqa: E402
from src.priors.sir_quad import PriorSirQuad   # noqa: E402
from src.priors.kinetic_params import KineticParameter  # noqa: E402

# Shared plot styling. No figure-level titles anywhere (axis titles only, and only
# where multiple axes need to be told apart); no fontsize overrides (always default).
FIG_HEIGHT = 4          # inches, every figure
SINGLE_AXIS_WIDTH = 6   # inches, figures with exactly one axis (fig1, fig2)
LEGEND_WIDTH = 3.5      # inches added to fig1/fig2 for their outside legend
FIG3_WIDTH = 16         # inches
FIG4_WIDTH = 20         # inches
XLABEL = "Time (days)"
BAND = (5, 95)          # percentiles across seeds for the shaded band
BAND_ALPHA = 0.2

# nice display order + labels keyed by architecture name
ARM_ORDER = ["pure_prior", "parameter_perturbative", "process_perturbative",
             "derivative_perturbative", "derivative_perturbative+repair"]
ARM_LABEL = {
    "pure_prior":                     "pure SIR prior (no NN)",
    "parameter_perturbative":         "parameter-correcting",
    "process_perturbative":           "process-correcting",
    "derivative_perturbative":        "derivative-correcting",
    "derivative_perturbative+repair": "derivative-correcting + penalty",
}
# one fixed color per arm, the same in every figure
ARM_COLOR = {k: f"C{i}" for i, k in enumerate(ARM_ORDER)}


# --- loading -------------------------------------------------------------------

def find_runs(sweep_dirs: list[Path]) -> list[dict]:
    """
    One entry per Hydra job in the sweep dirs: its arm, seed, results path (None if
    the run saved none) and whether it counts as ok. Arm and seed come from the job's
    saved config, so a job that failed before saving is still counted.
    """
    runs = []
    for sweep_dir in sweep_dirs:
        for cfg_path in sorted(sweep_dir.glob("*/hydra_config/config.yaml")):
            job_dir = cfg_path.parent.parent
            cfg = yaml.safe_load(cfg_path.read_text())
            arm = cfg["architecture"]["name"]
            if cfg.get("preset_name") == "nconservation_repair":
                arm += "+repair"
            npz = next(iter(job_dir.glob("*_results.npz")), None)
            runs.append({"arm": arm, "seed": int(cfg["experiments"]["seed"]),
                         "job_dir": job_dir, "npz": npz})
    return runs


def load(npz_path: Path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def is_finite_run(run: dict) -> bool:
    return bool(np.all(np.isfinite(run["preds_raw"]))
                and np.all(np.isfinite(run["compartments_raw"])))


def n_of_t(run: dict) -> np.ndarray:
    return np.asarray(run["compartments_raw"]).sum(axis=1)


def physical_correction(run: dict, arm_base: str) -> tuple[np.ndarray, np.ndarray]:
    """
    correction_traj is the correction actually applied, corrected - base
    (UDE.evaluate_correction), already in the base quantity's own units, whatever
    the construction's link. Both it and base_values_traj are evaluated on the
    model's internal N_model-scaled state (sol.ys), so they need the same y_scale
    conversion compartments_raw does for the process/derivative levels
    (parameter-level values are already physical per-day rates, no scaling needed).
    """
    corr = np.asarray(run["correction_traj"])
    base = np.asarray(run["base_values_traj"])
    if arm_base != "parameter_perturbative":
        y_scale = float(np.asarray(run["y_scale"]).ravel()[0])
        corr = corr * y_scale
        base = base * y_scale
    return corr, base


# --- ground truth --------------------------------------------------------------

def ground_truth_compartments(ts: np.ndarray) -> np.ndarray:
    """
    True S/I/R trajectory the synthetic data was generated from: SIR + the quadratic
    sigma/N*S*I^2 term, integrated with the exact parameters in
    configs/priors/sir_quad.yaml / configs/scripts/gen_prior.yaml
    (N=10000, z0=[9999,1,0], beta=0.34, gamma=0.18, sigma=5e-5). Evaluated once, at
    the same time points as the runs, and reused as a dotted reference line on every
    fig4 axis.
    """
    key = jax.random.PRNGKey(0)
    prior = PriorSirQuad(
        N=10000.0, key=key,
        # fixed (trainable=False); bounds as in configs/priors/sir_quad.yaml
        beta=KineticParameter( key=key, value=0.34,    lower=0.05, upper=2.0),
        gamma=KineticParameter(key=key, value=0.18,    lower=0.05, upper=0.8),
        sigma=KineticParameter(key=key, value=0.00005, lower=0.0,  upper=0.0001),
    )
    ts_j = jnp.asarray(ts, dtype=jnp.float32)
    sol = dfx.diffeqsolve(
        dfx.ODETerm(prior.derivs), dfx.Tsit5(),
        t0=float(ts_j[0]), t1=float(ts_j[-1]), dt0=0.5,
        y0=jnp.array([9999.0, 1.0, 0.0], dtype=jnp.float32),
        saveat=dfx.SaveAt(ts=ts_j),
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-8),
        max_steps=100_000,
    )
    return np.asarray(sol.ys)


def ground_truth_correction_targets(ts: np.ndarray, labels: list[str]) -> dict[str, np.ndarray]:
    """
    The exact correction each NN was supposed to learn, evaluated along the true
    generator trajectory. The only thing missing from the plain-SIR prior is the
    quadratic term quad(t) = (sigma/N) * S_true(t) * I_true(t)^2 (see
    src/priors/sir_quad.py), which enters the true dynamics as
        true incidence = base incidence + quad(t)
        dS_true = base dS - quad(t),   dI_true = base dI + quad(t)
    so the ideal target is +-quad(t) depending on which quantity a given UDE
    corrects (process_0/S/I), or, for the parameter-level UDE, the additive shift to
    beta that reproduces the same true incidence: sigma * I_true(t) (solving
    beta' * S*I/N = beta*S*I/N + quad(t) for beta' - beta).
    """
    truth = ground_truth_compartments(ts)
    S_true, I_true = truth[:, 0], truth[:, 1]
    sigma, N = 0.00005, 10000.0
    quad = (sigma / N) * S_true * I_true**2
    targets = {"process_0": quad, "beta": sigma * I_true, "S": -quad, "I": quad}
    return {lbl: targets[lbl] for lbl in labels if lbl in targets}


# --- per-run metrics -------------------------------------------------------------

def run_metrics(run: dict, split: float) -> dict[str, float]:
    """
    Fit (MAE in daily new cases) and conservation violation (max|N(t)/N(0) - 1|),
    each computed separately over the training window (t <= split) and the forecast
    (t > split), plus the prior's own learned beta at the end of training.
    """
    ts = np.asarray(run["ts_raw"]).ravel()
    err = np.abs(np.asarray(run["preds_raw"]).ravel() - np.asarray(run["y_raw"]).ravel())
    Nt = n_of_t(run)
    rel = np.abs(Nt / Nt[0] - 1.0)
    train, fcst = ts <= split, ts > split
    out = {"mae_train": float(err[train].mean()), "mae_forecast": float(err[fcst].mean()),
           "nviol_train": float(rel[train].max()), "nviol_forecast": float(rel[fcst].max())}
    if "model/beta" in run:
        out["beta"] = float(np.asarray(run["model/beta"]).ravel()[-1])
    return out


METRIC_COLS = [  # (key, header, format)
    ("mae_train",      "MAE train",          "{:.2f}"),
    ("mae_forecast",   "MAE forecast",       "{:.2f}"),
    ("nviol_train",    "N violation train",  "{:.1e}"),
    ("nviol_forecast", "N violation forecast", "{:.1e}"),
    ("beta",           "learned base beta",  "{:.3f}"),
]


def write_summary(arms: dict[str, dict], counts: dict[str, tuple[int, int]]) -> None:
    """
    summary.csv: one row per (arm, metric) with median and band percentiles.
    summary.md: the same as a table, "median [lo, hi]" per cell, for the README.
    """
    lo, hi = BAND
    rows, md = [], []
    md.append(f"| arm | seeds ok | " + " | ".join(h for _, h, _ in METRIC_COLS) + " |")
    md.append("|" + " --- |" * (2 + len(METRIC_COLS)))
    for k in [a for a in ARM_ORDER if a in counts]:
        n_ok, n_total = counts[k]
        cells = []
        for key, header, fmt in METRIC_COLS:
            vals = np.array([m[key] for m in arms[k]["metrics"] if key in m]) if k in arms else np.array([])
            if vals.size == 0:
                cells.append("–")
                continue
            med, plo, phi = np.median(vals), np.percentile(vals, lo), np.percentile(vals, hi)
            rows.append({"arm": k, "metric": key, "n": vals.size, "median": med,
                         f"p{lo}": plo, f"p{hi}": phi})
            cells.append(f"{fmt.format(med)} [{fmt.format(plo)}, {fmt.format(phi)}]")
        md.append(f"| {ARM_LABEL.get(k, k)} | {n_ok}/{n_total} | " + " | ".join(cells) + " |")
    md.append("")
    md.append(f"Each cell: median [{lo}th, {hi}th percentile] across the seeds that ran "
              "successfully. MAE in daily new cases; N violation = max|N(t)/N(0) - 1| "
              "over the window.")

    with open(FIG_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "metric", "n", "median", f"p{lo}", f"p{hi}"])
        w.writeheader()
        w.writerows(rows)
    (FIG_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {FIG_DIR / 'summary.md'} and summary.csv")


# --- plotting helpers ----------------------------------------------------------

def band_stats(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median and BAND percentiles across seeds (axis 0)."""
    return (np.median(stack, axis=0),
            np.percentile(stack, BAND[0], axis=0),
            np.percentile(stack, BAND[1], axis=0))


def plot_band(ax, ts, stack, color, label=None, ls="-", lw=2):
    """Median line plus a shaded BAND across seeds."""
    med, lo, hi = band_stats(stack)
    ax.plot(ts, med, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(ts, lo, hi, color=color, alpha=BAND_ALPHA, lw=0)


def band_legend_title(n_seeds: list[int]) -> str:
    n = f"n = {min(n_seeds)}" if min(n_seeds) == max(n_seeds) else f"n = {min(n_seeds)}-{max(n_seeds)}"
    return f"median, {BAND[0]}-{BAND[1]}% band ({n} seeds)"


def cutoff_time(runs: list[dict]) -> float | None:
    """Train/forecast split time (end of training window), read from any run."""
    for r in runs:
        if "time/split_time" in r:
            return float(np.asarray(r["time/split_time"]).ravel()[0])
    return None


def add_cutoff(ax, cutoff: float | None, label: bool = True) -> None:
    """Dashed vertical line marking the end of the training window."""
    if cutoff is None:
        return
    ax.axvline(cutoff, ls="--", c="0.4", lw=1.3,
               label=(f"train cutoff (t = {cutoff:.0f})" if label else None))


# --- main ----------------------------------------------------------------------

def main(argv: list[str]) -> None:
    if not argv:
        print("Usage: collect_and_plot.py SWEEP_DIR [SWEEP_DIR ...] (see run.sh)")
        sys.exit(1)
    jobs = find_runs([Path(a).resolve() for a in argv])
    if not jobs:
        print("No runs found (no */hydra_config/config.yaml under the given dirs).")
        sys.exit(1)

    # group the successful runs by arm, count the rest as failed
    arms: dict[str, dict] = {}
    counts: dict[str, tuple[int, int]] = {}
    failed: list[str] = []
    for job in jobs:
        k = job["arm"]
        n_ok, n_total = counts.get(k, (0, 0))
        run = load(job["npz"]) if job["npz"] is not None else None
        ok = run is not None and is_finite_run(run)
        counts[k] = (n_ok + ok, n_total + 1)
        if not ok:
            why = "no results file" if run is None else "non-finite prediction/state"
            failed.append(f"  {k:32s} seed {job['seed']:3d}  ({why})  {job['job_dir']}")
            continue
        arms.setdefault(k, {"runs": [], "seeds": []})
        arms[k]["runs"].append(run)
        arms[k]["seeds"].append(job["seed"])

    print("Runs per arm (ok / total):")
    for k in [a for a in ARM_ORDER if a in counts] + [a for a in counts if a not in ARM_ORDER]:
        print(f"  {k:32s} {counts[k][0]:4d} / {counts[k][1]}")
    if failed:
        print("Failed runs (left out of every median and band):")
        print("\n".join(failed))
    if not arms:
        print("No successful runs to plot.")
        sys.exit(1)

    order = [k for k in ARM_ORDER if k in arms] + [k for k in arms if k not in ARM_ORDER]
    all_runs = [r for k in order for r in arms[k]["runs"]]
    ts = np.asarray(all_runs[0]["ts_raw"]).ravel()
    for r in all_runs:
        if not np.array_equal(np.asarray(r["ts_raw"]).ravel(), ts):
            raise ValueError("runs have different time grids; cannot aggregate across seeds")
    cutoff = cutoff_time(all_runs)
    y_obs = np.asarray(all_runs[0]["y_raw"]).ravel()
    n_title = band_legend_title([len(arms[k]["runs"]) for k in order])

    for k in order:
        arms[k]["metrics"] = [run_metrics(r, cutoff) for r in arms[k]["runs"]]

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- fig 1: population conservation (relative deviation from N(0)) --------
    # compartments_raw is in physical units. Each run trains its own free initial
    # condition, so the conserved reference is per-run (N(0)); the RELATIVE deviation
    # N(t)/N(0) - 1 compares every run against its own starting population.
    fig, ax = plt.subplots(figsize=(SINGLE_AXIS_WIDTH + LEGEND_WIDTH, FIG_HEIGHT))
    for k in order:
        rel = np.stack([100.0 * (n_of_t(r) / n_of_t(r)[0] - 1.0) for r in arms[k]["runs"]])
        plot_band(ax, ts, rel, ARM_COLOR.get(k), label=ARM_LABEL.get(k, k))
    ax.axhline(0.0, ls="--", c="k", lw=1.2, label="conserved (N constant)")
    add_cutoff(ax, cutoff)
    ax.set(xlabel=XLABEL, ylabel="Population drift  100·(N(t)/N(0) − 1)   [%]")
    # outside the axes: no corner is free of curves and bands
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title=n_title)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_conservation.png", dpi=200, bbox_inches="tight")
    print(f"wrote {FIG_DIR / 'fig1_conservation.png'}")

    # --- fig 2: fit to daily new cases ---------------------------------------
    fig, ax = plt.subplots(figsize=(SINGLE_AXIS_WIDTH + LEGEND_WIDTH, FIG_HEIGHT))
    ax.plot(ts, y_obs, "k.", ms=5, label="observed new cases")
    for k in order:
        preds = np.stack([np.asarray(r["preds_raw"]).ravel() for r in arms[k]["runs"]])
        plot_band(ax, ts, preds, ARM_COLOR.get(k), label=ARM_LABEL.get(k, k))
    add_cutoff(ax, cutoff)
    ax.set(xlabel=XLABEL, ylabel="Daily new cases")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title=n_title)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_fit.png", dpi=200, bbox_inches="tight")
    print(f"wrote {FIG_DIR / 'fig2_fit.png'}")

    # --- fig 3: learned correction vs its true target (physical units) -------
    have_corr = [k for k in order if "correction_traj" in arms[k]["runs"][0]]
    if have_corr:
        fig, axes = plt.subplots(1, len(have_corr), figsize=(FIG3_WIDTH, FIG_HEIGHT), squeeze=False)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for ax, k in zip(axes[0], have_corr):
            base_arm = k.replace("+repair", "")
            corr = np.stack([physical_correction(r, base_arm)[0] for r in arms[k]["runs"]])
            labels = [str(x) for x in np.asarray(arms[k]["runs"][0]["correction_labels"]).ravel()]
            targets = ground_truth_correction_targets(ts, labels)
            for j in range(corr.shape[2]):
                lbl = labels[j] if j < len(labels) else str(j)
                plot_band(ax, ts, corr[:, :, j], colors[j], label=f"NN correction [{lbl}]")
                if lbl in targets:
                    ax.plot(ts, targets[lbl], ls=":", alpha=0.7, color=colors[j],
                            label=f"[{lbl}] (true target)")
            add_cutoff(ax, cutoff)
            ax.set_title(ARM_LABEL.get(k, k))
            units = "per-day rate" if base_arm == "parameter_perturbative" else "people/day"
            ax.set(xlabel=XLABEL, ylabel=f"learned correction ({units})")
            ax.legend()
            ax.grid(True, alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_correction.png", dpi=200)
        print(f"wrote {FIG_DIR / 'fig3_correction.png'}")

    # --- fig 4: compartment dynamics S/I/R per arm ---------------------------
    fig, axes = plt.subplots(1, len(order), figsize=(FIG4_WIDTH, FIG_HEIGHT),
                             sharey=True, squeeze=False)
    state_names = ["S", "I", "R"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    truth = ground_truth_compartments(ts)
    for i_ax, (ax, k) in enumerate(zip(axes[0], order)):
        comp = np.stack([np.asarray(r["compartments_raw"]) for r in arms[k]["runs"]])
        for i in range(comp.shape[2]):
            name = state_names[i] if i < len(state_names) else f"z{i}"
            plot_band(ax, ts, comp[:, :, i], colors[i], label=name)
        for i in range(truth.shape[1]):
            name = state_names[i] if i < len(state_names) else f"z{i}"
            ax.plot(ts, truth[:, i], ls=":", alpha=0.5, color=colors[i],
                    label=f"{name} (true)")
        plot_band(ax, ts, comp.sum(axis=2), "k", label="N", lw=1.2)
        add_cutoff(ax, cutoff)
        ax.set_title(ARM_LABEL.get(k, k))
        ax.set(xlabel=XLABEL, ylabel="people")
        if i_ax == 0:
            ax.legend(title=n_title)
        ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_compartments.png", dpi=200)
    print(f"wrote {FIG_DIR / 'fig4_compartments.png'}")

    plt.close("all")

    write_summary(arms, counts)


if __name__ == "__main__":
    main(sys.argv[1:])
