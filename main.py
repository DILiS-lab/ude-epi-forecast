"""
Script to run the full forcasting pipeline

Pipeline (run_experiment, called by main):
1)  load config via hydra; start log, run_info.json , uncommitted.diff
2) start experiment tracking (wandb & mlflow)
3)  load and clean data
4)  split and scale data
5)  choose the ODE start (yaml values or this job's multistart row)
6)  build model (incl. initial condition z0)
7)  training; run_report.txt (training table from the history)
8)  analysis (metrics, peaks, diagnostics)
9) plot master panel
10) log results to wandb & mlflow
11) save results npz

"""
# pylint: disable=trailing-whitespace
# pylint: disable=wrong-import-position

# standard imports
import sys
import os
import copy
import datetime
import json
import math
import platform
import resource
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
#os.environ["JAX_DISABLE_JIT"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # reduce backend info logs
import logging
from pathlib import Path
# third-party
import jax
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf, open_dict
# local
from src.data import load_preprocess, build_exp_data
from src.utils.post_run_analysis import build_run_analysis
from src.utils.save_run import save_run, get_run_info, get_uncommitted_diff, update_run_info
from src.utils.hydra_aggregator import write_run_summary
from src.utils.track_resources import resource_snapshot, calc_resources
import src.utils.printing_reporting as pr
import src.utils.run_logging as log
from src.models.model_builder import build_model
from src.models.model_utils.ude_consistency import link_name
from src.models.model_utils.ode_init import build_ode_init, model_ode_start, run_key
from src.training.training_utils import save_model
# models train themselves (model.train), but the training code is imported here, before any run
# redirects stdout / stderr: optax imports absl.logging, whose handler keeps the sys.stderr of the
# moment it is first imported. Imported inside a chunk's row, that is the chunk's log, closed
# once the chunk ends, and the next job's log messages fail with "I/O operation on closed file".
import src.training.train_orchestrator  # noqa: F401  pylint: disable=unused-import
from src.utils.run_logging import Tee
from src.utils.config_resolvers import register_config_resolvers
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

# custom ${...} formulas used in the configs (add, eq, nn_in_size)
register_config_resolvers()




def run_experiment(cfg:DictConfig, run_dir: Path)->tuple[dict,dict]:
    """
    Performs one experiment on the chosen dataset
    cfg = master config file composed by Hydra

    The run records (run_info.json, uncommitted.diff) are written by main() before this is
    called; this only adds the model's start values to run_info.json.

    Returns:
        history - training history (per-epoch loss and the tracked values)
        analysis - metrics, diagnostics and arrays from build_run_analysis; save_run picks
            the keys it stores from here

    Args:
        cfg - the composed config for this run
        run_dir - the folder Hydra made for this run (main() passes it in)
    """
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    #--------------------------------------------------#
    # Experiment tracking initialisation
    #--------------------------------------------------#

    callbacks = []
    if cfg.experiments.wandb.enabled:
        callbacks.append(log.init_wandb(cfg))
    if cfg.experiments.mlflow.enabled:
        callbacks.append(log.init_mlflow(cfg))

    # single callback that fans out to all active trackers
    log_callback = (lambda m, step=None: [cb(m, step=step) for cb in callbacks]) if callbacks else None


    #--------------------------------------------------#
    # Random Number Control
    #--------------------------------------------------#

    # experiments.seed, plus the row for a multistart (each start gets its own network weights)
    key = run_key(cfg)


    #--------------------------------------------------#
    #  Preprocessing and data handling
    #--------------------------------------------------#

    raw = load_preprocess(cfg.data)

    # split & scale
    exp_data = build_exp_data(cfg, raw)

    #--------------------------------------------------#
    # Build the neural differential equation
    #--------------------------------------------------#

    # this run's ODE start: its row of the multistart table, or {} for the yaml values
    kinetic_start, z0_start = build_ode_init(cfg)
    model = build_model(cfg, exp_data=exp_data, key=key, z0_start=z0_start,
                        kinetic_start=kinetic_start)

    # record the kinetic parameters the model actually starts from
    update_run_info(run_dir, start=model_ode_start(model))


    #-------------------------------------------------#
    # Reporting initial configuration
    #-------------------------------------------------#

    pr.print_initial_diags(
                        cfg=cfg,
                        model_input=exp_data.training,
                        model=model,
                        exp_data=exp_data
                        )


    #--------------------------------------------------#
    # Training
    #--------------------------------------------------#

    t_train = time.time()
    # each model trains itself (src/models/abstract_model.py): a BaseODE with train_orchestrator
    model, history = model.train(cfg, exp_data, log_callback=log_callback)
    train_seconds = time.time() - t_train

    model_path = run_dir / "model.eqx"
    save_model(model, model_path)

    # the training table (one row every training.print_every epochs), from the history
    report_path = run_dir / "run_report.txt"
    if pr.write_run_report(report_path, cfg=cfg, model=model, history=history,
                           train_seconds=train_seconds):
        print(f"Training table: {report_path}")

    #--------------------------------------------------#
    # After training analysis
    #--------------------------------------------------#

    analysis, wandb_store = build_run_analysis(
                            cfg=cfg,
                            exp_data=exp_data,
                            model=model,
                                )


    pr.print_final_diags(
                        model=model,
                        analysis=analysis,
                        )



    #--------------------------------------------------#
    # Plotting
    #--------------------------------------------------#

    if cfg.experiments.plotting.master_panel:
        from src.utils.plotting import plot_master_panel  # lazy: matplotlib
        plot_master_panel(
                        cfg=cfg,
                        model=model,
                        exp_data=exp_data,
                        history=history,
                        analysis=analysis,
                        plots_dir=plots_dir,
                        show=cfg.experiments.plotting.show,
                        )


    #--------------------------------------------------#
    # Post-run logging
    #--------------------------------------------------#

    if cfg.experiments.wandb.enabled:
        log.log_run_wandb(
                    cfg=cfg,
                    wandb_store=wandb_store,
                    plots_dir=plots_dir,
                        )

    if cfg.experiments.mlflow.enabled:
        log.log_run_mlflow(
                    wandb_store=wandb_store,
                    plots_dir=plots_dir,
                        )


    return history, analysis


def run_label() -> str:
    """
    "Run <job number>/<total>" for the finish line of a multirun job

    The job number is Hydra's job.num (0-based, same as the run folder and run_num in
    sweep_summary.csv). The total multiplies the number of values of each sweep in the
    preset's hydra.sweeper.params; sweeps given on the command line aren't in there, so
    the total misses them. Jobs run in parallel finish in any order, so this is which run
    finished, not how many have.

    Returns:
        label - e.g. "Run 12/30  ", or "" in a single run (no job.num)

    Example:
        sweeper.params {train_end: 15,29,43,57,71, seed: 0,1,2}, job 12 -> "Run 12/15  "
    """
    try:
        hydra_cfg = HydraConfig.get()
        job_num = hydra_cfg.job.num
        params = hydra_cfg.sweeper.params or {}
        overrides = OverridesParser.create().parse_overrides(
            [f"{key}={value}" for key, value in params.items()])
        total = math.prod(len(list(o.sweep_string_iterator())) if o.is_sweep_override() else 1
                          for o in overrides)
        return f"Run {job_num}/{total}  "
    except Exception:  # pylint: disable=broad-except
        return ""


class _ThreadRouter:
    """
    Stand-in for sys.stdout / sys.stderr that writes to a stream chosen per thread.

    A job that runs several rows of a multistart in threads (ode_init.workers > 1) has one
    sys.stdout for all of them; each row's thread points the router at its own run.log (or
    the Tee to the terminal and its run.log), so every run.log gets only its own row's output.
    A thread that has not chosen a stream writes to the router's default (the chunk's log).
    """
    def __init__(self, name: str, default=None):
        self.name = name                      # "stdout" or "stderr"
        self._default = default
        self._local = threading.local()

    def set(self, stream) -> None:
        """This thread's output goes to stream from now on."""
        self._local.stream = stream

    def clear(self) -> None:
        """This thread's output goes back to the default."""
        self._local.__dict__.pop("stream", None)

    def _target(self):
        stream = getattr(self._local, "stream", None)
        if stream is not None:
            return stream
        return self._default if self._default is not None else getattr(sys, f"__{self.name}__")

    def write(self, msg):
        return self._target().write(msg)

    def flush(self):
        self._target().flush()

    def __getattr__(self, attr):
        # file-like attributes (fileno, encoding, isatty, ...) of the current target
        if attr.startswith("_"):
            raise AttributeError(attr)
        return getattr(self._target(), attr)

    def __reduce__(self):
        # submitit pickles what it finds; rebuild a router for the same stream
        return (_ThreadRouter, (self.name,))


def _set_output(out, err) -> None:
    """Point this thread's stdout / stderr at out / err (through the routers in a chunk)."""
    if isinstance(sys.stdout, _ThreadRouter):
        sys.stdout.set(out)
        sys.stderr.set(err)
    else:
        sys.stdout, sys.stderr = out, err


def _reset_output() -> None:
    """Undo _set_output: back to the terminal, or in a chunk to the chunk's log."""
    if isinstance(sys.stdout, _ThreadRouter):
        sys.stdout.clear()
        sys.stderr.clear()
    else:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


def _run_one(cfg: DictConfig,
             run_dir: Path,
             *,
             label: str | None = None,
             records: tuple[str, dict] | None = None,
             chunked: bool = False) -> bool:
    """
    One run in run_dir: run.log, run records, run_experiment, save_run, run summary, status
    and resources. Never raises: a failure is printed and recorded in run_info.json
    (status "failed", error), so a multirun carries on and still gets aggregated.

    Returns:
        completed - True if the run completed, False if it failed

    Args:
        cfg     - the composed config for this run
        run_dir - the run's folder (Hydra's for one start per job, <sweep>/<row>/ in a chunk)
        label   - start of the ✓ / ✗ line, e.g. "Run 3/8  "; default run_label()
        records - (uncommitted diff, run info) computed once for the whole chunk; None
                  computes them here (get_uncommitted_diff, get_run_info)
        chunked - one of several rows of a job (ode_init.rows_per_job > 1): resources are
                  this row's wall time and thread CPU time and the process's peak memory
    """
    preset_name = str(cfg.preset_name)
    label = run_label() if label is None else label

    # everything printed during the run goes into run_dir/run.log. buffering=1: the log is
    # written line by line, so it is up to date even if the run is killed part way.

    log_file = open(run_dir / "run.log", "w", encoding="utf-8", buffering=1)  # pylint: disable=consider-using-with

    # Printing to terminal is determinded by where sys.stdout goes either
    # 1) terminal & log file  or 2) log file
    if cfg.experiments.print_to_terminal:
        # default: everything to the terminal and run.log (Tee writes to both)
        _set_output(Tee(sys.__stdout__, log_file), Tee(sys.__stderr__, log_file))
    else:
        # experiments.print_to_terminal: false output goes only to run.log;
        # the terminal keeps the ✓ / ✗ line (and in a multirun the header and closing box)
        _set_output(log_file, log_file)

    t_start = time.time()
    # CPU time and peak memory at the start, so this run's own use can be computed at the end
    resources_start = resource_snapshot()
    thread_cpu_start = time.thread_time()

    # run records, written before the experiment starts, so every run has them
    if records is None:
        diff, run_info = get_uncommitted_diff(), get_run_info()
    else:
        # the chunk's records (same code, same process); only the start time is this row's
        diff, run_info = records[0], dict(records[1])
        run_info["start_time"] = datetime.datetime.now().isoformat(timespec="seconds")
    (run_dir / "uncommitted.diff").write_text(diff, encoding="utf-8")
    # "completed" / "failed" are set below; still "running" afterwards = killed from outside
    # (read by the aggregator's read_status)
    run_info["status"] = "running"
    # the link the UDE construction applies, as this code defines it (the summary reads it from here)
    run_info["link"] = link_name(OmegaConf.select(cfg, "architecture.model.construction", default="none"))
    update_run_info(run_dir, **run_info)

    completed = False
    try:
        # train, forecast and analyse (data -> model -> training -> metrics and plots)
        history, analysis = run_experiment(cfg, run_dir)

        # write the results npz into run_dir; the aggregator reads it later
        save_run(cfg=cfg, history=history, analysis=analysis, run_dir=run_dir)
        # this run's one-row summary (its row of sweep_summary.csv), next to its results
        write_run_summary(run_dir)

        # after saving, so a crash while saving counts as failed
        update_run_info(run_dir, status="completed")
        completed = True

        # one summary line straight to the terminal (sys.__stdout__ skips the log copy)
        elapsed = time.time() - t_start

        sys.__stdout__.write(
            f"\n{label}✓ Run finished in {elapsed:.1f}s  |  {cfg.architecture.name} | "
            f"{cfg.data.name} | preset={preset_name}\n\n"
        )
    except Exception as e:  # pylint: disable=broad-except
        # a failed run doesn't exit: needed so a multirun carries on

        update_run_info(run_dir, status="failed", error=f"{type(e).__name__}: {e}")
        # the full traceback (where it failed), in its own file: only failed runs have one,
        # and the terminal and run.log keep just the short message
        (run_dir / "fail_traceback.log").write_text(traceback.format_exc(), encoding="utf-8")
        log_file.write(f"\nRun failed: {type(e).__name__}: {e}\n"
                       f"Full traceback: {run_dir / 'fail_traceback.log'}\n")
        elapsed = time.time() - t_start
        sys.__stdout__.write(
            f"\n{label if chunked else ''}✗ Run failed in {elapsed:.1f}s  |  "
            f"{cfg.architecture.name} | {cfg.data.name} | preset={preset_name}\n"
            f"  {type(e).__name__}: {e}\n\n"
        )
    finally:
        # runs whether the run finished or failed:
        # wall time, CPU time and peak memory of this run into run_info.json (failed runs too)
        if chunked:
            # rows share the process: CPU time of this row's thread (JAX's own compute
            # threads are not in it), peak memory of the whole process so far
            snap = resource_snapshot()
            resources = {
                "wall_time_s": round(time.time() - t_start, 3),
                "thread_cpu_time_s": round(time.thread_time() - thread_cpu_start, 3),
                "process_peak_mem_mb": round(snap["peak_mem_mb"], 1),
            }
        else:
            resources = calc_resources(resources_start)
        update_run_info(run_dir, resources=resources)
        # close any open W&B / MLflow runs, so the next job in a multirun starts clean
        log.end_active_runs()
        # stop copying output to run.log and close it
        _reset_output()
        log_file.close()
    return completed


def _chunk_rows(cfg: DictConfig) -> list[int]:
    """
    The multistart rows of this job: ode_init.row (the job's first row) to
    min(row + rows_per_job, n_starts) - 1.

    Example:
        row 8, rows_per_job 4, n_starts 10 -> [8, 9]
    """
    row = int(cfg.ode_init.row)
    end = min(row + int(cfg.ode_init.rows_per_job), int(cfg.ode_init.n_starts))
    return list(range(row, end))


def _check_thread_safe(cfg: DictConfig) -> None:
    """
    Rows in threads (ode_init.workers > 1) need W&B, MLflow and the master panel off: they
    keep one active run / figure state per process and are not thread-safe.

    Raises:
        ValueError - naming each one that is on and the override that turns it off
    """
    on = [key for key in ("experiments.wandb.enabled", "experiments.mlflow.enabled",
                          "experiments.plotting.master_panel")
          if OmegaConf.select(cfg, key, default=False)]
    if on:
        raise ValueError(
            f"ode_init.workers={cfg.ode_init.workers} runs rows in threads, which needs "
            f"{', '.join(on)} off (not thread-safe). Add "
            + " ".join(f"{key}=false" for key in on) + ", or set ode_init.workers=1.")


def _row_config(cfg: DictConfig, row: int, chunk_dir: Path, row_dir: Path) -> DictConfig:
    """
    One row's config and its hydra_config/ folder, as Hydra would have made them for a job
    with ode_init.row=<row>: the job's config.yaml, hydra.yaml and overrides.yaml with the row
    (and hydra.yaml's output_dir) changed, so load_run and the aggregator read the row folder
    like any other run folder.

    Returns:
        row_cfg - copy of cfg with ode_init.row = row
    """
    subdir = str(HydraConfig.get().output_subdir or "hydra_config")
    src, dst = chunk_dir / subdir, row_dir / subdir
    dst.mkdir(parents=True, exist_ok=True)
    first = f"ode_init.row={int(cfg.ode_init.row)}"

    def row_overrides(overrides):
        return [f"ode_init.row={row}" if o == first else o for o in overrides]

    if (src / "config.yaml").exists():
        saved = OmegaConf.load(src / "config.yaml")
        OmegaConf.update(saved, "ode_init.row", row, force_add=True)
        OmegaConf.save(saved, dst / "config.yaml")
    if (src / "overrides.yaml").exists():
        OmegaConf.save(OmegaConf.create(row_overrides(
            list(OmegaConf.load(src / "overrides.yaml")))), dst / "overrides.yaml")
    if (src / "hydra.yaml").exists():
        saved = OmegaConf.load(src / "hydra.yaml")
        OmegaConf.update(saved, "hydra.runtime.output_dir", str(row_dir), force_add=True)
        task = OmegaConf.select(saved, "hydra.overrides.task", default=None)
        if task is not None:
            OmegaConf.update(saved, "hydra.overrides.task", row_overrides(list(task)))
        OmegaConf.save(saved, dst / "hydra.yaml")

    row_cfg = copy.deepcopy(cfg)
    OmegaConf.set_readonly(row_cfg, False)
    with open_dict(row_cfg):
        row_cfg.ode_init.row = row
    return row_cfg


def _cpu_type() -> str:
    """The CPU model, e.g. "AMD EPYC 9654 96-Core Processor" (Linux) or platform's name."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _row_folder_num(job_num: int, row: int, first_row: int, rows_per_job: int) -> int:
    """
    Folder number of one row of a chunk: the job's block of rows_per_job numbers, then the
    row's place in the job. Unique even when other parameters are swept along with the rows
    (e.g. experiments.train_end), where rows repeat across jobs; when only ode_init.row is
    swept, job j starts at row j * rows_per_job, so the folder number is the row.

    Returns:
        num - job_num * rows_per_job + (row - first_row)

    Args:
        job_num      - hydra.job.num of this job
        row          - the multistart row
        first_row    - the job's first row (ode_init.row)
        rows_per_job - ode_init.rows_per_job

    Example:
        rows_per_job 2, train_end swept over 20, 30: job 1 (train_end 30, rows 0, 1) gets
        folders 2 and 3, so it doesn't write into job 0's folders 0 and 1
    """
    return job_num * rows_per_job + (row - first_row)


def _run_chunk(cfg: DictConfig) -> None:
    """
    Several rows of a multistart in one job (ode_init.rows_per_job > 1): each row gets its own
    numbered folder <sweep>/<n>/ (_row_folder_num; n is the row when only the rows are swept)
    with everything a one-row job writes, and the job's own folder
    chunk_<job>/ gets chunk.log and chunk_info.json. The first row runs alone (it traces and
    compiles the training); the rest reuse that program, ode_init.workers at a time in threads.

    Raises:
        ValueError - workers > 1 with W&B, MLflow or the master panel on
    """
    hydra_cfg = HydraConfig.get()
    chunk_dir = Path(hydra_cfg.runtime.output_dir)
    sweep_dir = Path(hydra_cfg.sweep.dir)
    rows = _chunk_rows(cfg)
    rows_per_job = int(cfg.ode_init.rows_per_job)
    job_num = int(hydra_cfg.job.num)
    workers = int(cfg.ode_init.workers)
    if workers > 1:
        _check_thread_safe(cfg)

    t_start, cpu_start = time.time(), time.process_time()
    chunk_log = open(chunk_dir / "chunk.log", "w", encoding="utf-8", buffering=1)  # pylint: disable=consider-using-with
    chunk_out = Tee(sys.__stdout__, chunk_log) if cfg.experiments.print_to_terminal else chunk_log
    sys.stdout, sys.stderr = _ThreadRouter("stdout", chunk_out), _ThreadRouter("stderr", chunk_out)

    # run records: the same code and process for every row, so read git and the packages once
    records = (get_uncommitted_diff(), get_run_info())
    n_starts = int(cfg.ode_init.n_starts)

    def run_row(row: int) -> bool:
        row_dir = sweep_dir / str(_row_folder_num(job_num, row, rows[0], rows_per_job))
        t_row = time.time()
        try:
            row_dir.mkdir(parents=True, exist_ok=True)
            row_cfg = _row_config(cfg, row, chunk_dir, row_dir)
        except Exception as e:  # pylint: disable=broad-except
            # like a failed run: recorded, and the chunk carries on with its other rows
            print(f"row {row}: failed before it started: {type(e).__name__}: {e}")
            traceback.print_exc()
            return False
        ok = _run_one(row_cfg, row_dir, label=f"Row {row}/{n_starts}  ", records=records,
                      chunked=True)
        print(f"row {row}: {'completed' if ok else 'failed'} in {time.time() - t_row:.1f} s  ({row_dir})")
        return ok

    try:
        print(f"chunk {chunk_dir.name}: rows {rows[0]}..{rows[-1]} of {n_starts}, "
              f"{workers} worker(s)")
        # the first row alone: it compiles; the others then reuse the compiled program
        results = [run_row(rows[0])]
        if len(rows) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results += list(pool.map(run_row, rows[1:]))

        usage = resource.getrusage(resource.RUSAGE_SELF)
        to_mb = 1024**2 if sys.platform == "darwin" else 1024
        info = {
            "rows": rows,
            "rows_completed": sum(results),
            "rows_failed": len(results) - sum(results),
            "workers": workers,
            "wall_time_s": round(time.time() - t_start, 3),
            "process_cpu_time_s": round(time.process_time() - cpu_start, 3),
            "peak_mem_mb": round(usage.ru_maxrss / to_mb, 1),
            # as run_info.json: the Slurm node, never a local hostname
            "host": os.environ.get("SLURMD_NODENAME", "unknown")
                    if os.environ.get("SLURM_JOB_ID") else "local_or_not_slurm",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "cpu_type": _cpu_type(),
            "cpu_count": os.cpu_count(),
        }
        (chunk_dir / "chunk_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"chunk {chunk_dir.name}: {info['rows_completed']} completed, "
              f"{info['rows_failed']} failed in {info['wall_time_s']:.1f} s "
              f"(CPU {info['process_cpu_time_s']:.1f} s, peak {info['peak_mem_mb']:.0f} MB)")
    finally:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        chunk_log.close()


@hydra.main(config_path = "configs", config_name = "config", version_base=None)
def main(cfg: DictConfig)->None:
    """
    run experiment

    Entry point for every run. Hydra calls this once for a single run, and once per
    job in a multirun (each job gets its own folder and its own composed cfg).
    A multistart job with ode_init.rows_per_job > 1 runs several rows (_run_chunk).
    Never raises for a failed run: a failure is printed and recorded in run_info.json
    (status "failed", error), so a multirun carries on and still gets aggregated.

    doesn't print logs to terminal during multirun

    Returns:
        None - everything is written into the run folder (results npz, run_info.json, run.log)

    Args:
        cfg - the composed config for this run (Hydra builds it from configs/config.yaml,
            the preset and any command-line overrides)
    """
    if int(OmegaConf.select(cfg, "ode_init.rows_per_job", default=1)) > 1:
        _run_chunk(cfg)
        return
    # the folder Hydra made for this run, e.g. outputs/<date>/<preset>_<time>/
    # or multirun/<date>/<time>/3/ for job 3 of a multirun
    _run_one(cfg, Path(HydraConfig.get().runtime.output_dir))

if __name__ == "__main__":
    main()          # pylint: disable=no-value-for-parameter
