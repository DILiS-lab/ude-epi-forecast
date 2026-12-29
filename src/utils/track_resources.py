"""
Compute resources used by one run: wall time, CPU time and peak memory.

Standard library only (`resource`, `time`); Linux and macOS (`resource` doesn't exist on Windows).

Usage (main.py):
    start = resource_snapshot()        # when the run starts
    ...
    calc_resources(start)              # when it ends -> written into run_info.json

Several jobs can share one Python process (a local Hydra multirun runs its jobs one
after another in the same process; joblib reuses its workers). Wall and CPU time are
therefore differences between two snapshots, which is exact per run. Peak memory cannot
be reset, so it is the process's peak so far: exact per run only when each job has its
own process (Slurm / submitit), an upper bound otherwise.
"""
import resource
import sys
import time


def resource_snapshot() -> dict[str, float]:
    """
    CPU time and peak memory of this process so far, plus a wall-clock time stamp.

    Returns:
        snapshot - {"wall": seconds since the epoch,
                    "cpu": user + system CPU seconds of this process so far,
                    "peak_mem_mb": highest resident memory of this process so far, in MB}
    """
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux
    to_mb = 1024**2 if sys.platform == "darwin" else 1024
    return {
        "wall": time.time(),
        "cpu": usage.ru_utime + usage.ru_stime,
        "peak_mem_mb": usage.ru_maxrss / to_mb,
    }


def calc_resources(start: dict[str, float]) -> dict[str, float]:
    """
    Resources used since `start` (a resource_snapshot taken when the run began).

    Returns:
        resources - {"wall_time_s": wall-clock seconds of this run,
                     "cpu_time_s": CPU seconds of this run (can exceed wall time when
                         JAX uses several cores),
                     "peak_mem_mb": the process's peak memory so far, in MB; exact per run
                         only when each job has its own process (see module docstring)}

    Args:
        start - the snapshot from resource_snapshot() at the start of the run
    """
    end = resource_snapshot()
    return {
        "wall_time_s": round(end["wall"] - start["wall"], 3),
        "cpu_time_s": round(end["cpu"] - start["cpu"], 3),
        "peak_mem_mb": round(end["peak_mem_mb"], 1),
    }
