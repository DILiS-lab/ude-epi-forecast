"""
Print what a preset sweeps over, using sweep_values (src/utils/printing_reporting.py).

Composes configs/config.yaml with presets=<name> (no training, nothing written) and prints
the swept keys, their values and the number of runs, then the header table a real multirun
prints at the start (printing_multirun_header).

Usage:
    uv run python scripts/check_sweep_vals.py seed_sweep
    uv run python scripts/check_sweep_vals.py configs/presets/seed_sweep.yaml   (a path works too)
"""
import math
import sys
from pathlib import Path

# This script lives in scripts/, so the project root (which exposes the `src` package)
# is not on sys.path when run as `python scripts/check_sweep_vals.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from hydra import compose, initialize_config_dir

from src.utils.printing_reporting import printing_multirun_header, sweep_values


def check_sweep_vals(preset: str) -> dict[str, list[str]]:
    """
    Compose one preset and print what it sweeps over.

    Returns:
        swept - {key: [values]} from sweep_values; {} for a single-run preset

    Args:
        preset - preset name (seed_sweep) or path to its yaml; the folder and .yaml are dropped
    """
    name = Path(preset).stem
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        cfg = compose("config", overrides=[f"presets={name}"], return_hydra_config=True)

    swept = sweep_values(cfg)
    print(f"\n{name}")
    if not swept:
        print("  no sweep (single run)")
    for key, values in swept.items():
        print(f"  {key} ({len(values)}): {values}")
    if swept:
        print(f"  runs: {math.prod(len(v) for v in swept.values())}")

    # the header a real multirun prints at the start (no aggregate folder exists here)
    printing_multirun_header(cfg, Path("(none, check only)"))
    return swept


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        check_sweep_vals(arg)
