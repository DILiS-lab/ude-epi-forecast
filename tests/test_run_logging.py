"""
run_logging imports wandb and mlflow only inside the functions that use them.

Importing the two takes ~1 s together; at the top of run_logging every run paid it, even with
tracking switched off.

Tests:
    test_tracking_packages_not_imported_until_used - importing run_logging and closing runs at
                                                     the end of a job load neither package
"""
import subprocess
import sys
from pathlib import Path


def test_tracking_packages_not_imported_until_used():
    """In a fresh interpreter (pytest itself may already have imported them), importing
    run_logging and calling end_active_runs, which every run does at the end, leaves wandb and
    mlflow unimported."""
    code = (
        "import sys\n"
        "import src.utils.run_logging as rl\n"
        "rl.end_active_runs()\n"
        "print(sorted(m for m in ('wandb', 'mlflow') if m in sys.modules))\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_root,
                            capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
