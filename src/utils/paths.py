from __future__ import annotations

from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_DIR = PROJECT_ROOT / "dataset"
SPLITS_DIR = DATASET_DIR / "splits"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def format_run_id(pretrained_source: str, strategy: str, seed: int) -> str:
    """Return canonical run ID: '<pretrained_source>__<strategy>__seed_<seed>'."""
    return f"{pretrained_source}__{strategy}__seed_{seed}"


def parse_run_id(run_id: str) -> dict[str, str | int]:
    """Parse a canonical run ID into its factor dictionary."""
    parts = run_id.split("__")
    if len(parts) != 3 or not parts[2].startswith("seed_"):
        raise ValueError(
            f"Invalid run_id format: {run_id!r}. Expected '<source>__<strategy>__seed_<int>'."
        )
    return {
        "pretrained_source": parts[0],
        "strategy": parts[1],
        "seed": int(parts[2][len("seed_"):]),
    }


def get_run_output_dir(
    pretrained_source: str,
    strategy: str,
    seed: int,
    base_output_dir: Optional[Path | str] = None,
) -> Path:
    """Return the output directory path for a specific experiment run."""
    if base_output_dir is None:
        base = OUTPUTS_DIR
    else:
        p = Path(base_output_dir)
        base = p if p.is_absolute() else PROJECT_ROOT / p
    return base / "runs" / pretrained_source / strategy / f"seed_{seed}"