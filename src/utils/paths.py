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


def resolve_project_path(
    path_value: Optional[Path | str],
    default: Optional[Path] = None,
) -> Path:
    """Resolve a path relative to PROJECT_ROOT, falling back to default."""
    if path_value is None:
        return default if default is not None else PROJECT_ROOT
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_run_output_dir(
    pretrained_source: str,
    strategy: str,
    seed: int,
    base_output_dir: Optional[Path | str] = None,
) -> Path:
    """Return the output directory path for a specific experiment run."""
    base = resolve_project_path(base_output_dir, default=OUTPUTS_DIR)
    return base / "runs" / pretrained_source / strategy / f"seed_{seed}"