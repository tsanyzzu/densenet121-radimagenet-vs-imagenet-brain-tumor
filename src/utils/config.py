from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from src.utils.paths import CONFIGS_DIR, format_run_id, get_run_output_dir


def load_yaml(file_path: Path | str) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(data: Dict[str, Any], file_path: Path | str) -> None:
    """Save a dictionary to a YAML file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)


def validate_config_schema(cfg: Dict[str, Any]) -> None:
    """Validate required structure and basic value ranges of the merged config."""
    required_sections = ("dataset", "model", "factors", "training", "early_stopping")
    for section in required_sections:
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Missing or invalid config section: {section!r}")

    training = cfg["training"]
    if int(training.get("batch_size", 0)) <= 0:
        raise ValueError(f"Expected positive training.batch_size, got {training.get('batch_size')!r}")
    if int(training.get("max_epochs", 0)) <= 0:
        raise ValueError(f"Expected positive training.max_epochs, got {training.get('max_epochs')!r}")
    if float(training.get("lr_backbone", 0)) <= 0 or float(training.get("lr_classifier", 0)) <= 0:
        raise ValueError("Learning rates must be positive numbers.")

    early_stopping = cfg["early_stopping"]
    if early_stopping.get("enabled") and int(early_stopping.get("patience", 0)) <= 0:
        raise ValueError(f"Expected positive early_stopping.patience, got {early_stopping.get('patience')!r}")

    factors = cfg["factors"]
    for key in ("pretrained_sources", "strategies", "seeds"):
        if not factors.get(key):
            raise ValueError(f"Expected non-empty factors.{key}")

    class_names = cfg["dataset"].get("class_names", [])
    if len(class_names) != 4:
        raise ValueError(f"Expected 4 dataset classes, got {len(class_names)}: {class_names}")


def load_full_config(configs_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load and merge dataset.yaml, model.yaml, and experiment.yaml."""
    cfg_dir = Path(configs_dir) if configs_dir is not None else CONFIGS_DIR

    dataset_cfg = load_yaml(cfg_dir / "dataset.yaml")
    model_cfg = load_yaml(cfg_dir / "model.yaml")
    experiment_cfg = load_yaml(cfg_dir / "experiment.yaml")

    full_cfg = {
        "experiment_name": experiment_cfg.get("experiment_name", "densenet121_experiment"),
        "dataset": dataset_cfg,
        "model": model_cfg,
        "factors": experiment_cfg.get("factors", {}),
        "training": experiment_cfg.get("training", {}),
        "early_stopping": experiment_cfg.get("early_stopping", {}),
        "reproducibility": experiment_cfg.get("reproducibility", {}),
        "convergence": experiment_cfg.get("convergence", {}),
        "outputs": experiment_cfg.get("outputs", {}),
    }

    validate_config_schema(full_cfg)
    return full_cfg


def generate_experiment_grid(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate unique run specifications from the factorial grid in cfg['factors']."""
    validate_config_schema(cfg)

    factors = cfg["factors"]
    model_strategies = cfg["model"].get("strategies", {})
    base_output_dir = cfg.get("outputs", {}).get("base_dir")

    grid: List[Dict[str, Any]] = []
    seen_run_ids = set()

    for source in factors["pretrained_sources"]:
        for strategy in factors["strategies"]:
            strat_info = model_strategies.get(strategy, {})
            for seed in factors["seeds"]:
                run_id = format_run_id(source, strategy, seed)
                if run_id in seen_run_ids:
                    raise ValueError(f"Duplicate run_id generated: {run_id!r}")
                seen_run_ids.add(run_id)

                grid.append(
                    {
                        "run_id": run_id,
                        "pretrained_source": source,
                        "strategy": strategy,
                        "seed": seed,
                        "expected_trainable_params": strat_info.get("expected_trainable_params"),
                        "freeze_backbone_bn_stats": strat_info.get("freeze_backbone_bn_stats", False),
                        "run_dir": get_run_output_dir(source, strategy, seed, base_output_dir),
                    }
                )

    return grid