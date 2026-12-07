from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torchvision
from torchvision import models

from src.utils.paths import PROJECT_ROOT


def _resolve_radimagenet_checkpoint(rad_cfg: Dict[str, Any]) -> Path:
    """Resolve RadImageNet DenseNet121 checkpoint from local path or HuggingFace Hub."""
    local_path = rad_cfg.get("local_checkpoint_path")
    if local_path:
        path = Path(local_path)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Configured RadImageNet checkpoint not found: {path}")
        return path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download RadImageNet weights. Install via requirements.txt."
        ) from exc

    repo_id = rad_cfg["hf_repo_id"]
    filename = rad_cfg["hf_filename"]
    try:
        downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download RadImageNet checkpoint '{filename}' from '{repo_id}'. "
            "No fallback to ImageNet or random weights is permitted."
        ) from exc
    return Path(downloaded)


def _load_radimagenet_backbone(rad_cfg: Dict[str, Any]) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load Lab-Rasool/RadImageNet DenseNet121 weights into torchvision DenseNet121."""
    ckpt_path = _resolve_radimagenet_checkpoint(rad_cfg)
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_sd, dict):
        raise RuntimeError(f"Expected state_dict mapping in {ckpt_path}, got {type(raw_sd).__name__}")

    src_prefix = str(rad_cfg.get("backbone_prefix_to_strip", "backbone.0."))
    dst_prefix = str(rad_cfg.get("target_backbone_prefix", "features."))

    mapped_sd = {}
    unmapped_keys = []
    for key, tensor in raw_sd.items():
        if key.startswith(src_prefix):
            mapped_sd[dst_prefix + key[len(src_prefix):]] = tensor
        else:
            unmapped_keys.append(key)

    if not mapped_sd:
        raise RuntimeError(
            f"No keys matched prefix {src_prefix!r} in RadImageNet checkpoint {ckpt_path}."
        )

    model = models.densenet121(weights=None)
    result = model.load_state_dict(mapped_sd, strict=False)

    missing_backbone = [k for k in result.missing_keys if not k.startswith("classifier.")]
    if missing_backbone:
        raise RuntimeError(
            f"RadImageNet backbone incomplete: {len(missing_backbone)} missing keys "
            f"(e.g. {missing_backbone[:5]})."
        )
    if result.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys after mapping RadImageNet state_dict: {result.unexpected_keys[:5]}"
        )

    load_info = {
        "pretrained_source": "radimagenet",
        "checkpoint_path": str(ckpt_path),
        "prefix_mapping": f"{src_prefix} -> {dst_prefix}",
        "total_source_keys": len(raw_sd),
        "mapped_backbone_keys": len(mapped_sd),
        "unmapped_source_keys": len(unmapped_keys),
        "missing_backbone_keys": 0,
        "unexpected_keys": 0,
    }
    return model, load_info


def _load_imagenet_backbone(img_cfg: Dict[str, Any]) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load official Torchvision ImageNet DenseNet121 weights."""
    weights_name = str(img_cfg.get("weights_enum", "IMAGENET1K_V1"))
    weights = getattr(models.DenseNet121_Weights, weights_name)
    model = models.densenet121(weights=weights)

    load_info = {
        "pretrained_source": "imagenet",
        "weights_enum": weights_name,
        "torchvision_version": torchvision.__version__,
        "backbone_state_keys": sum(1 for k in model.state_dict() if k.startswith("features.")),
    }
    return model, load_info


def build_densenet121(
    pretrained_source: str,
    num_classes: int,
    seed: int,
    model_cfg: Dict[str, Any],
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build DenseNet121 with verified pretrained backbone and seeded classification head."""
    source = pretrained_source.lower()
    sources_cfg = model_cfg["pretrained_sources"]

    if source == "imagenet":
        model, load_info = _load_imagenet_backbone(sources_cfg["imagenet"])
    elif source == "radimagenet":
        model, load_info = _load_radimagenet_backbone(sources_cfg["radimagenet"])
    else:
        raise ValueError(f"Unsupported pretrained_source: {pretrained_source!r}")

    # Re-seed immediately before head creation so ImageNet & RadImageNet share identical head init
    torch.manual_seed(seed)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, int(num_classes), bias=True)

    load_info["num_classes"] = int(num_classes)
    load_info["classifier_in_features"] = int(in_features)
    load_info["head_init_seed"] = int(seed)
    return model, load_info
