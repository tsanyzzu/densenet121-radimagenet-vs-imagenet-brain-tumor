from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn


def _matches_module_prefix(param_name: str, prefixes: List[str]) -> bool:
    return any(param_name == p or param_name.startswith(f"{p}.") for p in prefixes)


def set_frozen_bn_eval(model: nn.Module) -> int:
    """Keep BatchNorm layers whose parameters are frozen in eval mode (call after model.train())."""
    frozen_bn_count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters())
            if params and all(not p.requires_grad for p in params):
                module.eval()
                frozen_bn_count += 1
    return frozen_bn_count


def apply_freeze_policy(
    model: nn.Module,
    strategy: str,
    model_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply freeze-unfreeze strategy to DenseNet121 and verify exact trainable parameter count."""
    strategies_cfg = model_cfg["strategies"]
    if strategy not in strategies_cfg:
        raise ValueError(f"Unknown freeze strategy {strategy!r}. Valid: {list(strategies_cfg)}")

    strat_cfg = strategies_cfg[strategy]
    trainable_modules: List[str] = list(strat_cfg["trainable_modules"])
    expected_trainable = strat_cfg.get("expected_trainable_params")

    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if _matches_module_prefix(name, trainable_modules):
            param.requires_grad = True

    # Strict verification of trainable vs frozen parameters
    trainable_names: List[str] = []
    trainable_params = 0
    frozen_params = 0
    for name, param in model.named_parameters():
        allowed = _matches_module_prefix(name, trainable_modules)
        if param.requires_grad and not allowed:
            raise RuntimeError(f"Disallowed parameter is trainable under {strategy!r}: {name}")
        if not param.requires_grad and allowed:
            raise RuntimeError(f"Allowed parameter remained frozen under {strategy!r}: {name}")

        if param.requires_grad:
            trainable_names.append(name)
            trainable_params += param.numel()
        else:
            frozen_params += param.numel()

    if expected_trainable is not None and trainable_params != int(expected_trainable):
        raise RuntimeError(
            f"Strategy {strategy!r} trainable params mismatch: "
            f"expected {expected_trainable}, got {trainable_params}"
        )

    freeze_bn = bool(strat_cfg.get("freeze_backbone_bn_stats", False))
    frozen_bn_count = set_frozen_bn_eval(model) if freeze_bn else 0

    total_params = trainable_params + frozen_params
    return {
        "strategy": strategy,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "trainable_percentage": round(100.0 * trainable_params / total_params, 4),
        "trainable_modules": trainable_modules,
        "freeze_backbone_bn_stats": freeze_bn,
        "frozen_bn_modules_count": frozen_bn_count,
        "trainable_parameter_count_tensors": len(trainable_names),
    }


def build_optimizer(
    model: nn.Module,
    training_cfg: Dict[str, Any],
) -> torch.optim.AdamW:
    """Build AdamW optimizer with differential learning rates for backbone and classifier."""
    opt_name = str(training_cfg.get("optimizer", "adamw")).lower()
    if opt_name != "adamw":
        raise ValueError(f"Unsupported optimizer {opt_name!r}; expected 'adamw'.")

    lr_backbone = float(training_cfg["lr_backbone"])
    lr_classifier = float(training_cfg["lr_classifier"])
    weight_decay = float(training_cfg.get("weight_decay", 0.01))

    backbone_params: List[nn.Parameter] = []
    classifier_params: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("classifier."):
            classifier_params.append(param)
        elif name.startswith("features."):
            backbone_params.append(param)
        else:
            raise RuntimeError(f"Unrecognized trainable parameter group for {name!r}")

    if not backbone_params or not classifier_params:
        raise RuntimeError(
            f"Expected non-empty backbone ({len(backbone_params)}) and classifier ({len(classifier_params)}) groups."
        )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone, "name": "backbone"},
            {"params": classifier_params, "lr": lr_classifier, "name": "classifier"},
        ],
        weight_decay=weight_decay,
    )

    # Verify every trainable parameter appears exactly once and zero frozen parameters are included
    expected_ids = {id(p) for p in model.parameters() if p.requires_grad}
    opt_ids: List[int] = [id(p) for g in optimizer.param_groups for p in g["params"]]
    if len(opt_ids) != len(set(opt_ids)):
        raise RuntimeError("Duplicate parameter detected across optimizer parameter groups.")
    if set(opt_ids) != expected_ids:
        raise RuntimeError("Optimizer parameter set does not match model trainable parameters.")

    return optimizer
