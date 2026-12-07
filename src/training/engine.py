from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.training.freeze_policy import set_frozen_bn_eval


def compute_epoch_metrics(
    targets: Sequence[int],
    preds: Sequence[int],
    avg_loss: float,
    num_classes: int = 4,
) -> Dict[str, float]:
    """Compute epoch-level accuracy and macro metrics on full predictions."""
    labels = list(range(num_classes))
    acc = float(accuracy_score(targets, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        targets, preds, labels=labels, average="macro", zero_division=0
    )
    return {
        "loss": float(avg_loss),
        "accuracy": acc,
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
    }


class EarlyStopping:
    """Patience-based early stopping on val_macro_f1 (earliest tie-breaker)."""

    def __init__(self, patience: int = 8, min_delta: float = 1e-4) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score: Optional[float] = None
        self.best_epoch: int = 0
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, score: float, epoch: int) -> bool:
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_score = state["best_score"]
        self.best_epoch = int(state["best_epoch"])
        self.counter = int(state["counter"])
        self.should_stop = bool(state["should_stop"])


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    freeze_bn_eval: bool = False,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = False,
    num_classes: int = 4,
) -> Dict[str, float]:
    """Run one training or validation epoch and return aggregated metrics."""
    is_train = optimizer is not None
    if is_train:
        model.train()
        if freeze_bn_eval:
            set_frozen_bn_eval(model)
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0
    all_targets: List[int] = []
    all_preds: List[int] = []

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            amp_ctx = (
                torch.cuda.amp.autocast()
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            bsz = labels.size(0)
            total_loss += float(loss.item()) * bsz
            total_samples += bsz
            all_targets.extend(labels.detach().cpu().tolist())
            all_preds.extend(logits.detach().argmax(dim=1).cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    return compute_epoch_metrics(
        all_targets, all_preds, avg_loss, num_classes=num_classes
    )
