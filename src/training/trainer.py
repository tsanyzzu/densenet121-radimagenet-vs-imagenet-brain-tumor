from __future__ import annotations

import contextlib
import copy
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.data.dataset import build_dataloaders
from src.models.densenet121 import build_densenet121
from src.training.freeze_policy import (
    apply_freeze_policy,
    build_optimizer,
    set_frozen_bn_eval,
)
from src.training.reproducibility import collect_environment_info, seed_everything
from src.utils.config import save_yaml
from src.utils.logger import close_logger_handlers, setup_logger
from src.utils.paths import format_run_id, get_run_output_dir

HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "train_macro_f1",
    "val_macro_f1",
    "lr_backbone",
    "lr_classifier",
    "epoch_duration_sec",
    "is_best",
]


def compute_epoch_metrics(
    targets: Sequence[int],
    preds: Sequence[int],
    avg_loss: float,
    num_classes: int = 4,
) -> Dict[str, float]:
    """Compute epoch-level accuracy and macro precision/recall/F1 on aggregated predictions."""
    labels = list(range(num_classes))
    acc = float(accuracy_score(targets, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, preds, labels=labels, average="macro", zero_division=0
    )
    return {
        "loss": float(avg_loss),
        "accuracy": acc,
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


class EarlyStopping:
    """Patience-based early stopping on validation Macro-F1 (mode='max', earliest tie-breaker)."""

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


def _write_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _append_history_row(history_path: Path, row: Dict[str, Any], write_header: bool) -> None:
    mode = "w" if write_header else "a"
    with open(history_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _run_epoch(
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

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            amp_ctx = torch.cuda.amp.autocast() if use_amp else contextlib.nullcontext()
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

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_targets.extend(labels.detach().cpu().tolist())
            all_preds.extend(logits.detach().argmax(dim=1).cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    return compute_epoch_metrics(all_targets, all_preds, avg_loss, num_classes=num_classes)


def _build_checkpoint_payload(
    run_id: str,
    pretrained_source: str,
    strategy: str,
    seed: int,
    epoch: int,
    val_metrics: Dict[str, float],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    early_stopping: EarlyStopping,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "pretrained_source": pretrained_source,
        "strategy": strategy,
        "seed": int(seed),
        "epoch": int(epoch),
        "best_epoch": early_stopping.best_epoch,
        "best_val_macro_f1": early_stopping.best_score,
        "val_loss": val_metrics["loss"],
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "early_stopping_state": early_stopping.state_dict(),
        "class_names": list(cfg["dataset"]["class_names"]),
        "config": cfg,
    }


def run_single_experiment(
    pretrained_source: str,
    strategy: str,
    seed: int,
    cfg: Dict[str, Any],
    output_dir: Optional[Path | str] = None,
    resume: bool = False,
    overwrite: bool = False,
    max_epochs_override: Optional[int] = None,
    subset_size: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """Execute one training run and write all 8 standard run artifacts."""
    run_cfg = copy.deepcopy(cfg)
    if max_epochs_override is not None:
        run_cfg["training"]["max_epochs"] = int(max_epochs_override)

    base_out = output_dir if output_dir is not None else run_cfg.get("outputs", {}).get("base_dir")
    run_dir = get_run_output_dir(pretrained_source, strategy, seed, base_output_dir=base_out)
    run_id = format_run_id(pretrained_source, strategy, seed)
    summary_path = run_dir / "summary.json"

    allow_overwrite = overwrite or bool(run_cfg.get("outputs", {}).get("overwrite_existing_run", False))
    if summary_path.is_file() and not allow_overwrite and not resume:
        with open(summary_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("status") == "COMPLETED":
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(name=run_id, log_file=run_dir / "training.log")

    try:
        deterministic = bool(run_cfg.get("reproducibility", {}).get("deterministic_algorithms", True))
        seed_everything(seed, deterministic=deterministic)

        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        num_classes = int(run_cfg["model"]["num_classes"])
        model, load_info = build_densenet121(
            pretrained_source=pretrained_source,
            num_classes=num_classes,
            seed=seed,
            model_cfg=run_cfg["model"],
        )
        freeze_report = apply_freeze_policy(model, strategy, run_cfg["model"])
        model.to(target_device)

        optimizer = build_optimizer(model, run_cfg["training"])
        criterion = nn.CrossEntropyLoss()

        train_loader, val_loader = build_dataloaders(
            run_cfg, seed=seed, subset_size=subset_size
        )

        es_cfg = run_cfg["early_stopping"]
        early_stopping = EarlyStopping(
            patience=int(es_cfg["patience"]),
            min_delta=float(es_cfg["min_delta"]),
        )

        max_epochs = int(run_cfg["training"]["max_epochs"])
        freeze_bn_eval = bool(freeze_report["freeze_backbone_bn_stats"])
        use_amp = bool(run_cfg["training"].get("mixed_precision", False)) and target_device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

        save_yaml(run_cfg, run_dir / "config.yaml")
        _write_json(freeze_report, run_dir / "trainable_parameters.json")

        history_path = run_dir / "history.csv"
        last_ckpt_path = run_dir / "last_checkpoint.pth"
        best_ckpt_path = run_dir / "best_checkpoint.pth"
        metadata_path = run_dir / "metadata.json"

        start_epoch = 1
        if resume and last_ckpt_path.is_file():
            ckpt = torch.load(last_ckpt_path, map_location=target_device)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            early_stopping.load_state_dict(ckpt["early_stopping_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            logger.info("resuming run=%s from epoch=%d", run_id, start_epoch)

        start_iso = datetime.now(timezone.utc).isoformat()
        metadata: Dict[str, Any] = {
            "run_id": run_id,
            "pretrained_source": pretrained_source,
            "strategy": strategy,
            "seed": int(seed),
            "dataset_name": run_cfg["dataset"]["dataset_name"],
            "split_manifest_path": run_cfg["dataset"]["split_manifest_path"],
            "subset_size": subset_size,
            "device": str(target_device),
            "trainable_parameters": freeze_report["trainable_parameters"],
            "total_parameters": freeze_report["total_parameters"],
            "pretrained_load_info": load_info,
            "environment": collect_environment_info(),
            "start_time_utc": start_iso,
            "status": "RUNNING",
        }
        _write_json(metadata, metadata_path)

        if target_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(target_device)

        run_t0 = time.perf_counter()
        lr_by_name = {g["name"]: float(g["lr"]) for g in optimizer.param_groups}
        epochs_trained = start_epoch - 1

        if not early_stopping.should_stop:
            for epoch in range(start_epoch, max_epochs + 1):
                ep_t0 = time.perf_counter()
                train_metrics = _run_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    device=target_device,
                    optimizer=optimizer,
                    freeze_bn_eval=freeze_bn_eval,
                    scaler=scaler,
                    use_amp=use_amp,
                    num_classes=num_classes,
                )
                val_metrics = _run_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=target_device,
                    optimizer=None,
                    num_classes=num_classes,
                )
                if target_device.type == "cuda":
                    torch.cuda.synchronize(target_device)
                ep_sec = time.perf_counter() - ep_t0

                is_best = early_stopping.step(val_metrics["macro_f1"], epoch)
                epochs_trained = epoch

                row = {
                    "epoch": epoch,
                    "train_loss": round(train_metrics["loss"], 6),
                    "val_loss": round(val_metrics["loss"], 6),
                    "train_acc": round(train_metrics["accuracy"], 6),
                    "val_acc": round(val_metrics["accuracy"], 6),
                    "train_macro_f1": round(train_metrics["macro_f1"], 6),
                    "val_macro_f1": round(val_metrics["macro_f1"], 6),
                    "lr_backbone": lr_by_name["backbone"],
                    "lr_classifier": lr_by_name["classifier"],
                    "epoch_duration_sec": round(ep_sec, 3),
                    "is_best": int(is_best),
                }
                _append_history_row(history_path, row, write_header=(epoch == 1 and not (resume and history_path.is_file())))

                payload = _build_checkpoint_payload(
                    run_id=run_id,
                    pretrained_source=pretrained_source,
                    strategy=strategy,
                    seed=seed,
                    epoch=epoch,
                    val_metrics=val_metrics,
                    model=model,
                    optimizer=optimizer,
                    early_stopping=early_stopping,
                    cfg=run_cfg,
                )
                torch.save(payload, last_ckpt_path)
                if is_best:
                    torch.save(payload, best_ckpt_path)

                logger.info(
                    "epoch=%02d/%02d train_loss=%.4f val_loss=%.4f train_f1=%.4f val_f1=%.4f time=%.2fs best=%d",
                    epoch,
                    max_epochs,
                    train_metrics["loss"],
                    val_metrics["loss"],
                    train_metrics["macro_f1"],
                    val_metrics["macro_f1"],
                    ep_sec,
                    int(is_best),
                )

                if bool(es_cfg.get("enabled", True)) and early_stopping.should_stop:
                    logger.info(
                        "early_stopping triggered at epoch=%d best_epoch=%d best_val_macro_f1=%.4f",
                        epoch,
                        early_stopping.best_epoch,
                        early_stopping.best_score,
                    )
                    break

        total_sec = round(time.perf_counter() - run_t0, 3)
        peak_gpu_mb = (
            round(torch.cuda.max_memory_allocated(target_device) / (1024**2), 2)
            if target_device.type == "cuda"
            else 0.0
        )

        metadata.update(
            {
                "end_time_utc": datetime.now(timezone.utc).isoformat(),
                "total_duration_sec": total_sec,
                "epochs_trained": epochs_trained,
                "stopped_early": early_stopping.should_stop,
                "best_epoch": early_stopping.best_epoch,
                "best_val_macro_f1": early_stopping.best_score,
                "peak_gpu_memory_mb": peak_gpu_mb,
                "status": "COMPLETED",
            }
        )
        _write_json(metadata, metadata_path)

        summary = {
            "run_id": run_id,
            "pretrained_source": pretrained_source,
            "strategy": strategy,
            "seed": int(seed),
            "status": "COMPLETED",
            "epochs_trained": epochs_trained,
            "stopped_early": early_stopping.should_stop,
            "best_epoch": early_stopping.best_epoch,
            "best_val_macro_f1": early_stopping.best_score,
            "total_duration_sec": total_sec,
            "peak_gpu_memory_mb": peak_gpu_mb,
            "trainable_parameters": freeze_report["trainable_parameters"],
            "best_checkpoint_path": str(best_ckpt_path),
        }
        _write_json(summary, summary_path)
        return summary
    finally:
        close_logger_handlers(logger)
