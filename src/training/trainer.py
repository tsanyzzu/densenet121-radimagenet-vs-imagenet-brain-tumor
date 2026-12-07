from __future__ import annotations

import copy
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.data.dataset import build_dataloaders
from src.models.densenet121 import build_densenet121
from src.training.engine import EarlyStopping, compute_epoch_metrics, run_epoch
from src.training.freeze_policy import apply_freeze_policy, build_optimizer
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


def _write_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _append_history_row(
    history_path: Path, row: Dict[str, Any], write_header: bool
) -> None:
    mode = "w" if write_header else "a"
    with open(history_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _build_checkpoint_payload(
    run_id: str,
    pretrained_source: str,
    strategy: str,
    seed: int,
    epoch: int,
    val_loss: float,
    model: nn.Module,
    early_stopping: EarlyStopping,
    cfg: Dict[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """Build checkpoint dict; omit optimizer state for lightweight best_checkpoint."""
    payload: Dict[str, Any] = {
        "run_id": run_id,
        "pretrained_source": pretrained_source,
        "strategy": strategy,
        "seed": int(seed),
        "epoch": int(epoch),
        "best_epoch": early_stopping.best_epoch,
        "best_val_macro_f1": early_stopping.best_score,
        "val_loss": float(val_loss),
        "model_state_dict": model.state_dict(),
        "class_names": list(cfg["dataset"]["class_names"]),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["early_stopping_state"] = early_stopping.state_dict()
    return payload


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
    keep_last_checkpoint: bool = False,
) -> Dict[str, Any]:
    """Execute one training run with resume support and standard run artifacts."""
    run_cfg = copy.deepcopy(cfg)
    if max_epochs_override is not None:
        run_cfg["training"]["max_epochs"] = int(max_epochs_override)

    base_out = output_dir if output_dir is not None else run_cfg.get("outputs", {}).get("base_dir")
    run_dir = get_run_output_dir(pretrained_source, strategy, seed, base_output_dir=base_out)
    run_id = format_run_id(pretrained_source, strategy, seed)
    summary_path = run_dir / "summary.json"

    allow_overwrite = overwrite or bool(run_cfg.get("outputs", {}).get("overwrite_existing_run", False))
    if summary_path.is_file() and not allow_overwrite and not resume:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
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
            ckpt = torch.load(last_ckpt_path, map_location=target_device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            early_stopping.load_state_dict(ckpt["early_stopping_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            logger.info("resuming run=%s from epoch=%d", run_id, start_epoch)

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
            "start_time_utc": datetime.now(timezone.utc).isoformat(),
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
                train_m = run_epoch(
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
                val_m = run_epoch(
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

                is_best = early_stopping.step(val_m["macro_f1"], epoch)
                epochs_trained = epoch

                row = {
                    "epoch": epoch,
                    "train_loss": round(train_m["loss"], 6),
                    "val_loss": round(val_m["loss"], 6),
                    "train_acc": round(train_m["accuracy"], 6),
                    "val_acc": round(val_m["accuracy"], 6),
                    "train_macro_f1": round(train_m["macro_f1"], 6),
                    "val_macro_f1": round(val_m["macro_f1"], 6),
                    "lr_backbone": lr_by_name["backbone"],
                    "lr_classifier": lr_by_name["classifier"],
                    "epoch_duration_sec": round(ep_sec, 3),
                    "is_best": int(is_best),
                }
                write_hdr = epoch == 1 and not (resume and history_path.is_file())
                _append_history_row(history_path, row, write_header=write_hdr)

                last_payload = _build_checkpoint_payload(
                    run_id, pretrained_source, strategy, seed, epoch,
                    val_m["loss"], model, early_stopping, run_cfg, optimizer=optimizer,
                )
                torch.save(last_payload, last_ckpt_path)

                if is_best:
                    best_payload = _build_checkpoint_payload(
                        run_id, pretrained_source, strategy, seed, epoch,
                        val_m["loss"], model, early_stopping, run_cfg, optimizer=None,
                    )
                    torch.save(best_payload, best_ckpt_path)

                logger.info(
                    "epoch=%02d/%02d train_loss=%.4f val_loss=%.4f train_f1=%.4f val_f1=%.4f time=%.2fs best=%d",
                    epoch, max_epochs, train_m["loss"], val_m["loss"],
                    train_m["macro_f1"], val_m["macro_f1"], ep_sec, int(is_best),
                )

                if bool(es_cfg.get("enabled", True)) and early_stopping.should_stop:
                    logger.info(
                        "early_stopping triggered at epoch=%d best_epoch=%d best_val_macro_f1=%.4f",
                        epoch, early_stopping.best_epoch, early_stopping.best_score,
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

        if not keep_last_checkpoint and last_ckpt_path.is_file():
            last_ckpt_path.unlink()

        return summary
    finally:
        close_logger_handlers(logger)
