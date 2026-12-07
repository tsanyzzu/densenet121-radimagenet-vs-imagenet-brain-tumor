from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import models

from src.data.dataset import build_test_dataloader
from src.data.split import create_or_load_split_manifest
from src.utils.paths import OUTPUTS_DIR, resolve_project_path


def _load_best_model(
    ckpt_path: Path, num_classes: int, device: torch.device
) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def save_evaluation_artifacts(
    run_path: Path,
    class_names: List[str],
    all_paths: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    cls_report: Dict[str, Any],
    cm: np.ndarray,
    metrics: Dict[str, Any],
) -> None:
    """Save the 5 standard test evaluation artifacts into a run directory."""
    true_labels = [class_names[i] for i in y_true]
    pred_labels = [class_names[i] for i in y_pred]

    pd.DataFrame(
        {
            "image_path": all_paths,
            "true_label": true_labels,
            "true_idx": y_true,
            "pred_label": pred_labels,
            "pred_idx": y_pred,
            "correct": (y_true == y_pred).astype(int),
        }
    ).to_csv(run_path / "test_predictions.csv", index=False)

    prob_data: Dict[str, Any] = {
        "image_path": all_paths,
        "true_label": true_labels,
        "pred_label": pred_labels,
    }
    for idx, cls_name in enumerate(class_names):
        prob_data[f"prob_{cls_name}"] = y_probs[:, idx]
    pd.DataFrame(prob_data).to_csv(run_path / "test_probabilities.csv", index=False)

    (run_path / "classification_report.json").write_text(
        json.dumps(cls_report, indent=2), encoding="utf-8"
    )
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.index.name = "true_label"
    cm_df.to_csv(run_path / "confusion_matrix.csv")

    (run_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


def evaluate_run(
    run_dir: Path | str,
    cfg: Dict[str, Any],
    device: Optional[torch.device | str] = None,
    manifest_df: Optional[pd.DataFrame] = None,
    test_loader: Optional[DataLoader] = None,
) -> Dict[str, Any]:
    """Evaluate a run's best_checkpoint.pth once on the isolated test split."""
    run_path = Path(run_dir)
    ckpt_path = run_path / "best_checkpoint.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    class_names: List[str] = list(cfg["dataset"]["class_names"])
    num_classes = len(class_names)
    labels_order = list(range(num_classes))

    model, ckpt = _load_best_model(ckpt_path, num_classes, target_device)
    loader = (
        test_loader
        if test_loader is not None
        else build_test_dataloader(cfg, manifest_df=manifest_df, return_path=True)
    )

    all_paths: List[str] = []
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    t0 = time.perf_counter()

    with torch.no_grad():
        for images, targets, paths in loader:
            logits = model(images.to(target_device, non_blocking=True))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_paths.extend(paths)
            all_targets.extend(targets.tolist())
            all_preds.extend(np.argmax(probs, axis=1).tolist())
            all_probs.append(probs)

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    infer_sec = time.perf_counter() - t0

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_probs = np.concatenate(all_probs, axis=0)
    n_samples = len(y_true)

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average="macro", zero_division=0
    )
    cls_report = classification_report(
        y_true, y_pred, labels=labels_order, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_order)

    macro_auc_ovr: Optional[float] = None
    macro_auc_note: Optional[str] = None
    if len(np.unique(y_true)) == num_classes:
        try:
            macro_auc_ovr = float(
                roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
            )
        except ValueError as exc:
            macro_auc_note = f"Macro-AUC unavailable: {exc}"
    else:
        missing = sorted(set(labels_order) - set(np.unique(y_true).tolist()))
        macro_auc_note = f"Macro-AUC unavailable because classes {missing} are absent in y_true."

    metrics: Dict[str, Any] = {
        "run_id": ckpt.get("run_id", run_path.name),
        "pretrained_source": ckpt.get("pretrained_source"),
        "strategy": ckpt.get("strategy"),
        "seed": ckpt.get("seed"),
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_macro_f1": ckpt.get("best_val_macro_f1"),
        "n_test_samples": n_samples,
        "test_accuracy": acc,
        "test_macro_precision": float(macro_p),
        "test_macro_recall": float(macro_r),
        "test_macro_f1": float(macro_f1),
        "test_macro_auc_ovr": macro_auc_ovr,
        "macro_auc_note": macro_auc_note,
        "per_class_f1": {c: float(cls_report[c]["f1-score"]) for c in class_names},
        "inference_time_sec": round(infer_sec, 4),
        "ms_per_image": round(1000.0 * infer_sec / max(1, n_samples), 4),
        "device": str(target_device),
    }
    save_evaluation_artifacts(
        run_path, class_names, all_paths, y_true, y_pred, y_probs, cls_report, cm, metrics
    )
    return metrics


def evaluate_all_runs(
    cfg: Dict[str, Any],
    output_dir: Optional[Path | str] = None,
    device: Optional[torch.device | str] = None,
    overwrite: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluate all runs under <output_dir>/runs using a single shared test loader."""
    base_dir = resolve_project_path(
        output_dir or cfg.get("outputs", {}).get("base_dir"), default=OUTPUTS_DIR
    )
    runs_root = base_dir / "runs"
    if not runs_root.is_dir():
        return []

    ckpts = sorted(runs_root.rglob("best_checkpoint.pth"))
    if not ckpts:
        return []

    results: List[Dict[str, Any]] = []
    shared_loader: Optional[DataLoader] = None

    for ckpt_path in ckpts:
        run_dir = ckpt_path.parent
        metrics_path = run_dir / "metrics.json"
        if metrics_path.is_file() and not overwrite:
            results.append(json.loads(metrics_path.read_text(encoding="utf-8")))
            continue
        if shared_loader is None:
            manifest_df = create_or_load_split_manifest(cfg)
            shared_loader = build_test_dataloader(cfg, manifest_df=manifest_df, return_path=True)
        results.append(evaluate_run(run_dir, cfg, device=device, test_loader=shared_loader))

    return results
