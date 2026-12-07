from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize


def generate_figures(
    per_run_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    run_dirs_by_group: Dict[Tuple[str, str], List[Path]],
    cfg: Dict[str, Any],
    figures_dir: Path,
) -> List[Path]:
    """Generate up to 5 publication figures from saved experiment artifacts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    strategies = list(cfg["factors"]["strategies"])
    sources = list(cfg["factors"]["pretrained_sources"])
    class_names = list(cfg["dataset"]["class_names"])

    # 1. Validation Macro-F1 curves
    if not curves_df.empty and "val_macro_f1_mean" in curves_df.columns:
        fig, axes = plt.subplots(
            1, len(strategies), figsize=(5 * len(strategies), 4), sharey=True
        )
        axes = np.atleast_1d(axes)
        for ax, strat in zip(axes, strategies):
            for src in sources:
                sub = curves_df[
                    (curves_df["strategy"] == strat)
                    & (curves_df["pretrained_source"] == src)
                ]
                if sub.empty:
                    continue
                ax.plot(sub["epoch"], sub["val_macro_f1_mean"], label=src)
                ax.fill_between(
                    sub["epoch"],
                    sub["val_macro_f1_mean"] - sub["val_macro_f1_std"],
                    sub["val_macro_f1_mean"] + sub["val_macro_f1_std"],
                    alpha=0.2,
                )
            ax.set_title(strat)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        axes[0].set_ylabel("Validation Macro-F1")
        fig.tight_layout()
        p = figures_dir / "validation_macro_f1_curves.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        saved.append(p)

    # 2. Train & Validation Loss curves
    if not curves_df.empty and {"train_loss_mean", "val_loss_mean"}.issubset(curves_df.columns):
        fig, axes = plt.subplots(
            1, len(strategies), figsize=(5 * len(strategies), 4), sharey=True
        )
        axes = np.atleast_1d(axes)
        for ax, strat in zip(axes, strategies):
            for src in sources:
                sub = curves_df[
                    (curves_df["strategy"] == strat)
                    & (curves_df["pretrained_source"] == src)
                ]
                if sub.empty:
                    continue
                ax.plot(sub["epoch"], sub["train_loss_mean"], linestyle="--", label=f"{src} train")
                ax.plot(sub["epoch"], sub["val_loss_mean"], label=f"{src} val")
            ax.set_title(strat)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        axes[0].set_ylabel("Cross-Entropy Loss")
        fig.tight_layout()
        p = figures_dir / "train_validation_loss_curves.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        saved.append(p)

    # 3. Performance comparison (Accuracy, Macro-F1, Macro-AUC)
    plot_metrics = [
        m
        for m in ["test_accuracy", "test_macro_f1", "test_macro_auc_ovr"]
        if m in per_run_df.columns and per_run_df[m].notna().any()
    ]
    if not per_run_df.empty and plot_metrics:
        fig, axes = plt.subplots(1, len(plot_metrics), figsize=(5 * len(plot_metrics), 4))
        axes = np.atleast_1d(axes)
        for ax, metric in zip(axes, plot_metrics):
            sns.barplot(
                data=per_run_df, x="strategy", y=metric, hue="pretrained_source",
                order=strategies, hue_order=sources, errorbar="sd", ax=ax,
            )
            sns.stripplot(
                data=per_run_df, x="strategy", y=metric, hue="pretrained_source",
                order=strategies, hue_order=sources, dodge=True,
                palette=["black"] * len(sources), size=4, legend=False, ax=ax,
            )
            ax.set_title(metric)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        p = figures_dir / "performance_comparison.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        saved.append(p)

    # 4. Confusion matrices (2 x 3 grid aggregated across seeds)
    has_cm = any(
        (d / "confusion_matrix.csv").is_file()
        for dirs in run_dirs_by_group.values()
        for d in dirs
    )
    if has_cm:
        fig, axes = plt.subplots(
            len(sources), len(strategies),
            figsize=(4.5 * len(strategies), 4 * len(sources)),
        )
        axes = np.atleast_2d(axes)
        for r, src in enumerate(sources):
            for c, strat in enumerate(strategies):
                ax = axes[r, c]
                cm_sum = np.zeros((len(class_names), len(class_names)), dtype=int)
                count = 0
                for d in run_dirs_by_group.get((src, strat), []):
                    cm_file = d / "confusion_matrix.csv"
                    if cm_file.is_file():
                        cm_sum += pd.read_csv(cm_file, index_col=0).to_numpy(dtype=int)
                        count += 1
                if count > 0:
                    sns.heatmap(
                        cm_sum, annot=True, fmt="d", cmap="Blues",
                        xticklabels=class_names, yticklabels=class_names,
                        cbar=False, ax=ax,
                    )
                ax.set_title(f"{src} | {strat} (n={count})")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
        fig.tight_layout()
        p = figures_dir / "confusion_matrices.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        saved.append(p)

    # 5. Macro-averaged OvR ROC curves (legend AUC synced from per_run_df)
    has_probs = any(
        (d / "test_probabilities.csv").is_file()
        for dirs in run_dirs_by_group.values()
        for d in dirs
    )
    if has_probs:
        fig, axes = plt.subplots(
            1, len(strategies), figsize=(5 * len(strategies), 4), sharey=True
        )
        axes = np.atleast_1d(axes)
        fpr_grid = np.linspace(0.0, 1.0, 200)
        label_map = {c: i for i, c in enumerate(class_names)}

        for ax, strat in zip(axes, strategies):
            for src in sources:
                tprs = []
                for d in run_dirs_by_group.get((src, strat), []):
                    pf = d / "test_probabilities.csv"
                    if not pf.is_file():
                        continue
                    pdf = pd.read_csv(pf)
                    y_true = pdf["true_label"].map(label_map).to_numpy()
                    if len(np.unique(y_true)) < len(class_names):
                        continue
                    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
                    probs = pdf[[f"prob_{c}" for c in class_names]].to_numpy()
                    mean_tpr = np.zeros_like(fpr_grid)
                    for ci in range(len(class_names)):
                        fpr, tpr, _ = roc_curve(y_bin[:, ci], probs[:, ci])
                        mean_tpr += np.interp(fpr_grid, fpr, tpr)
                    tprs.append(mean_tpr / len(class_names))
                if tprs:
                    mean_curve = np.mean(tprs, axis=0)
                    exact_auc = np.nan
                    if "test_macro_auc_ovr" in per_run_df.columns:
                        vals = per_run_df.loc[
                            (per_run_df["strategy"] == strat)
                            & (per_run_df["pretrained_source"] == src),
                            "test_macro_auc_ovr",
                        ].dropna()
                        if not vals.empty:
                            exact_auc = float(vals.mean())
                    auc_val = exact_auc if not np.isnan(exact_auc) else float(auc(fpr_grid, mean_curve))
                    ax.plot(fpr_grid, mean_curve, label=f"{src} (AUC={auc_val:.4f})")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
            ax.set_title(strat)
            ax.set_xlabel("False Positive Rate")
            ax.grid(True, alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        axes[0].set_ylabel("True Positive Rate")
        fig.tight_layout()
        p = figures_dir / "roc_curves.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        saved.append(p)

    return saved
