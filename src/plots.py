from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

STRAT_LABELS = {
    "partial_1block": "Partial (1 Block)",
    "partial_2block": "Partial (2 Blocks)",
    "full_finetuning": "Full Fine-Tuning",
}
SRC_LABELS = {"imagenet": "ImageNet", "radimagenet": "RadImageNet"}
SRC_COLORS = {"imagenet": "#1f77b4", "radimagenet": "#d95f02"}
METRIC_LABELS = {
    "test_accuracy": "Test Accuracy",
    "test_macro_f1": "Test Macro-F1",
    "test_macro_auc_ovr": "Test Macro-AUC (OvR)",
}


def _src_color(src: str, idx: int) -> str:
    return SRC_COLORS.get(src, f"C{idx}")


def _set_epoch_axes(axes: Sequence[Any], strategies: List[str], max_epoch: int) -> None:
    """Format shared X limits and concise ticks across strategy panels."""
    x_lo, x_hi = (0.5, 1.5) if max_epoch <= 1 else (1, max_epoch)
    if max_epoch >= 20:
        ticks = [1] + list(range(10, max_epoch + 1, 10))
    elif max_epoch > 1:
        ticks = list(range(1, max_epoch + 1))
    else:
        ticks = [1]

    for ax, strat in zip(axes, strategies):
        ax.set_title(STRAT_LABELS.get(strat, strat), pad=8, fontweight="semibold")
        ax.set_xlabel("Epoch")
        ax.set_xlim(x_lo, x_hi)
        ax.set_xticks(ticks)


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
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    strategies = list(cfg["factors"]["strategies"])
    sources = list(cfg["factors"]["pretrained_sources"])
    class_names = list(cfg["dataset"]["class_names"])

    rc_style = {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }

    with plt.rc_context(rc_style):
        # 1. Validation Macro-F1 curves (unified axes + visible +/- 1 SD band)
        if not curves_df.empty and "val_macro_f1_mean" in curves_df.columns:
            fig, axes = plt.subplots(
                1, len(strategies), figsize=(4.5 * len(strategies), 4.1),
                sharex=True, sharey=True,
            )
            axes = np.atleast_1d(axes)
            max_epoch = int(curves_df["epoch"].max())
            y_min_obs = 1.0
            for ax, strat in zip(axes, strategies):
                for s_idx, src in enumerate(sources):
                    sub = curves_df[
                        (curves_df["strategy"] == strat)
                        & (curves_df["pretrained_source"] == src)
                    ].sort_values("epoch")
                    if sub.empty:
                        continue
                    ep = sub["epoch"].to_numpy()
                    mu = sub["val_macro_f1_mean"].to_numpy(dtype=float)
                    sd = sub["val_macro_f1_std"].to_numpy(dtype=float)
                    lo = np.clip(mu - sd, 0.0, 1.0)
                    hi = np.clip(mu + sd, 0.0, 1.0)
                    y_min_obs = min(y_min_obs, float(lo.min()))
                    color = _src_color(src, s_idx)
                    ax.plot(ep, mu, color=color, lw=1.8, zorder=3)
                    ax.fill_between(ep, lo, hi, color=color, alpha=0.28, edgecolor="none", zorder=2)
                ax.grid(True, linestyle="--", alpha=0.35)

            _set_epoch_axes(axes, strategies, max_epoch)
            y_lo = max(0.0, float(np.floor(y_min_obs * 10.0) / 10.0))
            if y_lo >= 1.0:
                y_lo = 0.0
            axes[0].set_ylim(y_lo, 1.02)
            axes[0].set_ylabel("Validation Macro-F1")

            legend_handles = []
            for s_idx, src in enumerate(sources):
                c = _src_color(src, s_idx)
                lbl = SRC_LABELS.get(src, src)
                legend_handles.extend([
                    Line2D([0], [0], color=c, lw=2.0, label=f"{lbl} (mean)"),
                    Patch(facecolor=c, alpha=0.28, label=f"{lbl} (± 1 SD)"),
                ])
            fig.legend(
                handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                ncol=len(legend_handles), frameon=False, fontsize=9.5,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.91])
            p = figures_dir / "validation_macro_f1_curves.png"
            fig.savefig(p, dpi=300, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)

        # 2. Train & Validation Loss curves (unified log-scale axes)
        if not curves_df.empty and {"train_loss_mean", "val_loss_mean"}.issubset(curves_df.columns):
            fig, axes = plt.subplots(
                1, len(strategies), figsize=(4.5 * len(strategies), 4.1),
                sharex=True, sharey=True,
            )
            axes = np.atleast_1d(axes)
            max_epoch = int(curves_df["epoch"].max())
            for ax, strat in zip(axes, strategies):
                for s_idx, src in enumerate(sources):
                    sub = curves_df[
                        (curves_df["strategy"] == strat)
                        & (curves_df["pretrained_source"] == src)
                    ].sort_values("epoch")
                    if sub.empty:
                        continue
                    ep = sub["epoch"].to_numpy()
                    c = _src_color(src, s_idx)
                    tr_l = np.clip(sub["train_loss_mean"].to_numpy(dtype=float), 1e-8, None)
                    va_l = np.clip(sub["val_loss_mean"].to_numpy(dtype=float), 1e-8, None)
                    ax.plot(ep, tr_l, color=c, linestyle="--", lw=1.4, alpha=0.85)
                    ax.plot(ep, va_l, color=c, linestyle="-", lw=1.8)
                ax.set_yscale("log")
                ax.grid(True, which="major", linestyle="--", alpha=0.35)
                ax.grid(True, which="minor", linestyle=":", alpha=0.18)

            _set_epoch_axes(axes, strategies, max_epoch)
            axes[0].set_ylabel("Cross-Entropy Loss (log scale)")

            legend_handles = []
            for s_idx, src in enumerate(sources):
                c = _src_color(src, s_idx)
                lbl = SRC_LABELS.get(src, src)
                legend_handles.extend([
                    Line2D([0], [0], color=c, lw=1.5, ls="--", label=f"{lbl} train"),
                    Line2D([0], [0], color=c, lw=1.9, ls="-", label=f"{lbl} val"),
                ])
            fig.legend(
                handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                ncol=len(legend_handles), frameon=False, fontsize=9.5,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.91])
            p = figures_dir / "train_validation_loss_curves.png"
            fig.savefig(p, dpi=300, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)

        # 3. Performance comparison (mean +/- 1 SD point-errorbar + individual seeds)
        plot_metrics = [
            m
            for m in ["test_accuracy", "test_macro_f1", "test_macro_auc_ovr"]
            if m in per_run_df.columns and per_run_df[m].notna().any()
        ]
        if not per_run_df.empty and plot_metrics:
            fig, axes = plt.subplots(
                1, len(plot_metrics), figsize=(4.5 * len(plot_metrics), 4.4), sharey=True
            )
            axes = np.atleast_1d(axes)
            x_pos = np.arange(len(strategies))
            offsets = np.linspace(-0.16, 0.16, len(sources)) if len(sources) > 1 else [0.0]

            global_low = 1.0
            for metric in plot_metrics:
                for src in sources:
                    for strat in strategies:
                        vals = per_run_df.loc[
                            (per_run_df["pretrained_source"] == src) & (per_run_df["strategy"] == strat),
                            metric,
                        ].dropna().to_numpy(dtype=float)
                        if vals.size == 0:
                            continue
                        sd_v = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                        global_low = min(global_low, float(vals.min()), float(vals.mean()) - sd_v)
            y_lo = max(0.0, float(np.floor((global_low - 0.02) * 20.0) / 20.0))

            for ax, metric in zip(axes, plot_metrics):
                for s_idx, src in enumerate(sources):
                    color = _src_color(src, s_idx)
                    off = float(offsets[s_idx])
                    xs, means, stds, mins, maxs = [], [], [], [], []
                    for st_idx, strat in enumerate(strategies):
                        vals = per_run_df.loc[
                            (per_run_df["pretrained_source"] == src) & (per_run_df["strategy"] == strat),
                            metric,
                        ].dropna().to_numpy(dtype=float)
                        if vals.size == 0:
                            continue
                        mean_v = float(vals.mean())
                        std_v = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                        xs.append(st_idx + off)
                        means.append(mean_v)
                        stds.append(std_v)
                        mins.append(float(vals.min()))
                        maxs.append(float(vals.max()))

                        jitter = np.linspace(-0.045, 0.045, vals.size) if vals.size > 1 else np.array([0.0])
                        ax.scatter(
                            np.full(vals.size, st_idx + off) + jitter,
                            vals, color=color, alpha=0.45, s=22, edgecolors="none", zorder=2,
                        )
                    if xs:
                        ax.errorbar(
                            xs, means, yerr=stds, fmt="o", color=color, ecolor=color,
                            markersize=6.5, markeredgecolor="white", markeredgewidth=0.9,
                            elinewidth=1.6, capsize=3.5, capthick=1.3, zorder=4,
                        )
                        place_above = (s_idx == 0)
                        for xi, m_val, s_val, lo_v, hi_v in zip(xs, means, stds, mins, maxs):
                            if place_above:
                                y_txt = min(max(m_val + s_val, hi_v) + 0.010, 1.022)
                                va = "bottom"
                            else:
                                y_txt = max(min(m_val - s_val, lo_v) - 0.010, y_lo + 0.005)
                                va = "top"
                            ax.text(
                                xi, y_txt, f"{m_val:.3f}", ha="center", va=va,
                                fontsize=8.2, color=color, fontweight="semibold",
                            )

                ax.set_title(METRIC_LABELS.get(metric, metric), pad=10, fontweight="semibold")
                ax.set_xticks(x_pos)
                ax.set_xticklabels([STRAT_LABELS.get(s, s) for s in strategies])
                ax.set_xlim(-0.5, len(strategies) - 0.5)
                ax.set_ylim(y_lo, 1.035)
                ax.grid(axis="y", linestyle="--", alpha=0.35)

            axes[0].set_ylabel("Score")
            max_n = int(per_run_df.groupby(["pretrained_source", "strategy"]).size().max())
            legend_handles = [
                Line2D(
                    [0], [0], marker="o", color=_src_color(src, s_idx),
                    markeredgecolor="white", markersize=7, lw=1.6,
                    label=f"{SRC_LABELS.get(src, src)} (mean ± 1 SD)",
                )
                for s_idx, src in enumerate(sources)
            ] + [
                Line2D(
                    [0], [0], marker="o", color="#555555", linestyle="None",
                    alpha=0.55, markersize=5, label=f"Individual seed (n = {max_n})",
                )
            ]
            fig.legend(
                handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                ncol=len(legend_handles), frameon=False, fontsize=9.5,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            p = figures_dir / "performance_comparison.png"
            fig.savefig(p, dpi=300, bbox_inches="tight")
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