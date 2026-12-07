from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.plots import generate_figures
from src.utils.paths import OUTPUTS_DIR, resolve_project_path

TEST_METRICS = [
    "test_accuracy",
    "test_macro_precision",
    "test_macro_recall",
    "test_macro_f1",
    "test_macro_auc_ovr",
]

CONVERGENCE_METRICS = [
    "best_epoch",
    "epochs_trained",
    "best_val_macro_f1",
    "best_val_loss",
    "min_val_loss",
    "mean_epoch_time_sec",
    "total_training_time_sec",
    "peak_gpu_memory_mb",
]

CURVE_METRICS = [
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "train_macro_f1",
    "val_macro_f1",
]

STATS_NOTE = "Interpret cautiously at n<=5 paired seeds; inspect effect size and std."


def aggregate_learning_curves(
    histories_by_group: Dict[Tuple[str, str], List[pd.DataFrame]],
) -> pd.DataFrame:
    """Aggregate epoch curves across active runs only (no zero-padding)."""
    frames: List[pd.DataFrame] = []
    for (source, strategy), dfs in sorted(histories_by_group.items()):
        if not dfs:
            continue
        combined = pd.concat(dfs, ignore_index=True)
        present = [c for c in CURVE_METRICS if c in combined.columns]
        grouped = combined.groupby("epoch", sort=True)

        agg_df = pd.DataFrame(
            {
                "pretrained_source": source,
                "strategy": strategy,
                "epoch": grouped.size().index.astype(int),
                "n_active_runs": grouped.size().to_numpy(dtype=int),
            }
        )
        for col in present:
            agg_df[f"{col}_mean"] = grouped[col].mean().to_numpy(dtype=float)
            agg_df[f"{col}_std"] = (
                grouped[col].std(ddof=1).fillna(0.0).to_numpy(dtype=float)
            )
        frames.append(agg_df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collect_runs(
    cfg: Dict[str, Any],
    output_dir: Optional[Path | str] = None,
) -> Tuple[
    pd.DataFrame,
    Dict[Tuple[str, str], List[pd.DataFrame]],
    Dict[Tuple[str, str], List[Path]],
]:
    """Collect per-run convergence, test metrics, histories, and run dirs."""
    base_dir = resolve_project_path(
        output_dir or cfg.get("outputs", {}).get("base_dir"), default=OUTPUTS_DIR
    )
    runs_root = base_dir / "runs"
    target_threshold = cfg.get("convergence", {}).get("target_val_macro_f1_threshold")
    class_names: List[str] = list(cfg["dataset"]["class_names"])

    records: List[Dict[str, Any]] = []
    histories_by_group: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    run_dirs_by_group: Dict[Tuple[str, str], List[Path]] = {}

    if not runs_root.is_dir():
        return pd.DataFrame(), histories_by_group, run_dirs_by_group

    for summary_path in sorted(runs_root.rglob("summary.json")):
        run_dir = summary_path.parent
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "COMPLETED":
            continue

        source = str(summary["pretrained_source"])
        strategy = str(summary["strategy"])
        key = (source, strategy)

        hist_path = run_dir / "history.csv"
        hist_df = pd.read_csv(hist_path) if hist_path.is_file() else pd.DataFrame()
        if not hist_df.empty:
            histories_by_group.setdefault(key, []).append(hist_df)
        run_dirs_by_group.setdefault(key, []).append(run_dir)

        best_epoch = int(summary["best_epoch"])
        best_val_loss = min_val_loss = mean_epoch_time = epoch_to_target = None

        if not hist_df.empty:
            best_rows = hist_df.loc[hist_df["epoch"] == best_epoch, "val_loss"]
            if not best_rows.empty:
                best_val_loss = float(best_rows.iloc[0])
            min_val_loss = float(hist_df["val_loss"].min())
            mean_epoch_time = float(hist_df["epoch_duration_sec"].mean())
            if target_threshold is not None:
                reached = hist_df.loc[
                    hist_df["val_macro_f1"] >= float(target_threshold), "epoch"
                ]
                epoch_to_target = int(reached.iloc[0]) if not reached.empty else None

        rec: Dict[str, Any] = {
            "run_id": summary["run_id"],
            "pretrained_source": source,
            "strategy": strategy,
            "seed": int(summary["seed"]),
            "trainable_parameters": int(summary["trainable_parameters"]),
            "best_epoch": best_epoch,
            "epochs_trained": int(summary["epochs_trained"]),
            "stopped_early": bool(summary["stopped_early"]),
            "best_val_macro_f1": float(summary["best_val_macro_f1"]),
            "best_val_loss": best_val_loss,
            "min_val_loss": min_val_loss,
            "mean_epoch_time_sec": mean_epoch_time,
            "total_training_time_sec": float(summary["total_duration_sec"]),
            "peak_gpu_memory_mb": float(summary.get("peak_gpu_memory_mb", 0.0)),
        }
        if target_threshold is not None:
            rec["epoch_to_target"] = epoch_to_target

        metrics_path = run_dir / "metrics.json"
        if metrics_path.is_file():
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            for col in TEST_METRICS:
                rec[col] = m.get(col)
            rec["inference_time_sec"] = m.get("inference_time_sec")
            rec["ms_per_image"] = m.get("ms_per_image")
            per_class_f1 = m.get("per_class_f1", {})
            for cls in class_names:
                rec[f"test_f1_{cls}"] = per_class_f1.get(cls)

        records.append(rec)

    per_run_df = pd.DataFrame(records)
    if not per_run_df.empty:
        per_run_df = per_run_df.sort_values(
            ["pretrained_source", "strategy", "seed"]
        ).reset_index(drop=True)
    return per_run_df, histories_by_group, run_dirs_by_group


def summarize_metrics(
    per_run_df: pd.DataFrame,
    metric_cols: List[str],
    include_quantiles: bool = False,
) -> pd.DataFrame:
    """Group per-run results by (pretrained_source, strategy) into mean/std."""
    if per_run_df.empty:
        return pd.DataFrame()

    present = [c for c in metric_cols if c in per_run_df.columns]
    rows: List[Dict[str, Any]] = []
    for (source, strategy), grp in per_run_df.groupby(
        ["pretrained_source", "strategy"], sort=True
    ):
        row: Dict[str, Any] = {
            "pretrained_source": source,
            "strategy": strategy,
            "n_runs": int(len(grp)),
        }
        for col in present:
            vals = grp[col].dropna()
            if vals.empty:
                continue
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            if include_quantiles:
                row[f"{col}_median"] = float(vals.median())
                row[f"{col}_min"] = float(vals.min())
                row[f"{col}_max"] = float(vals.max())
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_wilcoxon(diffs: np.ndarray) -> Optional[float]:
    if len(diffs) < 2 or np.allclose(diffs, 0.0):
        return None
    try:
        _, p_val = stats.wilcoxon(diffs, zero_method="wilcox")
        return None if np.isnan(p_val) else float(p_val)
    except ValueError:
        return None


def _paired_diff_row(
    comparison_type: str,
    scope: str,
    group_a: str,
    group_b: str,
    metric: str,
    paired: pd.DataFrame,
    friedman_p: Optional[float] = None,
) -> Dict[str, Any]:
    diffs = (paired[group_b] - paired[group_a]).to_numpy(dtype=float)
    return {
        "comparison_type": comparison_type,
        "scope": scope,
        "group_a": group_a,
        "group_b": group_b,
        "metric": metric,
        "n_pairs": int(len(diffs)),
        "mean_a": float(paired[group_a].mean()),
        "mean_b": float(paired[group_b].mean()),
        "mean_diff_b_minus_a": float(diffs.mean()),
        "std_diff": float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0,
        "n_b_greater_a": int(np.sum(diffs > 0)),
        "wilcoxon_p": _safe_wilcoxon(diffs),
        "friedman_p": friedman_p,
        "note": STATS_NOTE,
    }


def compute_paired_comparisons(
    per_run_df: pd.DataFrame,
    cfg: Optional[Dict[str, Any]] = None,
    metrics: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute paired-by-seed Wilcoxon & Friedman comparisons across factors."""
    if per_run_df.empty:
        return pd.DataFrame()

    default_metrics = ["test_macro_f1", "test_accuracy", "test_macro_auc_ovr", "best_epoch"]
    target_metrics = [m for m in (metrics or default_metrics) if m in per_run_df.columns]

    factors = (cfg or {}).get("factors", {})
    sources = list(factors.get("pretrained_sources") or sorted(per_run_df["pretrained_source"].unique()))
    strategies = list(factors.get("strategies") or sorted(per_run_df["strategy"].unique()))
    rows: List[Dict[str, Any]] = []

    # Comparison A: Pretrained sources within each strategy (paired by seed)
    for strategy, grp in per_run_df.groupby("strategy", sort=True):
        for metric in target_metrics:
            piv = grp.pivot(index="seed", columns="pretrained_source", values=metric)
            for src_a, src_b in itertools.combinations(sources, 2):
                if not {src_a, src_b}.issubset(piv.columns):
                    continue
                paired = piv[[src_a, src_b]].dropna()
                if not paired.empty:
                    rows.append(
                        _paired_diff_row(
                            "pretrained_within_strategy", strategy, src_a, src_b, metric, paired
                        )
                    )

    # Comparison B: Strategies within each pretrained source (Friedman + Wilcoxon)
    for source, grp in per_run_df.groupby("pretrained_source", sort=True):
        for metric in target_metrics:
            piv = grp.pivot(index="seed", columns="strategy", values=metric)
            friedman_p: Optional[float] = None
            if len(strategies) >= 3 and set(strategies).issubset(piv.columns):
                complete = piv[strategies].dropna()
                if len(complete) >= 2 and not (complete.nunique(axis=1) <= 1).all():
                    try:
                        _, p_val = stats.friedmanchisquare(
                            *(complete[s] for s in strategies)
                        )
                        friedman_p = None if np.isnan(p_val) else float(p_val)
                    except ValueError:
                        friedman_p = None

            for strat_a, strat_b in itertools.combinations(strategies, 2):
                if not {strat_a, strat_b}.issubset(piv.columns):
                    continue
                paired = piv[[strat_a, strat_b]].dropna()
                if not paired.empty:
                    rows.append(
                        _paired_diff_row(
                            "strategy_within_pretrained",
                            source, strat_a, strat_b, metric, paired, friedman_p=friedman_p,
                        )
                    )

    return pd.DataFrame(rows)


def run_full_analysis(
    cfg: Dict[str, Any],
    output_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run full aggregation, convergence summary, paired stats, and plotting."""
    base_dir = resolve_project_path(
        output_dir or cfg.get("outputs", {}).get("base_dir"), default=OUTPUTS_DIR
    )
    summaries_dir = base_dir / "summaries"
    figures_dir = base_dir / "figures"
    summaries_dir.mkdir(parents=True, exist_ok=True)

    per_run_df, histories_by_group, run_dirs_by_group = collect_runs(cfg, output_dir=base_dir)
    if per_run_df.empty:
        return {"n_runs": 0, "summaries": [], "figures": []}

    curves_df = aggregate_learning_curves(histories_by_group)
    perf_df = summarize_metrics(per_run_df, TEST_METRICS, include_quantiles=True)
    conv_df = summarize_metrics(per_run_df, CONVERGENCE_METRICS, include_quantiles=False)
    paired_df = compute_paired_comparisons(per_run_df, cfg=cfg)

    summary_files = {
        "per_run_results.csv": per_run_df,
        "performance_summary.csv": perf_df,
        "convergence_summary.csv": conv_df,
        "paired_seed_comparison.csv": paired_df,
        "learning_curves_aggregated.csv": curves_df,
    }
    saved_summaries: List[str] = []
    for fname, df in summary_files.items():
        path = summaries_dir / fname
        df.to_csv(path, index=False)
        saved_summaries.append(str(path))

    saved_figures = generate_figures(per_run_df, curves_df, run_dirs_by_group, cfg, figures_dir)
    return {
        "n_runs": int(len(per_run_df)),
        "summaries": saved_summaries,
        "figures": [str(p) for p in saved_figures],
    }
