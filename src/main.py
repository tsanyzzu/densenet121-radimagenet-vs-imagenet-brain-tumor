from __future__ import annotations

import os

# Must be set before CUDA/cuBLAS context initialization for deterministic behavior
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from typing import List, Optional

from src.analyze import run_full_analysis
from src.evaluate import evaluate_all_runs, evaluate_run
from src.training.trainer import run_single_experiment
from src.utils.config import generate_experiment_grid, load_full_config


def _add_common_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--configs-dir", default=None, help="Optional path to configs directory.")
    parser.add_argument("--output-dir", default=None, help="Base output directory (e.g. Drive path on Colab).")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pth if available.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if summary.json is COMPLETED.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max_epochs (for smoke tests).")
    parser.add_argument("--subset-size", type=int, default=None, help="Stratified subset size (for smoke tests).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="DenseNet121 ImageNet vs RadImageNet experiment runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run a single training configuration.")
    p_train.add_argument("--pretrained", required=True, choices=["imagenet", "radimagenet"])
    p_train.add_argument("--strategy", required=True, choices=["partial_1block", "partial_2block", "full_finetuning"])
    p_train.add_argument("--seed", required=True, type=int)
    _add_common_train_args(p_train)

    p_grid = sub.add_parser("train-grid", help="Run a filtered subset or all 30 factorial runs.")
    p_grid.add_argument("--all", action="store_true", help="Run all 30 factorial combinations.")
    p_grid.add_argument("--pretrained", choices=["imagenet", "radimagenet"], default=None)
    p_grid.add_argument("--strategy", choices=["partial_1block", "partial_2block", "full_finetuning"], default=None)
    p_grid.add_argument("--seeds", type=int, nargs="+", default=None)
    _add_common_train_args(p_grid)

    p_eval = sub.add_parser("evaluate", help="Evaluate best_checkpoint.pth on the isolated test split.")
    p_eval.add_argument("--run-dir", default=None, help="Evaluate a single run directory (default: all runs).")
    p_eval.add_argument("--configs-dir", default=None, help="Optional path to configs directory.")
    p_eval.add_argument("--output-dir", default=None, help="Base output directory containing runs/.")
    p_eval.add_argument("--overwrite", action="store_true", help="Recompute test metrics even if metrics.json exists.")

    p_analyze = sub.add_parser("analyze", help="Aggregate all completed runs, run paired stats, and generate plots.")
    p_analyze.add_argument("--configs-dir", default=None, help="Optional path to configs directory.")
    p_analyze.add_argument("--output-dir", default=None, help="Base output directory containing runs/.")

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_full_config(args.configs_dir)

    if args.command == "train":
        run_single_experiment(
            pretrained_source=args.pretrained,
            strategy=args.strategy,
            seed=args.seed,
            cfg=cfg,
            output_dir=args.output_dir,
            resume=args.resume,
            overwrite=args.overwrite,
            max_epochs_override=args.max_epochs,
            subset_size=args.subset_size,
        )
        return

    if args.command == "train-grid":
        if not args.all and args.pretrained is None and args.strategy is None and args.seeds is None:
            raise SystemExit("Specify --all or at least one filter (--pretrained, --strategy, --seeds).")

        grid = generate_experiment_grid(cfg)
        selected = [
            spec
            for spec in grid
            if (args.pretrained is None or spec["pretrained_source"] == args.pretrained)
            and (args.strategy is None or spec["strategy"] == args.strategy)
            and (args.seeds is None or spec["seed"] in args.seeds)
        ]

        for spec in selected:
            run_single_experiment(
                pretrained_source=spec["pretrained_source"],
                strategy=spec["strategy"],
                seed=spec["seed"],
                cfg=cfg,
                output_dir=args.output_dir,
                resume=args.resume,
                overwrite=args.overwrite,
                max_epochs_override=args.max_epochs,
                subset_size=args.subset_size,
            )
        return

    if args.command == "evaluate":
        if args.run_dir:
            evaluate_run(args.run_dir, cfg)
        else:
            evaluate_all_runs(cfg, output_dir=args.output_dir, overwrite=args.overwrite)
        return

    if args.command == "analyze":
        run_full_analysis(cfg, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
