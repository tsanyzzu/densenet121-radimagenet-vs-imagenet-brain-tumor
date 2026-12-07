from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.split import create_or_load_split_manifest
from src.training.reproducibility import get_torch_generator, seed_worker
from src.utils.paths import PROJECT_ROOT


def build_transforms(cfg: Dict[str, Any], is_train: bool = False) -> transforms.Compose:
    """Build identical preprocessing transforms (256 resize -> 224 center crop -> normalize)."""
    ds_cfg = cfg["dataset"]
    prep = ds_cfg["preprocessing"]
    aug = ds_cfg.get("augmentation", {})

    ops: list[Callable] = [
        transforms.Resize(int(prep["resize_size"])),
        transforms.CenterCrop(tuple(int(x) for x in prep["input_size"])),
    ]

    if is_train and aug.get("enabled", False):
        flip_p = float(aug.get("random_horizontal_flip_p", 0.0))
        rot_deg = float(aug.get("random_rotation_degrees", 0.0))
        if flip_p > 0:
            ops.append(transforms.RandomHorizontalFlip(p=flip_p))
        if rot_deg > 0:
            ops.append(transforms.RandomRotation(degrees=rot_deg))

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[float(x) for x in prep["normalize_mean"]],
                std=[float(x) for x in prep["normalize_std"]],
            ),
        ]
    )
    return transforms.Compose(ops)


class BRISCClassificationDataset(Dataset):
    """PyTorch Dataset backed by dataset/splits/split_manifest.csv."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split: str,
        transform: Optional[Callable] = None,
        root_dir: Path | str = PROJECT_ROOT,
        return_path: bool = False,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Expected split in {{'train', 'val', 'test'}}, got {split!r}")

        self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No samples found for split {split!r}")

        self.split = split
        self.transform = transform
        self.root_dir = Path(root_dir)
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        abs_path = img_path if img_path.is_absolute() else self.root_dir / img_path

        with Image.open(abs_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label_idx = int(row["label_idx"])
        if self.return_path:
            return image, label_idx, str(row["image_path"])
        return image, label_idx


def _subset_stratified(df: pd.DataFrame, subset_size: int, seed: int) -> pd.DataFrame:
    """Take a small balanced subset across classes for fast smoke tests."""
    if subset_size >= len(df):
        return df
    per_class = max(1, subset_size // df["label_idx"].nunique())
    parts = [
        grp.sample(n=min(len(grp), per_class), random_state=seed)
        for _, grp in df.groupby("label_idx", sort=True)
    ]
    return pd.concat(parts, ignore_index=True)


def build_dataloaders(
    cfg: Dict[str, Any],
    seed: int,
    manifest_df: Optional[pd.DataFrame] = None,
    subset_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Build deterministic train and validation DataLoaders (never loads test split)."""
    df = manifest_df if manifest_df is not None else create_or_load_split_manifest(cfg)
    dl_cfg = cfg["dataset"].get("dataloader", {})
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(dl_cfg.get("num_workers", 2))
    pin_memory = bool(dl_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    if subset_size is not None:
        train_df = _subset_stratified(train_df, subset_size, seed)
        val_df = _subset_stratified(val_df, subset_size, seed)

    train_ds = BRISCClassificationDataset(
        train_df, split="train", transform=build_transforms(cfg, is_train=True)
    )
    val_ds = BRISCClassificationDataset(
        val_df, split="val", transform=build_transforms(cfg, is_train=False)
    )

    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        worker_init_fn=seed_worker,
        generator=get_torch_generator(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    return train_loader, val_loader


def build_test_dataloader(
    cfg: Dict[str, Any],
    manifest_df: Optional[pd.DataFrame] = None,
    return_path: bool = True,
) -> DataLoader:
    """Build isolated test DataLoader for final evaluation only."""
    df = manifest_df if manifest_df is not None else create_or_load_split_manifest(cfg)
    dl_cfg = cfg["dataset"].get("dataloader", {})
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(dl_cfg.get("num_workers", 2))
    pin_memory = bool(dl_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    test_ds = BRISCClassificationDataset(
        df,
        split="test",
        transform=build_transforms(cfg, is_train=False),
        return_path=return_path,
    )
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )