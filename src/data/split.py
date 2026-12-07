from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.transforms import CenterCrop, Resize

from src.utils.paths import PROJECT_ROOT

REQUIRED_MANIFEST_COLUMNS = [
    "image_path",
    "filename",
    "label",
    "label_idx",
    "split",
    "origin_split",
    "plane",
    "sha256",
]

TUMOR_CODE_TO_LABEL = {
    "gl": "glioma",
    "me": "meningioma",
    "no": "no_tumor",
    "pi": "pituitary",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path

def _parse_brisc_filename(filename: str) -> Tuple[str, str]:
    """Extract (tumor_code, plane_code) from brisc2025_<split>_<idx>_<tumor>_<plane>_<seq>.jpg."""
    parts = Path(filename).stem.split("_")
    if len(parts) >= 6:
        return parts[3].lower(), parts[4].lower()
    return "unknown", "unknown"

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_brisc_classification(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Scan BRISC classification_task/{train,test}/{class} into a deterministic DataFrame."""
    ds_cfg = cfg["dataset"]
    raw_dir = _resolve_path(ds_cfg["raw_data_dir"])
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"BRISC classification directory not found: {raw_dir}")

    class_names: List[str] = ds_cfg["class_names"]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    aliases: Dict[str, str] = {k.lower(): v for k, v in ds_cfg.get("class_aliases", {}).items()}

    rows: List[Dict[str, Any]] = []
    for origin_split in ("train", "test"):
        split_dir = raw_dir / origin_split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing expected split directory: {split_dir}")

        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            canonical = aliases.get(class_dir.name.lower(), class_dir.name.lower())
            if canonical not in class_to_idx:
                raise ValueError(f"Unknown class folder {class_dir.name!r} in {split_dir}")

            for img_path in sorted(class_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                tumor_code, plane = _parse_brisc_filename(img_path.name)
                rel_path = img_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
                rows.append(
                    {
                        "image_path": rel_path,
                        "filename": img_path.name,
                        "label": canonical,
                        "label_idx": class_to_idx[canonical],
                        "origin_split": origin_split,
                        "tumor_code": tumor_code,
                        "plane": plane,
                        "sha256": _sha256_file(img_path),
                    }
                )

    df = pd.DataFrame(rows).sort_values("image_path").reset_index(drop=True)
    return df


def audit_brisc_dataset(
    cfg: Dict[str, Any],
    check_resized_duplicates: bool = True,
) -> Dict[str, Any]:
    """Audit BRISC classification images: readability, distributions, and raw/post-resize hashes."""
    ds_cfg = cfg["dataset"]
    prep = ds_cfg["preprocessing"]
    resize_op = Resize(int(prep["resize_size"]))
    crop_op = CenterCrop(tuple(int(x) for x in prep["input_size"]))

    df = scan_brisc_classification(cfg)

    corrupted: List[str] = []
    modes: Counter = Counter()
    dimensions: Counter = Counter()
    code_mismatches: List[str] = []
    resized_hashes: List[Optional[str]] = []

    for row in df.itertuples(index=False):
        abs_path = PROJECT_ROOT / row.image_path
        expected_label = TUMOR_CODE_TO_LABEL.get(row.tumor_code)
        if expected_label is not None and expected_label != row.label:
            code_mismatches.append(row.image_path)

        try:
            with Image.open(abs_path) as img:
                img.load()
                modes[img.mode] += 1
                dimensions[f"{img.width}x{img.height}"] += 1
                if check_resized_duplicates:
                    processed = crop_op(resize_op(img.convert("RGB")))
                    resized_hashes.append(hashlib.sha256(processed.tobytes()).hexdigest())
                else:
                    resized_hashes.append(None)
        except Exception:
            corrupted.append(row.image_path)
            resized_hashes.append(None)

    df["resized_sha256"] = resized_hashes

    # Raw hash duplicate analysis
    raw_train = set(df.loc[df["origin_split"] == "train", "sha256"])
    raw_test = set(df.loc[df["origin_split"] == "test", "sha256"])
    raw_cross_hashes = raw_train & raw_test
    raw_dup_within_train = int(df.loc[df["origin_split"] == "train", "sha256"].duplicated().sum())
    raw_dup_within_test = int(df.loc[df["origin_split"] == "test", "sha256"].duplicated().sum())

    # Post-resize hash duplicate analysis (256 -> 224x224 RGB)
    resized_cross_test_files: List[str] = []
    resized_dup_within_train = 0
    resized_dup_within_test = 0
    if check_resized_duplicates:
        valid = df.dropna(subset=["resized_sha256"])
        rz_train = set(valid.loc[valid["origin_split"] == "train", "resized_sha256"])
        rz_test = set(valid.loc[valid["origin_split"] == "test", "resized_sha256"])
        rz_cross = rz_train & rz_test
        resized_cross_test_files = valid.loc[
            (valid["origin_split"] == "test") & (valid["resized_sha256"].isin(rz_cross)),
            "filename",
        ].tolist()
        resized_dup_within_train = int(
            valid.loc[valid["origin_split"] == "train", "resized_sha256"].duplicated().sum()
        )
        resized_dup_within_test = int(
            valid.loc[valid["origin_split"] == "test", "resized_sha256"].duplicated().sum()
        )

    # Cross-check against BRISC official manifest.csv if available
    manifest_check: Dict[str, Any] = {"available": False}
    brisc_manifest_path = _resolve_path(ds_cfg["brisc_manifest_path"])
    if brisc_manifest_path.is_file():
        official = pd.read_csv(brisc_manifest_path)
        cls_official = official[official["task"] == "classification"]
        official_hashes = dict(zip(cls_official["filename"], cls_official["sha256"]))
        matched_hashes = sum(
            1 for r in df.itertuples(index=False) if official_hashes.get(r.filename) == r.sha256
        )
        manifest_check = {
            "available": True,
            "official_classification_rows": int(len(cls_official)),
            "scanned_rows": int(len(df)),
            "sha256_matched_with_official": int(matched_hashes),
        }

    class_dist = {
        sp: df.loc[df["origin_split"] == sp, "label"].value_counts().sort_index().to_dict()
        for sp in ("train", "test")
    }
    plane_dist = {
        sp: df.loc[df["origin_split"] == sp, "plane"].value_counts().sort_index().to_dict()
        for sp in ("train", "test")
    }

    return {
        "total_images": int(len(df)),
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted,
        "code_mismatch_count": len(code_mismatches),
        "color_modes": dict(modes),
        "top_dimensions": dict(dimensions.most_common(10)),
        "unique_dimensions_count": len(dimensions),
        "class_distribution": class_dist,
        "plane_distribution": plane_dist,
        "raw_duplicates": {
            "within_train": raw_dup_within_train,
            "within_test": raw_dup_within_test,
            "cross_train_test_unique_hashes": len(raw_cross_hashes),
        },
        "resized_duplicates_224": {
            "checked": check_resized_duplicates,
            "within_train": resized_dup_within_train,
            "within_test": resized_dup_within_test,
            "cross_train_test_test_images": len(resized_cross_test_files),
            "cross_train_test_filenames": resized_cross_test_files,
        },
        "official_manifest_check": manifest_check,
        "has_patient_id": False,
    }

def verify_split_manifest(
    df: pd.DataFrame,
    class_names: Optional[List[str]] = None,
) -> None:
    """Validate split manifest integrity: required columns, zero overlap, consistent labels."""
    missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Split manifest missing columns: {missing_cols}")

    if df["image_path"].isna().any() or df["image_path"].duplicated().any():
        raise ValueError("Split manifest contains null or duplicate image_path entries.")

    if df["image_path"].str.contains("segmentation_task", na=False).any():
        raise ValueError("Split manifest must not contain segmentation_task paths.")

    splits = set(df["split"].unique())
    expected_splits = {"train", "val", "test"}
    if splits != expected_splits:
        raise ValueError(f"Expected splits {expected_splits}, found {splits}")

    train_paths = set(df.loc[df["split"] == "train", "image_path"])
    val_paths = set(df.loc[df["split"] == "val", "image_path"])
    test_paths = set(df.loc[df["split"] == "test", "image_path"])
    if (train_paths & val_paths) or (train_paths & test_paths) or (val_paths & test_paths):
        raise ValueError("Data leakage detected: overlapping image_path across train/val/test.")

    expected_classes = class_names or ["glioma", "meningioma", "no_tumor", "pituitary"]
    expected_map = {name: idx for idx, name in enumerate(expected_classes)}

    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        present = set(sub["label"].unique())
        if present != set(expected_classes):
            raise ValueError(f"Split {sp!r} missing classes: {set(expected_classes) - present}")

    for label, idx in zip(df["label"], df["label_idx"]):
        if expected_map.get(label) != int(idx):
            raise ValueError(f"Inconsistent label mapping: {label!r} -> {idx}")


def create_or_load_split_manifest(
    cfg: Dict[str, Any],
    overwrite: bool = False,
) -> pd.DataFrame:
    """Create a deterministic stratified train/val split (keeping official test) or load existing."""
    ds_cfg = cfg["dataset"]
    manifest_path = _resolve_path(ds_cfg["split_manifest_path"])
    class_names = ds_cfg["class_names"]

    if manifest_path.is_file() and not overwrite:
        df = pd.read_csv(manifest_path)
        verify_split_manifest(df, class_names=class_names)
        return df

    scanned = scan_brisc_classification(cfg)
    train_df = scanned[scanned["origin_split"] == "train"].reset_index(drop=True)
    test_df = scanned[scanned["origin_split"] == "test"].copy().reset_index(drop=True)
    test_df["split"] = "test"

    split_cfg = ds_cfg["split"]
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=float(split_cfg["val_ratio"]),
        random_state=int(split_cfg["split_seed"]),
    )
    train_idx, val_idx = next(splitter.split(train_df, train_df["label_idx"]))

    train_df = train_df.copy()
    train_df["split"] = ""
    train_df.loc[train_idx, "split"] = "train"
    train_df.loc[val_idx, "split"] = "val"

    manifest = pd.concat([train_df, test_df], ignore_index=True)
    manifest = manifest[REQUIRED_MANIFEST_COLUMNS].sort_values(
        ["split", "image_path"]
    ).reset_index(drop=True)

    verify_split_manifest(manifest, class_names=class_names)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    return manifest