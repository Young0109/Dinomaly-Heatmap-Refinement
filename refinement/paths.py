"""Shared paths and sample identity for the five experiments."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASK_METHODS = ("threshold_baseline", "cnn_v1_heatmap", "cnn_v2_heatmap_en0")
AREA_METHODS = (*MASK_METHODS, "area_regression_v0", "area_regression")
SPLIT_FILES = {
    "wood": "wood_split.csv",
    "tile": "tile_split.csv",
    "metal_nut": "metal_nut_split.csv",
}
CATEGORIES = list(SPLIT_FILES)
CATEGORY_NAMES = {"wood": "Wood", "tile": "Tile", "metal_nut": "Metal nut", "pooled": "Pooled"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def split_rows(batch, category):
    """Keep the frozen CSV order for seeded training and batched inference."""
    path = batch / SPLIT_FILES[category]
    rows = read_csv(path)
    ids = set()
    for row in rows:
        key = row["image_id"]
        if key in ids or row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"{path}: repeated ID or invalid split at {key}")
        ids.add(key)
        defect = row["defect_category"]
        if not key.startswith(f"{category}/test/{defect}/"):
            raise ValueError(f"{path}: inconsistent category or defect at {key}")
        for kind in ("heatmap", "mask", "en0"):
            if row[f"{kind}_path"] != f"{kind}/{defect}/{Path(key).stem}.npy":
                raise ValueError(f"{path}: inconsistent {kind} path at {key}")
    return rows
