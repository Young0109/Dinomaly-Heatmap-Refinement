"""Read cached heatmaps and masks using the project's fixed splits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from refinement.paths import SPLIT_FILES, split_rows


class HeatmapDataset(Dataset):
    def __init__(
        self,
        batch_dir: str | Path,
        split: str = "train",
        *,
        category: str = "wood",
        include_features: bool = False,
    ):
        self.batch_dir = Path(batch_dir)
        self.include_features = include_features
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split!r}. Use train, val, or test.")
        if category not in SPLIT_FILES:
            raise ValueError(f"Unknown MVTec AD category for this project: {category!r}.")

        # The baseline already used these splits. A new split would change which
        # images we compare on, and good images belong here as empty-mask examples.
        split_file = self.batch_dir / SPLIT_FILES[category]
        rows = split_rows(self.batch_dir, category)

        self.samples = [row for row in rows if row["split"] == split]
        if not self.samples:
            raise ValueError(f"No {split!r} samples found in {split_file}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.samples[index]
        heatmap = np.load(self.batch_dir / row["heatmap_path"], allow_pickle=False)
        mask = np.load(self.batch_dir / row["mask_path"], allow_pickle=False)
        if heatmap.shape != (392, 392) or mask.shape != heatmap.shape:
            raise ValueError(
                f"{row['image_id']}: expected matching 392 x 392 arrays, "
                f"got heatmap {heatmap.shape} and mask {mask.shape}."
            )

        # The cached arrays share the same crop. Keep the original anomaly scores
        # so a weak response stays weak, and add the channel dimension for Conv2d.
        sample: dict[str, torch.Tensor | str] = {
            "heatmap": torch.from_numpy(heatmap.astype(np.float32, copy=False)).unsqueeze(0),
            "mask": torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0),
            "image_id": row["image_id"],
            "defect_category": row["defect_category"],
        }
        if self.include_features:
            # Keep en0 on its original patch grid. The model decides how to
            # bring it onto the heatmap grid after reducing the channel count.
            features = np.load(self.batch_dir / row["en0_path"], allow_pickle=False)
            if features.shape != (768, 28, 28):
                raise ValueError(
                    f"{row['image_id']}: expected en0 shape (768, 28, 28), got {features.shape}."
                )
            sample["features"] = torch.from_numpy(features.astype(np.float32, copy=False))
        return sample


# Keep the name used when wood was the only experiment.
WoodHeatmapDataset = HeatmapDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Check one training batch.")
    parser.add_argument("batch_dir", type=Path, help="Path to the category's batch directory")
    parser.add_argument("--category", choices=SPLIT_FILES, default="wood")
    args = parser.parse_args()

    train = HeatmapDataset(args.batch_dir, "train", category=args.category)
    val = HeatmapDataset(args.batch_dir, "val", category=args.category)
    test = HeatmapDataset(args.batch_dir, "test", category=args.category)
    batch = next(iter(DataLoader(train, batch_size=4, shuffle=False)))

    print(f"{args.category} splits: {len(train)} train, {len(val)} val, {len(test)} test")
    print(f"Heatmaps: {tuple(batch['heatmap'].shape)} ({batch['heatmap'].dtype})")
    print(f"Masks:    {tuple(batch['mask'].shape)} ({batch['mask'].dtype})")
    print("Samples:", ", ".join(batch["image_id"]))


if __name__ == "__main__":
    main()
