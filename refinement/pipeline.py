"""Read-only access to the shared dataset, masks and three evaluation protocols."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from refinement.evaluate_cnn import MaskPredictor
from refinement.paths import CATEGORIES, ROOT, read_csv, split_rows


def _index(root):
    rows = []
    for category in CATEGORIES:
        batch = root / "data" / category
        samples = split_rows(batch, category)
        manifest = read_csv(batch / "manifest.csv")
        by_id = {m["image_id"]: m for m in manifest}
        if len(manifest) != len(by_id) or len(samples) != len(manifest):
            raise ValueError(f"{category}: inconsistent manifest or split counts")
        for row in samples:
            key = row["image_id"]
            if by_id.get(key) != {k: v for k, v in row.items() if k != "split"}:
                raise ValueError(f"{key}: manifest and split differ")
            rows.append(dict(row, category=category))
    return pd.DataFrame(rows).set_index("image_id")


class Project:
    """Instantiate once. Array loading and CPU model initialization are lazy."""

    def __init__(self, root=ROOT):
        self.root = root = Path(root).resolve()
        self._models = {}
        self.images = _index(root)
        self.baseline = pd.read_csv(root / "results/baseline/baseline_summary.csv").set_index("Category")
        self.heldout = pd.read_csv(root / "results/evaluation/heldout_per_image.csv")
        self.summary = pd.concat([pd.read_csv(root / "results/evaluation" / name) for name in
                                  ("heldout_comparison.csv", "heldout_pooled.csv")], ignore_index=True)
        self.regions = pd.read_csv(root / "results/evaluation/localization_regions.csv")
        self.classification = pd.read_csv(root / "results/classification/classification_per_image.csv")
        self.class_summary = pd.read_csv(root / "results/classification/classification_summary.csv")
        # These three files share the cross-fitted models. Never attach
        # their scores to the fixed checkpoint masks or classifiers.
        self.review = self._review_table()

    def _review_table(self):
        def table(file):
            frame = pd.read_csv(self.root / "results/reliability" / file).set_index("image_id")
            if not frame.index.is_unique or set(frame.index) != set(self.images.index):
                raise ValueError(f"{file}: missing, duplicate or unexpected IDs")
            return frame.loc[self.images.index]

        rows = table("pipeline_oof.csv")
        for file in ("reliability_per_image.csv", "reward_per_image.csv"):
            other = table(file)
            common = rows.columns.intersection(other.columns)
            pd.testing.assert_frame_equal(rows[common], other[common], obj=file)
            rows = rows.join(other.drop(columns=common), validate="one_to_one")
        for col, expected in (("official_split", "split"), ("category", "category"),
                              ("label", "defect_category")):
            if not rows[col].equals(self.images[expected]):
                raise ValueError(f"Inconsistent cross-validation {col}")
        return rows

    def arrays(self, image_id):
        row = self.images.loc[image_id]
        batch = self.root / "data" / row.category
        arrays = {}
        for key, shape in (("heatmap", (392, 392)), ("mask", (392, 392)), ("en0", (768, 28, 28))):
            array = np.load(batch / row[key + "_path"], allow_pickle=False)
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"{image_id}: invalid {key}")
            arrays[key] = array
        mask = arrays["mask"]
        if not ((mask == 0) | (mask == 1)).all() or mask.any() != (row.defect_category != "good"):
            raise ValueError(f"{image_id}: inconsistent ground truth")
        return arrays

    def _predictor(self, category):
        if category not in self._models:
            self._models[category] = MaskPredictor.load(
                self.root / "results/refinement", category, self.baseline.at[category, "Threshold"]
            )
        return self._models[category]

    def score_maps(self, image_id):
        """Return unthresholded maps for interactive inspection."""
        category = self.images.at[image_id, "category"]
        arrays = self.arrays(image_id)
        predictor = self._predictor(category)
        maps = predictor.scores(torch.from_numpy(arrays["heatmap"])[None, None],
                                torch.from_numpy(arrays["en0"])[None])
        return ({name: score[0, 0].numpy() for name, score in maps.items()},
                dict(predictor.thresholds), arrays["mask"] > 0)

    def inspect(self, image_id):
        """Return cropped arrays and replay all three masks. Only test IDs have archived estimates."""
        row = self.images.loc[image_id]
        arrays = self.arrays(image_id)
        masks = self._predictor(row.category)(
            torch.from_numpy(arrays["heatmap"])[None, None], torch.from_numpy(arrays["en0"])[None]
        )
        return {
            "image_id": image_id,
            "category": row.category,
            "split": row.split,
            "heatmap": arrays["heatmap"],
            "ground_truth": arrays["mask"] > 0,
            "masks": {k: v[0, 0].numpy() for k, v in masks.items()},
            "heldout": self.heldout.loc[self.heldout.image_id == image_id].copy(),
            "regions": self.regions.loc[self.regions.image_id == image_id].copy(),
        }

    def type_predictions(self, setting="cnn_v2_region", model="linear_probe", heldout=True):
        """Classification uses defect-only folds. Its 'heldout_split' means val + test."""
        df = self.classification
        rows = df.loc[(df.setting == setting) & (df.model == model)]
        if rows.empty:
            raise ValueError(f"Unknown classification setting or model: {setting}, {model}")
        if setting == "cnn_v2_region" and not heldout:
            raise ValueError("CNN v2 regions are evaluated only on validation and test images.")
        return rows.loc[rows.split != "train"].copy() if heldout else rows.copy()
