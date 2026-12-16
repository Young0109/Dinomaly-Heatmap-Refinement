"""Validation threshold and connected components from the experiment notebook."""
import cv2
import numpy as np
import pandas as pd

from refinement.paths import ROOT, split_rows


def evaluate_baseline(category, project_dir=ROOT):
    batch_dir = project_dir / "data" / category
    split_table = pd.DataFrame(split_rows(batch_dir, category))

    def load_split(split):
        rows = split_table.loc[split_table["split"].eq(split)]
        heatmaps = np.stack([
            np.load(batch_dir / path) for path in rows["heatmap_path"]
        ])
        masks = np.stack([
            np.load(batch_dir / path) > 0 for path in rows["mask_path"]
        ])
        normal = rows["defect_category"].eq("good").to_numpy()
        return heatmaps, masks, normal

    val_heatmaps, val_masks, val_normal = load_split("val")
    val_gt_area = 100 * val_masks.mean(axis=(1, 2))

    candidates = []
    for threshold in np.linspace(0, val_heatmaps.max(), 101):
        val_pred_area = 100 * (val_heatmaps > threshold).mean(axis=(1, 2))
        val_mae = np.abs(val_pred_area - val_gt_area).mean()
        val_false_alarms = np.count_nonzero(val_pred_area[val_normal] > 0)
        candidates.append((val_mae, val_false_alarms, threshold))

    val_mae, _, threshold = min(candidates)

    heatmaps, masks, normal = load_split("test")
    predictions = heatmaps > threshold
    pred_pixels = predictions.sum(axis=(1, 2))
    gt_pixels = masks.sum(axis=(1, 2))
    overlap = (predictions & masks).sum(axis=(1, 2))
    area_error = 100 * np.abs(pred_pixels - gt_pixels) / masks[0].size

    defect = ~normal
    dice = 2 * overlap[defect] / (pred_pixels[defect] + gt_pixels[defect])
    false_alarms = np.count_nonzero(pred_pixels[normal] > 0)
    misses = np.count_nonzero(pred_pixels[defect] == 0)

    return {
        "Category": category,
        "Threshold": float(threshold),
        "Validation area MAE (pp)": val_mae,
        "Test area MAE (pp)": area_error.mean(),
        "Mean Dice on defective images": dice.mean(),
        "Normal images falsely flagged": f"{false_alarms}/{normal.sum()}",
        "Defective images missed": f"{misses}/{defect.sum()}",
    }


def baseline_regions(category, threshold, project_dir=ROOT):
    batch_dir = project_dir / "data" / category
    split_table = pd.DataFrame(split_rows(batch_dir, category))
    test_rows = split_table.loc[split_table["split"].eq("test")]

    regions = []
    for row in test_rows.itertuples(index=False):
        heatmap = np.load(batch_dir / row.heatmap_path)
        mask = (heatmap > threshold).astype(np.uint8)
        count, _, stats, centers = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )

        assert stats[1:, cv2.CC_STAT_AREA].sum() == np.count_nonzero(mask)

        for region_id in range(1, count):
            x, y, width, height, area_px = stats[region_id]
            center_x, center_y = centers[region_id]
            regions.append({
                "image_id": row.image_id,
                "region_id": region_id,
                "area_px": area_px,
                "area_pct": 100 * area_px / mask.size,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_width": width,
                "bbox_height": height,
                "center_x": center_x,
                "center_y": center_y,
            })

    return pd.DataFrame(regions)
