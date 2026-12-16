"""Make the report figure for selected held-out defect cases."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from refinement.evaluate_cnn import MaskPredictor
from refinement.dataset import HeatmapDataset
from refinement.paths import MASK_METHODS


# These examples come from the per-image test table. The first two had the
# largest area improvements for tile and metal nut. The third had the largest
# remaining v2 area error, and the last regressed the most among wood images.
CASES = {
    "tile/test/rough/013.png": "Tile · rough 013  |  Largest area improvement",
    "metal_nut/test/flip/002.png": "Metal nut · flip 002  |  Largest improvement for metal nut",
    "tile/test/glue_strip/003.png": "Tile · glue strip 003  |  Largest remaining v2 area error",
    "wood/test/liquid/006.png": "Wood · liquid 006  |  Largest area regression for wood",
}
MATCHED = "#26c7b5"
MISSED = "#ffc04a"
EXTRA = "#be83ff"


@torch.inference_mode()
def collect_masks(repo, category, wanted, baseline_threshold):
    dataset = HeatmapDataset(
        repo / "data" / category, "test", category=category, include_features=True
    )
    # Use the same batching and the same saved thresholds as the test table.
    loader = DataLoader(dataset, batch_size=4)
    predictor = MaskPredictor.load(repo / "results/refinement", category, baseline_threshold)

    found = {}
    for batch in loader:
        ids = batch["image_id"]
        if not wanted.intersection(ids):
            continue
        predictions = predictor(batch["heatmap"], batch["features"])
        masks = (batch["mask"] > 0, *(predictions[name] for name in MASK_METHODS))
        for index, image_id in enumerate(ids):
            if image_id in wanted:
                found[image_id] = tuple(mask[index, 0].numpy() for mask in masks)
    if found.keys() != wanted:
        raise ValueError(f"Some selected cases are missing from the {category} test split.")
    return found


def aligned_image(archive, image_id, ground_truth):
    category, _, defect, filename = Path(image_id).parts
    mask_name = f"{Path(filename).stem}_mask.png"
    crop = (28, 28, 420, 420)
    with Image.open(archive / category / "ground_truth" / defect / mask_name) as label:
        resized = label.convert("L").resize((448, 448), Image.Resampling.NEAREST)
        if not np.array_equal(np.asarray(resized.crop(crop)) > 0, ground_truth):
            raise ValueError(f"The source image crop does not reproduce the mask for {image_id}.")
    with Image.open(archive / image_id) as image:
        resized = image.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
        return np.asarray(resized.crop(crop), dtype=np.float32) / 255


def shade(image, layers):
    overlay = image.copy()
    for pixels, color in layers:
        overlay[pixels] = 0.48 * image[pixels] + 0.52 * np.array(to_rgb(color))
    return overlay


def figure_for_cases(archive, masks_by_id):
    fig = plt.figure(figsize=(12.3, 13.1), facecolor="white")
    ink, secondary = "#17253a", "#415168"
    fig.text(0.044, 0.974, "Defect refinement on held-out MVTec AD images",
             color=ink, fontsize=23, weight="bold", va="top")
    fig.text(0.045, 0.935, "All predictions use validation-selected thresholds. Area errors are in percentage points (pp).",
             color=secondary, fontsize=10.5, va="top")
    fig.legend(
        handles=[Patch(color=MATCHED, label="Matched defect"),
                 Patch(color=MISSED, label="Missed defect pixels"),
                 Patch(color=EXTRA, label="Extra predicted pixels")],
        loc="upper left", bbox_to_anchor=(0.039, 0.918), ncol=3, frameon=False,
        fontsize=9.5, handlelength=1.25, columnspacing=1.6,
    )

    left, gap = 0.045, 0.014
    width = (1 - 2 * left - 4 * gap) / 5
    height = width * fig.get_figwidth() / fig.get_figheight()
    columns = [left + index * (width + gap) for index in range(5)]
    for x, name in zip(columns, ("Input", "Ground truth", "Dinomaly threshold", "CNN v1 · heatmap", "CNN v2 · heatmap + en0")):
        fig.text(x + width / 2, 0.877, name, size=10.5, weight="bold", color=ink, ha="center")

    for row, (image_id, title) in enumerate(CASES.items()):
        gt, *predictions = masks_by_id[image_id]
        image = aligned_image(archive, image_id, gt)
        panels = [image, shade(image, [(gt, MATCHED)])]
        labels = ["", f"Defect area {100 * gt.mean():.2f}%"]
        for pred in predictions:
            panels.append(shade(image, [(gt & pred, MATCHED), (gt & ~pred, MISSED), (pred & ~gt, EXTRA)]))
            error = 100 * abs(pred.mean() - gt.mean())
            dice = 2 * np.count_nonzero(pred & gt) / (pred.sum() + gt.sum())
            labels.append(f"Area error {error:.2f} pp   ·   Dice {dice:.3f}")

        top = 0.834 - row * 0.205
        fig.text(left, top + 0.008, title, color=ink, size=10.5, weight="bold", va="bottom")
        for x, panel, label in zip(columns, panels, labels):
            ax = fig.add_axes((x, top - height, width, height))
            ax.imshow(panel, interpolation="nearest")
            ax.set_axis_off()
            fig.text(x + width / 2, top - height - 0.006, label,
                     color=secondary, size=8.5, ha="center", va="top")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Project checkout containing batch directories and results")
    parser.add_argument("archive", type=Path, help="Extracted original MVTec AD data")
    parser.add_argument("output", type=Path, help="Path to save the report figure")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with (args.repo / "results/baseline/baseline_summary.csv").open(newline="", encoding="utf-8") as file:
        thresholds = {row["Category"]: float(row["Threshold"]) for row in csv.DictReader(file)}

    masks_by_id = {}
    for category in ("wood", "tile", "metal_nut"):
        wanted = {image_id for image_id in CASES if image_id.startswith(category + "/")}
        masks_by_id.update(collect_masks(args.repo, category, wanted, thresholds[category]))

    figure = figure_for_cases(args.archive, masks_by_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, facecolor="white")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
