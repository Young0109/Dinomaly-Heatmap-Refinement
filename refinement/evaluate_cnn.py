"""Evaluate the threshold baseline and both CNNs on the same held-out images."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from refinement.train_cnn import HeatmapRefiner
from refinement.dataset import SPLIT_FILES, HeatmapDataset


def load_refiner(checkpoint_path, category="wood"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("category", "wood") != category:
        raise ValueError(f"{checkpoint_path} was trained on a different category.")
    model = HeatmapRefiner(0.0, 1.0, feature_channels=checkpoint.get("feature_channels", 0))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["validation"]["threshold"]


class MaskPredictor:
    """One set of frozen thresholds and models per product category."""

    def __init__(self, baseline_threshold, v1, v2):
        self.v1, threshold_v1 = v1
        self.v2, threshold_v2 = v2
        self.thresholds = {
            "threshold_baseline": baseline_threshold,
            "cnn_v1_heatmap": threshold_v1,
            "cnn_v2_heatmap_en0": threshold_v2,
        }

    @classmethod
    def load(cls, results, category, baseline_threshold):
        return cls(baseline_threshold, *(
            load_refiner(results / f"{category}_cnn_v{version}.pt", category)
            for version in (1, 2)
        ))

    @torch.inference_mode()
    def scores(self, heatmap, features):
        scores = {
            "threshold_baseline": heatmap,
            "cnn_v1_heatmap": self.v1(heatmap).sigmoid(),
            "cnn_v2_heatmap_en0": self.v2(heatmap, features).sigmoid(),
        }
        for name, score in scores.items():
            if not torch.isfinite(score).all():
                raise ValueError(f"{name} produced a non-finite score.")
        return scores

    def __call__(self, heatmap, features):
        scores = self.scores(heatmap, features)
        return {name: score > self.thresholds[name] for name, score in scores.items()}


@torch.inference_mode()
def evaluate(loader, baseline_threshold, v1, v2):
    predictor = MaskPredictor(baseline_threshold, v1, v2)
    per_image = []

    # Score all three methods in one pass so they see exactly the same crops.
    # The test masks are only used to measure predictions at the saved thresholds.
    for batch in loader:
        heatmap = batch["heatmap"]
        mask = batch["mask"] > 0
        predictions = predictor(heatmap, batch["features"])
        image_pixels = mask[0].numel()
        gt_counts = mask.flatten(1).sum(dim=1).tolist()

        for method, prediction in predictions.items():
            pred_counts = prediction.flatten(1).sum(dim=1).tolist()
            overlaps = (prediction & mask).flatten(1).sum(dim=1).tolist()
            for i, image_id in enumerate(batch["image_id"]):
                category = batch["defect_category"][i]
                gt, pred = gt_counts[i], pred_counts[i]
                dice = ""
                if category != "good":
                    dice = 2 * overlaps[i] / (gt + pred) if gt + pred else 1.0
                per_image.append({
                    "method": method,
                    "image_id": image_id,
                    "defect_category": category,
                    "gt_area_pct": 100 * gt / image_pixels,
                    "pred_area_pct": 100 * pred / image_pixels,
                    "area_error_pp": 100 * abs(pred - gt) / image_pixels,
                    "dice": dice,
                })

    summary = []
    for method, threshold in predictor.thresholds.items():
        rows = [row for row in per_image if row["method"] == method]
        normals = [row for row in rows if row["defect_category"] == "good"]
        defects = [row for row in rows if row["defect_category"] != "good"]
        summary.append({
            "method": method,
            "threshold_from_validation": threshold,
            "test_images": len(rows),
            "area_mae_pp": mean(row["area_error_pp"] for row in rows),
            "mean_dice_defective": mean(row["dice"] for row in defects),
            "normal_images": len(normals),
            "normal_images_flagged": sum(row["pred_area_pct"] > 0 for row in normals),
            "defective_images": len(defects),
            "defective_images_missed": sum(row["pred_area_pct"] == 0 for row in defects),
        })
    return summary, sorted(per_image, key=lambda row: (row["image_id"], row["method"]))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path, help="Path to the category's batch directory")
    parser.add_argument("--category", choices=SPLIT_FILES, default="wood")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline", type=Path, help="Baseline threshold summary CSV")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    with (args.baseline or args.results_dir / "baseline/baseline_summary.csv").open(newline="", encoding="utf-8") as file:
        baseline, = [row for row in csv.DictReader(file) if row["Category"] == args.category]
    baseline_threshold = float(baseline["Threshold"])
    v1 = load_refiner(args.results_dir / "refinement" / f"{args.category}_cnn_v1.pt", args.category)
    v2 = load_refiner(args.results_dir / "refinement" / f"{args.category}_cnn_v2.pt", args.category)
    test = HeatmapDataset(args.batch_dir, "test", category=args.category, include_features=True)
    loader = DataLoader(test, batch_size=4)
    summary, per_image = evaluate(loader, baseline_threshold, v1, v2)

    output_dir = args.output_dir or Path(f".runs/evaluate/{args.category}")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / f"{args.category}_heldout_summary.csv", summary)
    write_csv(output_dir / f"{args.category}_heldout_per_image.csv", per_image)
    for row in summary:
        print(
            f"{row['method']}: area MAE={row['area_mae_pp']:.3f} pp, "
            f"Dice={row['mean_dice_defective']:.3f}, "
            f"false alarms={row['normal_images_flagged']}/{row['normal_images']}, "
            f"misses={row['defective_images_missed']}/{row['defective_images']}"
        )


if __name__ == "__main__":
    main()
