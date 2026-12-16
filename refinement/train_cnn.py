"""Train and validate a refinement CNN, optionally using en0 features."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from refinement.dataset import SPLIT_FILES, HeatmapDataset


class HeatmapRefiner(nn.Module):
    def __init__(self, mean: float, std: float, feature_channels: int = 0):
        super().__init__()
        self.register_buffer("heatmap_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("heatmap_std", torch.tensor(std, dtype=torch.float32))
        self.feature_projection = (
            nn.Conv2d(768, feature_channels, kernel_size=1) if feature_channels else None
        )
        self.layers = nn.Sequential(
            nn.Conv2d(1 + feature_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1),
        )

    def forward(
        self, heatmap: torch.Tensor, features: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Use one scale for all images so an overall weak heatmap stays weak.
        inputs = (heatmap - self.heatmap_mean) / self.heatmap_std
        if self.feature_projection is not None:
            if features is None:
                raise ValueError("This model needs the en0 feature grid for every heatmap.")
            # Upsampling all 768 channels to 392 x 392 would use about 450 MiB
            # per image. Learn a smaller patch representation before upsampling it.
            patches = self.feature_projection(features)
            aligned = F.interpolate(
                patches, size=heatmap.shape[-2:], mode="bilinear", align_corners=False
            )
            inputs = torch.cat((inputs, aligned), dim=1)
        return self.layers(inputs)


def mask_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Most pixels are background. Dice gives the small defects a say in the
    # loss, while BCE still penalizes positive pixels on normal images.
    probability = logits.sigmoid()
    overlap = (probability * mask).sum()
    dice = (2 * overlap + 1) / (probability.sum() + mask.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, mask) + (1 - dice)


@torch.inference_mode()
def validation_arrays(loader, model=None):
    score_parts, mask_parts, normal_flags = [], [], []
    if model is not None:
        model.eval()
    for batch in loader:
        heatmap = batch["heatmap"]
        scores = heatmap if model is None else model(heatmap, batch.get("features")).sigmoid()
        score_parts.append(scores[:, 0].numpy())
        mask_parts.append(batch["mask"][:, 0].numpy() > 0)
        normal_flags.extend(category == "good" for category in batch["defect_category"])
    return np.concatenate(score_parts), np.concatenate(mask_parts), np.array(normal_flags)


def select_threshold(scores, masks, normal):
    if not np.isfinite(scores).all():
        raise ValueError("Validation scores contain NaN or infinity.")

    # Match the baseline's validation rule: area error first, then false alarms.
    gt_pixels = masks.sum(axis=(1, 2))
    candidates = []
    for threshold in np.linspace(0, float(scores.max()), 101):
        prediction = scores > threshold
        pred_pixels = prediction.sum(axis=(1, 2))
        area_mae = 100 * np.abs(pred_pixels - gt_pixels).mean() / masks[0].size
        false_alarms = np.count_nonzero(pred_pixels[normal])
        candidates.append((float(area_mae), int(false_alarms), float(threshold)))

    area_mae, false_alarms, threshold = min(candidates)
    prediction = scores > threshold
    defect_prediction = prediction[~normal]
    defect_masks = masks[~normal]
    intersections = (defect_prediction & defect_masks).sum(axis=(1, 2))
    totals = defect_prediction.sum(axis=(1, 2)) + defect_masks.sum(axis=(1, 2))
    dice = np.divide(
        2 * intersections, totals, out=np.ones_like(totals, dtype=float), where=totals > 0
    )
    return {
        "threshold": threshold,
        "area_mae_pp": area_mae,
        "defect_dice": float(dice.mean()),
        "false_alarms": false_alarms,
    }


def print_metrics(label, metrics):
    print(
        f"{label} | threshold={metrics['threshold']:.4f}"
        f" | area MAE={metrics['area_mae_pp']:.3f} pp"
        f" | defect Dice={metrics['defect_dice']:.3f}"
        f" | false alarms={metrics['false_alarms']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path, help="Path to the category's batch directory")
    parser.add_argument("--category", choices=SPLIT_FILES, default="wood")
    parser.add_argument("--features", action="store_true", help="Train v2 with the en0 patch grid")
    parser.add_argument("--output", type=Path, help="Where to save the best checkpoint")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    seed, batch_size, learning_rate = 42, 4, 0.003
    feature_channels = 8 if args.features else 0
    version = "v2" if args.features else "v1"
    output = args.output or Path(f".runs/checkpoints/{args.category}_cnn_{version}.pt")
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    # Fit normalization on training images only. The model saves these numbers
    # with its weights, so inference uses the same scale as training.
    heatmap_train = HeatmapDataset(args.batch_dir, "train", category=args.category)
    train_heatmaps = torch.stack([sample["heatmap"] for sample in heatmap_train])
    mean = train_heatmaps.mean().item()
    std = max(train_heatmaps.std(unbiased=False).item(), 1e-6)
    del train_heatmaps

    train = heatmap_train
    if args.features:
        train = HeatmapDataset(args.batch_dir, "train", category=args.category, include_features=True)
    val = HeatmapDataset(args.batch_dir, "val", category=args.category, include_features=args.features)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size)
    model = HeatmapRefiner(mean, std, feature_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    baseline = select_threshold(*validation_arrays(val_loader))
    print_metrics("Dinomaly heatmap baseline (val)", baseline)
    best_key = (float("inf"), float("inf"), float("inf"))
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["heatmap"], batch.get("features"))
            loss = mask_loss(logits, batch["mask"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * logits.size(0)

        metrics = select_threshold(*validation_arrays(val_loader, model))
        print_metrics(f"Epoch {epoch:02d} | train loss={total_loss / len(train):.4f}", metrics)
        key = (metrics["area_mae_pp"], metrics["false_alarms"], -metrics["defect_dice"])
        if key < best_key:
            best_key = key
            best_metrics = metrics
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation": metrics,
                    "baseline_validation": baseline,
                    "seed": seed,
                    "feature_channels": feature_channels,
                    "category": args.category,
                },
                output,
            )

    print_metrics(f"Best CNN checkpoint (epoch {best_epoch})", best_metrics)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
