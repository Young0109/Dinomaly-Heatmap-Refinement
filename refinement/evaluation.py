"""Fit area regressors and compare the five methods on held-out images."""
import argparse
import copy
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage
import torch
from torch import nn

from refinement.paths import CATEGORIES, CATEGORY_NAMES, MASK_METHODS, read_csv

METHODS = {
    "threshold_baseline": "Dinomaly threshold",
    "area_regression_v0": "Area MLP (original)",
    "area_regression": "Area MLP (improved)",
    "cnn_v1_heatmap": "CNN v1",
    "cnn_v2_heatmap_en0": "CNN v2",
}
QUANTILES = [0.5, 0.75, 0.9, 0.95, 0.99]
# Fractions of the heatmap above multiples of the validation-selected baseline
# threshold. At 1.0 this is exactly the baseline's own area estimate, so the MLP
# can at worst learn to copy the baseline instead of guessing from quantiles.
THRESHOLD_MULTIPLES = [0.5, 0.75, 1.0, 1.5, 2.0]
SIZE_BINS = [(0, 2, "small (<2%)"), (2, 10, "medium (2-10%)"), (10, 101, "large (>=10%)")]
DETECTION_BINS = [(0, 0.3, "weak (Dice<0.3)"), (0.3, 0.6, "partial (0.3-0.6)"), (0.6, 1.01, "good (>=0.6)")]
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# area MLP

def area_inputs(dataset, threshold, extended):
    features, targets, ids = [], [], []
    for sample in dataset:
        heatmap = sample["heatmap"].numpy().ravel()
        if not np.isfinite(heatmap).all():
            raise ValueError(f"Non-finite heatmap for {sample['image_id']}")
        row = [heatmap.mean(), heatmap.std(), heatmap.max(), *np.quantile(heatmap, QUANTILES)]
        if extended:
            row += [100.0 * np.mean(heatmap > m * threshold) for m in THRESHOLD_MULTIPLES]
        features.append(row)
        targets.append(100.0 * sample["mask"].mean().item())
        ids.append(sample["image_id"])
    return torch.tensor(np.asarray(features), dtype=torch.float32), torch.tensor(targets), ids


def fit_one(train_x, train_y, val_x, val_y, seed, max_epochs, patience):
    """Full-batch AdamW on L1 loss; keep the checkpoint with the lowest validation MAE."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(train_x.shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
    criterion = nn.L1Loss()
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(train_x).squeeze(1), train_y)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_x).squeeze(1).clamp(0, 100), val_y).item()
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_loss, epoch


class AreaRegressor:
    """An ensemble of MLPs that share one feature standardization."""

    def __init__(self, train, val, threshold, extended, seeds, max_epochs, patience):
        self.threshold, self.extended = threshold, extended
        train_x, train_y, _ = area_inputs(train, threshold, extended)
        val_x, val_y, _ = area_inputs(val, threshold, extended)
        self.center = train_x.mean(0)
        self.scale = train_x.std(0, unbiased=False).clamp_min(1e-6)
        train_x, val_x = self._scale(train_x), self._scale(val_x)
        self.models, self.runs = [], []
        for seed in seeds:
            model, best_epoch, best_loss, last_epoch = fit_one(
                train_x, train_y, val_x, val_y, seed, max_epochs, patience)
            self.models.append(model)
            self.runs.append({"seed": seed, "best_epoch": best_epoch, "last_epoch": last_epoch,
                              "validation_mae_pp": best_loss})
        with torch.no_grad():
            self.val_mae = (self._predict_scaled(val_x) - val_y).abs().mean().item()

    def _scale(self, x):
        return (x - self.center) / self.scale

    @torch.no_grad()
    def _predict_scaled(self, x):
        return torch.stack([m(x).squeeze(1) for m in self.models]).mean(0).clamp(0, 100)

    def predict(self, dataset):
        x, _, ids = area_inputs(dataset, self.threshold, self.extended)
        return dict(zip(ids, self._predict_scaled(self._scale(x)).tolist(), strict=True))


# localization

def regions(mask):
    labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
    found = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = np.nonzero(labels[box] == index)
        found.append({
            "label": index, "area_px": len(xs),
            "bbox": (box[1].start, box[0].start, box[1].stop - box[1].start, box[0].stop - box[0].start),
            "center": (box[1].start + xs.mean(), box[0].start + ys.mean()),
        })
    return labels, found


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = w * h
    return inter / (aw * ah + bw * bh - inter)


def match_regions(gt_mask, pred_mask, min_iou):
    """Greedy one-to-one matching of connected components by pixel IoU."""
    gt_labels, gt_regions = regions(gt_mask)
    pred_labels, pred_regions = regions(pred_mask)
    pairs = []
    if gt_regions and pred_regions:
        n_pred = len(pred_regions) + 1
        joint = np.bincount((gt_labels * n_pred + pred_labels).ravel(),
                            minlength=(len(gt_regions) + 1) * n_pred).reshape(-1, n_pred)
        inter = joint[1:, 1:]
        union = joint[1:].sum(1)[:, None] + joint[:, 1:].sum(0)[None, :] - inter
        iou = inter / union
        used_gt, used_pred = set(), set()
        for g, p in sorted(zip(*np.nonzero(iou >= min_iou)), key=lambda gp: -iou[gp]):
            if g in used_gt or p in used_pred:
                continue
            used_gt.add(g)
            used_pred.add(p)
            gr, pr = gt_regions[g], pred_regions[p]
            pairs.append({"gt": g, "pred": p, "mask_iou": float(iou[g, p]),
                          "bbox_iou": box_iou(gr["bbox"], pr["bbox"]),
                          "center_error_px": math.dist(gr["center"], pr["center"])})
    return gt_regions, pred_regions, pairs


def localization(masks_by_id, categories_by_id, min_iou):
    region_rows, totals = [], {}
    for image_id, (gt, *preds) in masks_by_id.items():
        category = image_id.split("/")[0]
        for method, pred in zip(MASK_METHODS, preds):
            gt_regions, pred_regions, pairs = match_regions(gt, pred, min_iou)
            matched_pred = {p["pred"]: p for p in pairs}
            matched_gt = {p["gt"]: p for p in pairs}
            for kind, found, matched in (("gt", gt_regions, matched_gt), ("pred", pred_regions, matched_pred)):
                if kind == "gt" and method != MASK_METHODS[0]:
                    continue  # ground-truth regions only need to be listed once
                for index, region in enumerate(found):
                    pair = matched.get(index)
                    x, y, w, h = region["bbox"]
                    region_rows.append({
                        "category": category, "image_id": image_id,
                        "defect_category": categories_by_id[image_id],
                        "source": "ground_truth" if kind == "gt" else method,
                        "region_id": index + 1, "area_px": region["area_px"],
                        "area_pct": 100 * region["area_px"] / gt.size,
                        "bbox_x": x, "bbox_y": y, "bbox_width": w, "bbox_height": h,
                        "center_x": region["center"][0], "center_y": region["center"][1],
                        "matched": pair is not None,
                        "match_mask_iou": pair["mask_iou"] if pair else "",
                        "match_bbox_iou": pair["bbox_iou"] if pair else "",
                        "match_center_error_px": pair["center_error_px"] if pair else "",
                    })
            for key in (category, "pooled"):
                t = totals.setdefault((key, method), {"gt": 0, "pred": 0, "pairs": []})
                t["gt"] += len(gt_regions)
                t["pred"] += len(pred_regions)
                t["pairs"] += pairs
    summary = []
    order = CATEGORIES + ["pooled"]
    for (category, method), t in sorted(totals.items(), key=lambda kv: (order.index(kv[0][0]), MASK_METHODS.index(kv[0][1]))):
        recall = len(t["pairs"]) / t["gt"] if t["gt"] else float("nan")
        precision = len(t["pairs"]) / t["pred"] if t["pred"] else float("nan")
        summary.append({
            "category": category, "method": method, "match_min_mask_iou": min_iou,
            "gt_regions": t["gt"], "pred_regions": t["pred"], "matched": len(t["pairs"]),
            "region_recall": recall, "region_precision": precision,
            "region_f1": 2 * recall * precision / (recall + precision) if recall + precision else 0.0,
            "mean_bbox_iou_matched": mean(p["bbox_iou"] for p in t["pairs"]) if t["pairs"] else "",
            "mean_center_error_px_matched": mean(p["center_error_px"] for p in t["pairs"]) if t["pairs"] else "",
            "median_center_error_px_matched": float(np.median([p["center_error_px"] for p in t["pairs"]])) if t["pairs"] else "",
        })
    return summary, region_rows


# statistics

def bootstrap_ci(values_by_category, n_boot, rng, stat=np.mean):
    """Percentile CI; pooled values resample within each category (stratified)."""
    arrays = [np.asarray(v, dtype=float) for v in values_by_category]
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = stat(np.concatenate([a[rng.integers(0, len(a), len(a))] for a in arrays]))
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def metric_row(group, method, n_boot, seed, by_category):
    """by_category splits the rows for stratified resampling (one list per category)."""
    rng = np.random.default_rng(seed)
    normals = [r for r in group if r["defect_category"] == "good"]
    defects = [r for r in group if r["defect_category"] != "good"]
    has_mask = method in MASK_METHODS
    errors = [[r["area_error_pp"] for r in part] for part in by_category]
    lo, hi = bootstrap_ci(errors, n_boot, rng)
    row = {
        "method": method, "test_images": len(group),
        "area_mae_pp": mean(r["area_error_pp"] for r in group), "area_mae_ci_low": lo, "area_mae_ci_high": hi,
        "area_median_ae_pp": float(np.median([r["area_error_pp"] for r in group])),
        "defective_area_mae_pp": mean(r["area_error_pp"] for r in defects),
        "normal_area_mae_pp": mean(r["area_error_pp"] for r in normals),
        "defective_signed_bias_pp": mean(r["pred_area_pct"] - r["gt_area_pct"] for r in defects),
        "mean_dice_defective": "", "dice_ci_low": "", "dice_ci_high": "",
        "normal_images_flagged": sum(r["pred_area_pct"] > 0 for r in normals),
        "normal_images": len(normals),
        "defective_images_missed": sum(r["pred_area_pct"] == 0 for r in defects),
        "defective_images": len(defects),
    }
    if has_mask:
        dice = [[r["dice"] for r in part if r["defect_category"] != "good"] for part in by_category]
        lo, hi = bootstrap_ci(dice, n_boot, rng)
        row.update(mean_dice_defective=mean(r["dice"] for r in defects), dice_ci_low=lo, dice_ci_high=hi)
    return row


def summarize(rows, thresholds, n_boot):
    output, pooled = [], []
    for method in METHODS:
        for category in CATEGORIES:
            group = [r for r in rows if r["method"] == method and r["category"] == category]
            output.append({"category": category,
                           **metric_row(group, method, n_boot, 0, [group]),
                           "threshold_from_validation": thresholds[category].get(method, "")})
        parts = [[r for r in rows if r["method"] == method and r["category"] == c] for c in CATEGORIES]
        pooled.append({"category": "pooled", **metric_row(sum(parts, []), method, n_boot, 0, parts)})
    return output, pooled


def paired_differences(rows, n_boot):
    """CI of (method error - baseline error), resampling the same images for both."""
    by_key = {(r["image_id"], r["method"]): r for r in rows}
    ids = {c: sorted({r["image_id"] for r in rows if r["category"] == c}) for c in CATEGORIES}
    out = []
    for method in METHODS:
        if method == "threshold_baseline":
            continue
        for category in CATEGORIES + ["pooled"]:
            cats = CATEGORIES if category == "pooled" else [category]
            diffs = [[by_key[i, method]["area_error_pp"] - by_key[i, "threshold_baseline"]["area_error_pp"]
                      for i in ids[c]] for c in cats]
            lo, hi = bootstrap_ci(diffs, n_boot, np.random.default_rng(1))
            flat = sum(diffs, [])
            out.append({"category": category, "method": method, "metric": "area_error_pp",
                        "mean_difference_vs_baseline": mean(flat), "ci_low": lo, "ci_high": hi,
                        "images_better": sum(d < -1e-9 for d in flat),
                        "images_worse": sum(d > 1e-9 for d in flat),
                        "ci_excludes_zero": hi < 0 or lo > 0})
    return out


def breakdowns(rows):
    by_id = {}
    for r in rows:
        by_id.setdefault(r["image_id"], {})[r["method"]] = r
    defects = {k: v for k, v in by_id.items() if v["threshold_baseline"]["defect_category"] != "good"}

    def mae_columns(keys):
        out = {}
        for m in METHODS:
            out[f"{m}_mae_pp"] = mean(by_id[k][m]["area_error_pp"] for k in keys)
        for m in MASK_METHODS:
            out[f"{m}_dice"] = mean(by_id[k][m]["dice"] for k in keys if by_id[k][m]["dice"] != "")
        return out

    types = {}
    for k, v in defects.items():
        types.setdefault((k.split("/")[0], v["threshold_baseline"]["defect_category"]), []).append(k)
    by_type = [{"category": c, "defect_category": d, "images": len(keys),
                "mean_gt_area_pct": mean(by_id[k]["threshold_baseline"]["gt_area_pct"] for k in keys),
                **mae_columns(keys)} for (c, d), keys in sorted(types.items())]

    by_size = []
    for lo, hi, name in SIZE_BINS:
        keys = [k for k, v in defects.items() if lo <= v["threshold_baseline"]["gt_area_pct"] < hi]
        if keys:
            by_size.append({"size_bin": name, "images": len(keys), **mae_columns(keys)})

    by_detection = []
    for lo, hi, name in DETECTION_BINS:
        keys = [k for k, v in defects.items() if lo <= v["threshold_baseline"]["dice"] < hi]
        if not keys:
            continue
        row = {"baseline_detection": name, "images": len(keys),
               "baseline_dice": mean(by_id[k]["threshold_baseline"]["dice"] for k in keys)}
        for m in METHODS:
            if m == "threshold_baseline":
                continue
            row[f"{m}_mae_change_pp"] = mean(by_id[k][m]["area_error_pp"] - by_id[k]["threshold_baseline"]["area_error_pp"]
                                             for k in keys)
        for m in MASK_METHODS[1:]:
            row[f"{m}_dice_gain"] = mean(by_id[k][m]["dice"] - by_id[k]["threshold_baseline"]["dice"] for k in keys)
        by_detection.append(row)
    return by_type, by_size, by_detection


# figures

COLORS = {"threshold_baseline": "#7f8c9a", "area_regression_v0": "#e5c07b", "area_regression": "#d19a3a",
          "cnn_v1_heatmap": "#6fa8dc", "cnn_v2_heatmap_en0": "#2f6db5"}


def plot_metrics(summary, pooled, output):
    table = summary + pooled
    groups = CATEGORIES + ["pooled"]
    labels = [CATEGORY_NAMES.get(g, "Pooled") for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, metric, lo_key, hi_key, label, methods in [
        (axes[0], "area_mae_pp", "area_mae_ci_low", "area_mae_ci_high", "Area MAE (pp), 95% CI", list(METHODS)),
        (axes[1], "mean_dice_defective", "dice_ci_low", "dice_ci_high", "Mean Dice on defect images, 95% CI", MASK_METHODS),
    ]:
        x = np.arange(len(groups))
        width = 0.8 / len(methods)
        for j, method in enumerate(methods):
            rows = [next(r for r in table if r["category"] == g and r["method"] == method) for g in groups]
            values = np.array([r[metric] for r in rows])
            err = np.array([[v - r[lo_key] for v, r in zip(values, rows)], [r[hi_key] - v for v, r in zip(values, rows)]])
            ax.bar(x + (j - (len(methods) - 1) / 2) * width, values, width * 0.92, yerr=err, capsize=2,
                   color=COLORS[method], label=METHODS[method], error_kw={"elinewidth": 0.8})
        ax.set_xticks(x, labels)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    fig.savefig(output / "heldout_metrics.png", dpi=180)
    plt.close(fig)


def plot_scatter(rows, output):
    methods = ["threshold_baseline", "area_regression", "cnn_v1_heatmap", "cnn_v2_heatmap_en0"]
    markers = {"wood": "o", "tile": "s", "metal_nut": "^"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained", sharex=True, sharey=True)
    for ax, method in zip(axes, methods):
        for category in CATEGORIES:
            group = [r for r in rows if r["method"] == method and r["category"] == category]
            ax.scatter([r["gt_area_pct"] for r in group], [r["pred_area_pct"] for r in group], s=16,
                       marker=markers[category], color=COLORS[method], alpha=0.8, label=CATEGORY_NAMES[category],
                       edgecolors="white", linewidths=0.4)
        ax.plot([0, 70], [0, 70], color="#555", lw=0.8, ls="--")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(METHODS[method], fontsize=9)
        ax.set_xlabel("Annotated area (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted area (%)")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.savefig(output / "area_scatter.png", dpi=180)
    plt.close(fig)


def plot_cases(rows, masks_by_id, output):
    by_id = {}
    for row in rows:
        by_id.setdefault(row["image_id"], {})[row["method"]] = row
    defective = [k for k, v in by_id.items() if v["threshold_baseline"]["gt_area_pct"] > 0]
    cases = {}
    missed = [k for k in defective if by_id[k]["threshold_baseline"]["pred_area_pct"] == 0]
    if missed:
        cases[max(missed, key=lambda k: by_id[k]["cnn_v2_heatmap_en0"]["dice"])] = "Missed by the baseline"
    for title, selector in [
        ("Smallest defect", lambda k: by_id[k]["threshold_baseline"]["gt_area_pct"]),
        ("Largest CNN v2 area error", lambda k: -by_id[k]["cnn_v2_heatmap_en0"]["area_error_pp"]),
        ("Largest area-MLP error", lambda k: -by_id[k]["area_regression"]["area_error_pp"]),
    ]:
        remaining = [k for k in defective if k not in cases]
        if remaining:
            cases[min(remaining, key=selector)] = title
    case_rows = []
    fig, axes = plt.subplots(len(cases), 4, figsize=(9.2, 2.45 * len(cases)), squeeze=False, layout="constrained")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in
                        [("#29af9d", "Overlap"), ("#f7a844", "Missed"), ("#aa72e6", "Extra")]],
               loc="outside lower center", ncol=3, frameon=False)
    for i, (image_id, title) in enumerate(cases.items()):
        gt, *masks = masks_by_id[image_id]
        r = by_id[image_id]
        case_rows.append({"case": title, "image_id": image_id, "gt_area_pct": 100 * gt.mean(),
                          **{f"{m}_pred_area_pct": r[m]["pred_area_pct"] for m in METHODS},
                          **{f"{m}_dice": r[m]["dice"] for m in MASK_METHODS}})
        mlp = (f"area MLP {r['area_regression']['pred_area_pct']:.2f}% "
               f"(original {r['area_regression_v0']['pred_area_pct']:.2f}%)")
        for j, (name, pred) in enumerate(zip(("Ground truth", "Dinomaly threshold", "CNN v1", "CNN v2"), (gt, *masks))):
            canvas = np.full((*gt.shape, 3), 0.94)
            canvas[pred & gt] = (0.16, 0.69, 0.62)
            canvas[gt & ~pred] = (0.97, 0.66, 0.27)
            canvas[pred & ~gt] = (0.67, 0.45, 0.90)
            ax = axes[i, j]
            ax.imshow(canvas, interpolation="nearest")
            ax.set_axis_off()
            if j == 0:
                ax.set_title(f"{title}: {image_id.replace('/test/', ' ')}\n{name}", fontsize=7.5, loc="left")
            else:
                ax.set_title(name, fontsize=8)
            text = f"{100 * pred.mean():.2f}% area" + (f"\n{mlp}" if j == 0 else "")
            ax.text(0.5, -0.03, text, ha="center", va="top", fontsize=7, transform=ax.transAxes)
    fig.savefig(output / "failure_cases.png", dpi=180)
    plt.close(fig)
    write_csv(output / "selected_cases.csv", case_rows)


# main

def check_upstream(summary, reference):
    for row in summary:
        if row["method"] not in MASK_METHODS:
            continue
        key = row["category"], row["method"]
        for field in ("test_images", "area_mae_pp", "mean_dice_defective",
                      "normal_images_flagged", "defective_images_missed"):
            if not math.isclose(float(reference[key][field]), float(row[field]), abs_tol=1e-5):
                raise ValueError(f"Recomputed result differs from repository export: {key}, {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(".runs/evaluation"))
    parser.add_argument("--seed", type=int, default=42, help="first seed; the MLP ensemble uses --seeds consecutive seeds")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=300)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--match-iou", type=float, default=0.1, help="minimum pixel IoU for a region match")
    parser.add_argument("--baseline", type=Path, help="Baseline threshold summary CSV")
    args = parser.parse_args()
    repo = args.repo.resolve()
    from refinement.dataset import HeatmapDataset
    from refinement.plot_cases import collect_masks

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    baseline_thresholds = {r["Category"]: float(r["Threshold"])
                           for r in read_csv(args.baseline or repo / "results/baseline/baseline_summary.csv")}
    reference = {(r["category"], r["method"]): r for r in read_csv(repo / "results/refinement/mvtec_heldout_comparison.csv")}
    seeds = list(range(args.seed, args.seed + args.seeds))
    all_rows, training_rows, masks_by_id, thresholds = [], [], {}, {}
    for category in CATEGORIES:
        batch_dir = repo / "data" / category
        train = HeatmapDataset(batch_dir, "train", category=category)
        val = HeatmapDataset(batch_dir, "val", category=category)
        test = HeatmapDataset(batch_dir, "test", category=category)
        threshold = baseline_thresholds[category]

        # The original configuration, kept as an ablation: 8 quantile features,
        # one seed, 300 epochs.
        original = AreaRegressor(train, val, threshold, False, [args.seed], 300, 300)
        # Candidate improved configurations; the one with the lowest validation
        # MAE is used. Test data plays no part in this choice.
        candidates = {name: AreaRegressor(train, val, threshold, extended, seeds, args.max_epochs, args.patience)
                      for name, extended in (("percentiles", False), ("percentiles+threshold_fractions", True))}
        chosen = min(candidates, key=lambda n: candidates[n].val_mae)
        for name, model in [("original: percentiles / 1 seed / 300 epochs", original),
                            *[(f"{n} ensemble", m) for n, m in candidates.items()]]:
            for run in model.runs:
                training_rows.append({"category": category, "configuration": name, "train_images": len(train),
                                      "val_images": len(val), **run, "ensemble_validation_mae_pp": model.val_mae,
                                      "selected": name == f"{chosen} ensemble"})

        test_ids = {s["image_id"] for s in test.samples}
        masks = collect_masks(repo, category, test_ids, threshold)
        masks_by_id.update(masks)
        predictions = {"area_regression_v0": original.predict(test), "area_regression": candidates[chosen].predict(test)}
        thresholds[category] = {"threshold_baseline": threshold}
        for method, ckpt in (("cnn_v1_heatmap", 1), ("cnn_v2_heatmap_en0", 2)):
            thresholds[category][method] = torch.load(repo / "results/refinement" / f"{category}_cnn_v{ckpt}.pt", map_location="cpu",
                                                      weights_only=True)["validation"]["threshold"]
        for sample in test.samples:
            image_id = sample["image_id"]
            gt, *preds = masks[image_id]
            gt_pct = 100 * gt.mean()
            base = {"category": category, "image_id": image_id, "defect_category": sample["defect_category"],
                    "gt_area_pct": gt_pct}
            for method, pred in zip(MASK_METHODS, preds):
                total = gt.sum() + pred.sum()
                dice = (2 * np.count_nonzero(gt & pred) / total if total else 1.0) if sample["defect_category"] != "good" else ""
                all_rows.append({**base, "method": method, "pred_area_pct": 100 * pred.mean(),
                                 "area_error_pp": 100 * abs(pred.mean() - gt.mean()), "dice": dice})
            for method, by_id in predictions.items():
                all_rows.append({**base, "method": method, "pred_area_pct": by_id[image_id],
                                 "area_error_pp": abs(by_id[image_id] - gt_pct), "dice": ""})

    all_rows.sort(key=lambda r: (CATEGORIES.index(r["category"]), r["image_id"], list(METHODS).index(r["method"])))
    summary, pooled = summarize(all_rows, thresholds, args.bootstrap)
    check_upstream(summary, reference)
    categories_by_id = {r["image_id"]: r["defect_category"] for r in all_rows}
    loc_summary, loc_regions = localization(masks_by_id, categories_by_id, args.match_iou)
    by_type, by_size, by_detection = breakdowns(all_rows)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "heldout_comparison.csv", summary)
    write_csv(out / "heldout_pooled.csv", pooled)
    write_csv(out / "paired_differences.csv", paired_differences(all_rows, args.bootstrap))
    write_csv(out / "heldout_per_image.csv", all_rows)
    write_csv(out / "area_regression_training.csv", training_rows)
    write_csv(out / "localization_summary.csv", loc_summary)
    write_csv(out / "localization_regions.csv", loc_regions)
    write_csv(out / "breakdown_defect_type.csv", by_type)
    write_csv(out / "breakdown_size.csv", by_size)
    write_csv(out / "breakdown_detection.csv", by_detection)
    plot_metrics(summary, pooled, out)
    plot_scatter(all_rows, out)
    plot_cases(all_rows, masks_by_id, out)
    for row in summary + pooled:
        print(f"{row['category']:10} {row['method']:20} MAE {row['area_mae_pp']:.3f} pp "
              f"[{row['area_mae_ci_low']:.2f}, {row['area_mae_ci_high']:.2f}]")


if __name__ == "__main__":
    main()
