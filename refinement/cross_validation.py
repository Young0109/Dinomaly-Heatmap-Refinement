"""Generate out-of-fold predictions for reliability analysis."""
import argparse
import copy
import csv
import time
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch.utils.data import DataLoader, Dataset

from refinement.paths import CATEGORIES, read_csv, split_rows

EIGHT = np.ones((3, 3), dtype=bool)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Items(Dataset):
    """Same sample format as HeatmapDataset, from items in memory."""

    def __init__(self, items, features):
        self.items, self.features = items, features

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        sample = {"heatmap": it["heatmap_t"], "mask": it["mask_t"], "image_id": it["image_id"],
                  "defect_category": it["label"]}
        if self.features:
            sample["features"] = it["en0_t"]
        return sample


def load(repo, category):
    batch = repo / "data" / category
    items = []
    for r in sorted(split_rows(batch, category), key=lambda r: r["image_id"]):
        heat = np.load(batch / r["heatmap_path"]).astype(np.float32)
        mask = np.load(batch / r["mask_path"]) > 0
        en0 = np.load(batch / r["en0_path"]).astype(np.float32)
        items.append({"image_id": r["image_id"], "label": r["defect_category"], "split": r["split"],
                      "heatmap": heat, "mask": mask,
                      "heatmap_t": torch.from_numpy(heat)[None], "mask_t": torch.from_numpy(mask.astype(np.float32))[None],
                      "en0_t": torch.from_numpy(en0)})
    return items


def train_refiner(train_items, val_items, features, epochs, seed=42):
    """The recipe of train_cnn.py: Adam 3e-3, batch 4, BCE + Dice, best epoch by
    (validation area MAE, false alarms, -Dice), threshold chosen on validation."""
    from refinement.train_cnn import HeatmapRefiner, mask_loss, select_threshold, validation_arrays
    torch.manual_seed(seed)
    stack = torch.stack([it["heatmap_t"] for it in train_items])
    model = HeatmapRefiner(stack.mean().item(), max(stack.std(unbiased=False).item(), 1e-6), 8 if features else 0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    train_loader = DataLoader(Items(train_items, features), batch_size=4, shuffle=True)
    val_loader = DataLoader(Items(val_items, features), batch_size=4)
    best_key, best = (float("inf"),) * 3, None
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            mask_loss(model(batch["heatmap"], batch.get("features")), batch["mask"]).backward()
            optimizer.step()
        metrics = select_threshold(*validation_arrays(val_loader, model))
        key = (metrics["area_mae_pp"], metrics["false_alarms"], -metrics["defect_dice"])
        if key < best_key:
            best_key, best = key, (copy.deepcopy(model.state_dict()), metrics["threshold"])
    model.load_state_dict(best[0])
    return model.eval(), best[1]


def mask_stats(mask, prefix):
    labels, n = ndimage.label(mask, structure=EIGHT)
    sizes = np.bincount(labels.ravel())[1:] if n else np.array([0])
    return {f"{prefix}_area_pct": 100 * mask.mean(), f"{prefix}_components": n,
            f"{prefix}_largest_share": float(sizes.max() / max(sizes.sum(), 1))}


def run_category(repo, category, folds, epochs, seeds):
    from refinement.evaluation import AreaRegressor
    from refinement.train_cnn import select_threshold, validation_arrays
    from refinement.classification import coverage, logistic, pooled_tokens
    items = load(repo, category)
    labels = np.array([it["label"] for it in items])
    rows = []
    outer = StratifiedKFold(folds, shuffle=True, random_state=0)
    for fold, (train_idx, test_idx) in enumerate(outer.split(np.zeros(len(items)), labels)):
        t0 = time.time()
        fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, stratify=labels[train_idx], random_state=fold)
        fit, val, test = ([items[i] for i in idx] for idx in (fit_idx, val_idx, test_idx))

        baseline_t = select_threshold(*validation_arrays(DataLoader(Items(val, False), batch_size=4)))["threshold"]
        candidates = [AreaRegressor(Items(fit, False), Items(val, False), baseline_t, ext, seeds, 3000, 300)
                      for ext in (False, True)]
        mlp = min(candidates, key=lambda m: m.val_mae)
        mlp_pred = mlp.predict(Items(test, False))
        v1, t1 = train_refiner(fit, val, False, epochs)
        v2, t2 = train_refiner(fit, val, True, epochs)

        # Linear probe, trained on annotated regions of all training-fold defects.
        defects = [items[i] for i in train_idx if items[i]["label"] != "good"]
        for it in defects:
            it.setdefault("tokens", it["en0_t"].numpy().reshape(768, -1).T)
            it.setdefault("cov", {})["gt_region"] = coverage(it["mask"])
        classes = sorted({it["label"] for it in defects})
        probe = logistic(np.array([pooled_tokens(it, "gt_region") for it in defects]),
                         np.array([classes.index(it["label"]) for it in defects]), fold)

        with torch.inference_mode():
            for it in test:
                h, f = it["heatmap_t"][None], it["en0_t"][None]
                p1 = v1(h).sigmoid()[0, 0].numpy()
                p2 = v2(h, f).sigmoid()[0, 0].numpy()
                masks = {"baseline": it["heatmap"] > baseline_t, "v1": p1 > t1, "v2": p2 > t2}
                it.setdefault("tokens", it["en0_t"].numpy().reshape(768, -1).T)
                it.setdefault("cov", {})["cnn_v2_region"] = coverage(masks["v2"])
                proba = probe.predict_proba(pooled_tokens(it, "cnn_v2_region")[None])[0]
                order = np.argsort(proba)[::-1]
                heat = it["heatmap"]
                gt = it["mask"]
                inter = np.count_nonzero(masks["v2"] & gt)
                total = masks["v2"].sum() + gt.sum()
                row = {"category": category, "image_id": it["image_id"], "label": it["label"],
                       "official_split": it["split"], "fold": fold,
                       "gt_area_pct": 100 * gt.mean(),
                       "threshold_baseline_threshold": baseline_t, "cnn_v1_threshold": t1, "cnn_v2_threshold": t2,
                       "area_regression_area_pct": mlp_pred[it["image_id"]],
                       "heatmap_mean": float(heat.mean()), "heatmap_max": float(heat.max()),
                       "heatmap_p99": float(np.percentile(heat, 99)),
                       # Pixels whose CNN v2 probability lies within 0.1 of its threshold: an
                       # uncertain border, relative to the predicted area.
                       "cnn_v2_uncertain_pct": 100 * float(np.mean(np.abs(p2 - t2) < 0.1)),
                       "cnn_v2_mean_prob_in_mask": float(p2[masks["v2"]].mean()) if masks["v2"].any() else 0.0,
                       "cnn_v2_dice": (2 * inter / total if total else 1.0) if it["label"] != "good" else "",
                       "type_prediction": classes[order[0]] if it["label"] != "good" or masks["v2"].any() else "",
                       "type_p_max": float(proba[order[0]]), "type_margin": float(proba[order[0]] - proba[order[1]]),
                       "type_entropy": float(-(proba * np.log(proba + 1e-12)).sum()), "type_classes": len(classes)}
                for name, m in (("threshold_baseline", masks["baseline"]), ("cnn_v1", masks["v1"]), ("cnn_v2", masks["v2"])):
                    row.update(mask_stats(m, name))
                rows.append(row)
        print(f"  {category} fold {fold}: {len(test)} images, {time.time() - t0:.0f}s", flush=True)
    return rows


def summary(rows, repo, comparison=None):
    official = {(r["category"], r["method"]): r for r in read_csv(comparison or repo / "results/evaluation/heldout_comparison.csv")}
    out = []
    names = {"threshold_baseline": "threshold_baseline_area_pct", "area_regression": "area_regression_area_pct",
             "cnn_v1_heatmap": "cnn_v1_area_pct", "cnn_v2_heatmap_en0": "cnn_v2_area_pct"}
    present = [c for c in CATEGORIES if any(r["category"] == c for r in rows)]
    for category in present + ["pooled"]:
        group = [r for r in rows if category in ("pooled", r["category"])]
        for method, key in names.items():
            entry = {"category": category, "method": method, "images": len(group),
                     "cv_area_mae_pp": mean(abs(r[key] - r["gt_area_pct"]) for r in group)}
            if category != "pooled":
                entry["official_test_area_mae_pp"] = float(official[(category, method)]["area_mae_pp"])
            out.append(entry)
        defects = [r for r in group if r["label"] != "good"]
        out.append({"category": category, "method": "cnn_v2_dice", "images": len(defects),
                    "cv_area_mae_pp": mean(r["cnn_v2_dice"] for r in defects)})
        out.append({"category": category, "method": "type_accuracy_on_cnn_v2_region", "images": len(defects),
                    "cv_area_mae_pp": mean(r["type_prediction"] == r["label"] for r in defects)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(".runs/reliability"))
    parser.add_argument("--comparison", type=Path, help="Optional held-out comparison CSV")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12, help="CNN epochs, as in train_cnn.py")
    parser.add_argument("--seeds", type=int, default=5, help="area-MLP ensemble size")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    args = parser.parse_args()
    repo = args.repo.resolve()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for category in args.categories:
        rows += run_category(repo, category, args.folds, args.epochs, list(range(42, 42 + args.seeds)))
        write_csv(args.out / "pipeline_oof.csv", rows)
    write_csv(args.out / "pipeline_cv_summary.csv", summary(rows, repo, args.comparison))


if __name__ == "__main__":
    main()
