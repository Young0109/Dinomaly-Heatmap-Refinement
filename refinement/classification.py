"""Classify defects from annotated regions, predicted regions or whole images."""
import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from refinement.paths import CATEGORIES, CATEGORY_NAMES, split_rows

SETTINGS = ["gt_region", "cnn_v2_region", "whole_image"]
SETTING_NAMES = {"gt_region": "Annotated region", "cnn_v2_region": "CNN v2 region", "whole_image": "Whole image"}
MODELS = ["majority", "geometry", "linear_probe", "transformer"]
MODEL_NAMES = {"majority": "Majority class", "geometry": "Shape + heatmap (no ViT)",
               "linear_probe": "ViT linear probe", "transformer": "ViT + Transformer head"}
GRID, PATCH = 28, 14


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# data

def coverage(mask):
    """Share of each 14 x 14 patch covered by the mask, on the 28 x 28 token grid."""
    return mask.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).astype(np.float32)


@torch.inference_mode()
def load_category(repo, category):
    from refinement.evaluate_cnn import load_refiner
    batch_dir = repo / "data" / category
    rows = [r for r in split_rows(batch_dir, category) if r["defect_category"] != "good"]
    model, threshold = load_refiner(repo / "results/refinement" / f"{category}_cnn_v2.pt", category)
    items = []
    for r in sorted(rows, key=lambda r: r["image_id"]):
        heatmap = np.load(batch_dir / r["heatmap_path"]).astype(np.float32)
        mask = np.load(batch_dir / r["mask_path"]) > 0
        en0 = np.load(batch_dir / r["en0_path"]).astype(np.float32)
        h = torch.from_numpy(heatmap)[None, None]
        pred = (model(h, torch.from_numpy(en0)[None]).sigmoid()[0, 0] > threshold).numpy()
        items.append({"image_id": r["image_id"], "label": r["defect_category"], "split": r["split"],
                      "tokens": en0.reshape(768, -1).T.copy(), "heatmap": heatmap,
                      "pooled": en0.reshape(768, GRID // 2, 2, GRID // 2, 2).mean(axis=(2, 4)).reshape(768, -1).T.copy(), "gt": mask, "cnn_v2": pred,
                      "cov": {"gt_region": coverage(mask), "cnn_v2_region": coverage(pred),
                              "whole_image": np.ones((GRID, GRID), np.float32)}})
    return items


def region_mask(item, setting):
    return {"gt_region": item["gt"], "cnn_v2_region": item["cnn_v2"]}.get(setting, np.ones_like(item["gt"]))


def geometry_features(item, setting):
    mask = region_mask(item, setting)
    if not mask.any():
        mask = np.ones_like(mask)
    heat = item["heatmap"]
    ys, xs = np.nonzero(mask)
    h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
    _, n_parts = ndimage.label(mask, structure=np.ones((3, 3)))
    cov = np.cov(np.stack([xs, ys])) if len(xs) > 1 else np.eye(2)
    eig = np.sort(np.linalg.eigvalsh(cov))
    return [100 * mask.mean(), math.log1p(n_parts), h / 392, w / 392, math.log(max(h, w) / min(h, w)),
            mask.sum() / (h * w), math.log((eig[1] + 1) / (eig[0] + 1)), xs.mean() / 392, ys.mean() / 392,
            heat[mask].mean(), heat[mask].max(), np.percentile(heat[mask], 90), heat.mean()]


def pooled_tokens(item, setting):
    cov = item["cov"][setting].ravel()
    if cov.sum() == 0:
        cov = np.ones_like(cov)
    return (item["tokens"] * cov[:, None]).sum(0) / cov.sum()


# For the whole image the Transformer sees 2 x 2-averaged tokens (196 instead of 784),
# which keeps attention cheap on a CPU. Each pooled token takes the position of its
# top-left patch.
WHOLE_INDEX = np.array([2 * r * GRID + 2 * c for r in range(GRID // 2) for c in range(GRID // 2)])


def token_set(item, setting):
    if setting == "whole_image":
        return item["pooled"], WHOLE_INDEX, np.ones(len(WHOLE_INDEX), np.float32)
    cov = item["cov"][setting].ravel()
    index = np.nonzero(cov > 0)[0]
    if len(index) == 0:
        index = np.arange(GRID * GRID)
        cov = np.ones_like(cov)
    return item["tokens"][index], index, cov[index]


# models

def logistic(train_x, train_y, seed):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    n_splits = max(2, min(3, np.bincount(np.unique(train_y, return_inverse=True)[1]).min()))
    search = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]},
                          cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed), scoring="f1_macro")
    return search.fit(train_x, train_y)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):
        y = self.norm1(x)
        y, weights = self.attn(y, y, y, key_padding_mask=pad, need_weights=True, average_attn_weights=True)
        x = x + self.drop(y)
        return x + self.drop(self.mlp(self.norm2(x))), weights


class TokenTransformer(nn.Module):
    """[CLS] + region tokens -> 2 pre-norm Transformer blocks -> linear classifier."""

    def __init__(self, n_classes, dim=128, heads=4, depth=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim))
        self.pos = nn.Parameter(torch.zeros(GRID * GRID, dim))
        self.cov = nn.Linear(1, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_classes))

    def forward(self, tokens, index, cov, pad, return_attention=False):
        x = self.inp(tokens) + self.pos[index] + self.cov(cov[..., None])
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        pad = torch.cat([torch.zeros(len(pad), 1, dtype=torch.bool), pad], 1)
        for block in self.blocks:
            x, weights = block(x, pad)
        logits = self.head(x[:, 0])
        return (logits, weights[:, 0, 1:]) if return_attention else logits


def collate(sets, drop=0.0, rng=None):
    if drop and rng is not None:
        kept = []
        for tokens, index, cov in sets:
            keep = rng.random(len(index)) >= drop
            if keep.sum() == 0:
                keep[rng.integers(len(index))] = True
            kept.append((tokens[keep], index[keep], cov[keep]))
        sets = kept
    n = max(len(s[1]) for s in sets)
    tokens = torch.zeros(len(sets), n, 768)
    index = torch.zeros(len(sets), n, dtype=torch.long)
    cov = torch.zeros(len(sets), n)
    pad = torch.ones(len(sets), n, dtype=torch.bool)
    for i, (t, idx, c) in enumerate(sets):
        tokens[i, :len(idx)] = torch.from_numpy(t)
        index[i, :len(idx)] = torch.from_numpy(idx)
        cov[i, :len(idx)] = torch.from_numpy(c)
        pad[i, :len(idx)] = False
    return tokens, index, cov, pad


def train_transformer(train_sets, train_y, n_classes, seed, max_epochs, patience):
    """Hold out 20% of the training fold (stratified) to pick the epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_i, val_i = train_test_split(np.arange(len(train_y)), test_size=0.2, stratify=train_y, random_state=seed)
    model = TokenTransformer(n_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    val_batch = collate([train_sets[i] for i in val_i])
    val_y = torch.tensor(train_y[val_i])
    best, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(fit_i)
        for start in range(0, len(order), 16):
            chunk = order[start:start + 16]
            optimizer.zero_grad()
            logits = model(*collate([train_sets[i] for i in chunk], drop=0.2, rng=rng))
            criterion(logits, torch.tensor(train_y[chunk])).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.cross_entropy(model(*val_batch), val_y).item()
        if loss < best - 1e-4:
            best, best_epoch = loss, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch


@torch.inference_mode()
def transformer_proba(models, sets):
    probs = []
    for start in range(0, len(sets), 32):
        batch = collate(sets[start:start + 32])
        probs.append(torch.stack([m(*batch).softmax(-1) for m in models]).mean(0))
    return torch.cat(probs).numpy()


# evaluation

def bootstrap(correct_by_cat, labels_by_cat, preds_by_cat, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n_boot):
        c, y, p = [], [], []
        for cc, yy, pp in zip(correct_by_cat, labels_by_cat, preds_by_cat):
            i = rng.integers(0, len(cc), len(cc))
            c.append(cc[i]); y.append(yy[i]); p.append(pp[i])
        acc.append(np.concatenate(c).mean())
        if len(correct_by_cat) == 1:
            f1.append(f1_score(y[0], p[0], average="macro", zero_division=0))
        else:
            f1.append(np.mean([f1_score(a, b, average="macro", zero_division=0) for a, b in zip(y, p)]))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def summarize(per_image, n_boot):
    rows = []
    for subset in ("all", "heldout_split"):
        for setting in SETTINGS:
            if setting == "cnn_v2_region" and subset == "all":
                continue
            for model in MODELS:
                parts = []
                for category in CATEGORIES + ["pooled"]:
                    cats = CATEGORIES if category == "pooled" else [category]
                    groups = [[r for r in per_image if r["category"] == c and r["setting"] == setting and r["model"] == model
                               and (subset == "all" or r["split"] != "train")] for c in cats]
                    if not all(groups):
                        continue
                    y = [np.array([r["label"] for r in g]) for g in groups]
                    p = [np.array([r["prediction"] for r in g]) for g in groups]
                    correct = [a == b for a, b in zip(y, p)]
                    (alo, ahi), (flo, fhi) = bootstrap(correct, y, p, n_boot)
                    macro = np.mean([f1_score(a, b, average="macro", zero_division=0) for a, b in zip(y, p)])
                    rows.append({"eval_images": subset, "setting": setting, "model": model, "category": category,
                                 "images": sum(map(len, y)), "classes": sum(len(set(a)) for a in y),
                                 "accuracy": float(np.concatenate(correct).mean()), "accuracy_ci_low": alo,
                                 "accuracy_ci_high": ahi, "macro_f1": float(macro), "macro_f1_ci_low": flo,
                                 "macro_f1_ci_high": fhi})
    return rows


# figures

def plot_confusions(per_image, classes, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8), layout="constrained")
    for row, setting in enumerate(["gt_region", "whole_image"]):
        for ax, category in zip(axes[row], CATEGORIES):
            rows = [r for r in per_image if r["category"] == category and r["setting"] == setting and r["model"] == "transformer"]
            labels = classes[category]
            cm = confusion_matrix([r["label"] for r in rows], [r["prediction"] for r in rows], labels=labels)
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                            color="white" if cm[i, j] > 0.6 * cm[i].sum() else "#17253a")
            names = [l.replace("_", " ") for l in labels]
            ax.set_xticks(range(len(labels)), names, rotation=35, ha="right", fontsize=8)
            ax.set_yticks(range(len(labels)), names, fontsize=8)
            acc = np.mean([r["label"] == r["prediction"] for r in rows])
            ax.set_title(f"{CATEGORY_NAMES[category]} · {SETTING_NAMES[setting]} · acc {acc:.2f}", fontsize=9)
            ax.set_xlabel("Predicted", fontsize=8)
            ax.set_ylabel("Annotated", fontsize=8)
    fig.savefig(output / "confusion_matrices.png", dpi=170)
    plt.close(fig)


def plot_accuracy(summary, output):
    rows = [r for r in summary if r["eval_images"] == "all"]
    groups = CATEGORIES + ["pooled"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained", sharey=True)
    colors = {"majority": "#c9ced6", "geometry": "#e0b25c", "linear_probe": "#7fb0e0", "transformer": "#2f6db5"}
    for ax, setting in zip(axes, ["gt_region", "whole_image"]):
        x = np.arange(len(groups))
        for j, model in enumerate(MODELS):
            sel = [next(r for r in rows if r["setting"] == setting and r["model"] == model and r["category"] == g) for g in groups]
            v = np.array([r["macro_f1"] for r in sel])
            err = np.array([v - [r["macro_f1_ci_low"] for r in sel], [r["macro_f1_ci_high"] for r in sel] - v])
            ax.bar(x + (j - 1.5) * 0.2, v, 0.18, yerr=err, capsize=2, color=colors[model], label=MODEL_NAMES[model],
                   error_kw={"elinewidth": 0.8})
        ax.set_xticks(x, [CATEGORY_NAMES.get(g, "Pooled") for g in groups])
        ax.set_title(SETTING_NAMES[setting], fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro F1 (5-fold CV), 95% CI")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(output / "classification_f1.png", dpi=180)
    plt.close(fig)


def plot_attention(examples, output):
    fig, axes = plt.subplots(2, len(examples), figsize=(2.3 * len(examples), 5.0), layout="constrained", squeeze=False)
    for j, ex in enumerate(examples):
        axes[0, j].imshow(ex["heatmap"], cmap="inferno")
        axes[0, j].contour(ex["gt"], levels=[0.5], colors="#27d3c0", linewidths=0.8)
        axes[0, j].set_title(f"{ex['image_id'].replace('/test/', ' ')}\ntrue {ex['label']} · pred {ex['prediction']}",
                             fontsize=7.5, color="#17253a" if ex["label"] == ex["prediction"] else "#b3261e")
        side = int(round(math.sqrt(len(ex["attention"]))))
        att = ex["attention"].reshape(side, side)
        axes[1, j].imshow(np.kron(att, np.ones((392 // side, 392 // side))), cmap="viridis")
        axes[1, j].contour(ex["gt"], levels=[0.5], colors="white", linewidths=0.6)
        for a in axes[:, j]:
            a.set_axis_off()
    axes[0, 0].text(-0.08, 0.5, "Heatmap + annotation", rotation=90, va="center", ha="right", fontsize=8,
                    transform=axes[0, 0].transAxes)
    axes[1, 0].text(-0.08, 0.5, "[CLS] attention (whole image)", rotation=90, va="center", ha="right", fontsize=8,
                    transform=axes[1, 0].transAxes)
    fig.savefig(output / "attention_examples.png", dpi=170)
    plt.close(fig)


# main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(".runs/classification"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3, help="Transformer seeds per fold (ensembled)")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    repo = args.repo.resolve()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(0)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    per_image, training, classes, attention_pool, attention_rows = [], [], {}, [], []
    for category in CATEGORIES:
        t0 = time.time()
        items = load_category(repo, category)
        labels = np.array([it["label"] for it in items])
        classes[category] = sorted(set(labels))
        y = np.array([classes[category].index(l) for l in labels])
        folds = StratifiedKFold(args.folds, shuffle=True, random_state=0)
        for fold, (tr, te) in enumerate(folds.split(np.zeros(len(y)), y)):
            # Classifiers are trained on annotated regions (or the whole image for that setting).
            for setting in SETTINGS:
                train_setting = "whole_image" if setting == "whole_image" else "gt_region"
                majority = np.bincount(y[tr]).argmax()
                geo = logistic(np.array([geometry_features(items[i], train_setting) for i in tr]), y[tr], fold)
                lin = logistic(np.array([pooled_tokens(items[i], train_setting) for i in tr]), y[tr], fold)
                predictions = {
                    "majority": np.full(len(te), majority),
                    "geometry": geo.predict(np.array([geometry_features(items[i], setting) for i in te])),
                    "linear_probe": lin.predict(np.array([pooled_tokens(items[i], setting) for i in te])),
                }
                training.append({"category": category, "fold": fold, "setting": setting, "model": "geometry",
                                 "chosen_C": geo.best_params_["logisticregression__C"]})
                training.append({"category": category, "fold": fold, "setting": setting, "model": "linear_probe",
                                 "chosen_C": lin.best_params_["logisticregression__C"]})
                if setting != "cnn_v2_region":
                    train_sets = [token_set(items[i], train_setting) for i in tr]
                    models = []
                    for s in range(args.seeds):
                        m, epoch = train_transformer(train_sets, y[tr], len(classes[category]), 1000 * fold + s,
                                                     args.max_epochs, args.patience)
                        models.append(m)
                        training.append({"category": category, "fold": fold, "setting": setting,
                                         "model": "transformer", "seed": 1000 * fold + s, "best_epoch": epoch})
                    trained = models
                    if setting == "gt_region":
                        gt_models = models
                else:
                    trained = gt_models  # same fold's annotated-region Transformer, applied to CNN v2 regions
                test_sets = [token_set(items[i], setting) for i in te]
                predictions["transformer"] = transformer_proba(trained, test_sets).argmax(1)
                if setting == "whole_image":
                    with torch.inference_mode():
                        for k, i in enumerate(te):
                            batch = collate([test_sets[k]])
                            att = torch.stack([m(*batch, return_attention=True)[1][0] for m in trained]).mean(0).numpy()
                            inside = items[i]["cov"]["gt_region"].reshape(GRID // 2, 2, GRID // 2, 2).max(axis=(1, 3)).ravel() > 0
                            attention_rows.append({
                                "category": category, "image_id": items[i]["image_id"], "label": items[i]["label"],
                                "prediction": classes[category][predictions["transformer"][k]],
                                "attention_in_defect": float(att[inside].sum()),
                                "defect_token_share": float(inside.mean()),
                                "attention_lift": float(att[inside].sum() / inside.mean())})
                            attention_pool.append({**{key: items[i][key] for key in ("image_id", "label", "heatmap", "gt")},
                                                   "category": category, "index": test_sets[k][1], "attention": att,
                                                   "prediction": classes[category][predictions["transformer"][k]]})
                for model, pred in predictions.items():
                    for k, i in enumerate(te):
                        per_image.append({"category": category, "image_id": items[i]["image_id"],
                                          "split": items[i]["split"], "fold": fold, "setting": setting, "model": model,
                                          "label": items[i]["label"], "prediction": classes[category][pred[k]],
                                          "gt_area_pct": 100 * items[i]["gt"].mean(),
                                          "cnn_v2_area_pct": 100 * items[i]["cnn_v2"].mean()})
        print(f"{category}: {len(items)} defect images, {len(classes[category])} classes, {time.time() - t0:.0f}s", flush=True)

    summary = summarize(per_image, args.bootstrap)
    write_csv(out / "classification_summary.csv", summary)
    write_csv(out / "classification_per_image.csv", per_image)
    write_csv(out / "classification_training.csv", training)
    write_csv(out / "attention_whole_image.csv", attention_rows)
    plot_confusions(per_image, classes, out)
    plot_accuracy(summary, out)
    # One correct and one wrong whole-image example per category where possible.
    examples = []
    for category in CATEGORIES:
        pool = sorted((a for a in attention_pool if a["category"] == category), key=lambda a: a["image_id"])
        right = [a for a in pool if a["label"] == a["prediction"]]
        wrong = [a for a in pool if a["label"] != a["prediction"]]
        examples += right[:1] + (wrong[:1] if wrong else right[1:2])
    plot_attention(examples, out)
    for r in summary:
        if r["category"] == "pooled":
            print(f"{r['eval_images']:13} {r['setting']:14} {r['model']:13} acc {r['accuracy']:.3f} "
                  f"[{r['accuracy_ci_low']:.2f},{r['accuracy_ci_high']:.2f}] macroF1 {r['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
