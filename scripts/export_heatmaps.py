"""Export smoothed Dinomaly maps, encoder features and aligned MVTec masks.

Run with a category and either trial (one annotated example) or full (all samples).
"""
import os
import sys
import time
import csv
import traceback

ROOT = os.path.abspath(os.path.expanduser(os.environ.get(
    "DINOMALY_PROJECT_ROOT", os.path.join(os.path.dirname(__file__), "..")
)))
DINOMALY = os.path.join(ROOT, "Dinomaly")
CKPT = os.path.join(ROOT, "weights", "mvtec_vitb_it20k.pth")
DATA = os.path.join(ROOT, "mvtec_anomaly_detection")

CLS = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "full"
assert MODE in ("trial", "full")
OUT = os.path.join(ROOT, "data", CLS)

os.chdir(DINOMALY)
sys.path.insert(0, DINOMALY)

import numpy as np
import torch
import torch.nn as nn
from functools import partial
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import vit_encoder
from models.uad import ViTill
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from utils import get_gaussian_kernel, cal_anomaly_maps
from dataset import get_data_transforms

# ---- Dinomaly-B (MVTec AD, 448 → 392) ----
encoder = vit_encoder.load("dinov2reg_vit_base_14")
bn = nn.ModuleList([bMlp(768, 3072, 768, drop=0.2)])
dec = nn.ModuleList([VitBlock(dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-8),
                              attn=LinearAttention2) for _ in range(8)])
model = ViTill(encoder=encoder, bottleneck=bn, decoder=dec,
               target_layers=[2, 3, 4, 5, 6, 7, 8, 9], mask_neighbor_size=0,
               fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
               fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]])
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True), strict=True)
model.eval().to("mps")
device = torch.device("mps")
gauss = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)

data_transform, _ = get_data_transforms(448, 392)
mask_transform = transforms.Compose([
    transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(392),
    transforms.ToTensor()])

test_root = os.path.join(DATA, CLS, "test")
gt_root = os.path.join(DATA, CLS, "ground_truth")
MEAN = np.array([0.485, 0.456, 0.406])[None, None, :]
STD = np.array([0.229, 0.224, 0.225])[None, None, :]


def infer_one(img_path):
    img_pil = Image.open(img_path).convert("RGB")
    x = data_transform(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        en, de = model(x)
        amap_raw, _ = cal_anomaly_maps(en, de, 392)
        amap = gauss(amap_raw)
    hm = amap[0, 0].float().cpu().numpy()
    en0 = en[0][0].float().cpu().numpy()
    crop_vis = np.clip(x[0].cpu().numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)
    score = float(np.sort(hm.ravel())[::-1][:int(hm.size * 0.01)].mean())
    return img_pil, hm, en0, crop_vis, score


def load_mask(cat, stem):
    mp = os.path.join(gt_root, cat, stem + "_mask.png")
    if not os.path.isfile(mp):
        return None, mp
    m = mask_transform(Image.open(mp).convert("L"))[0].numpy().astype(np.float32)
    return m, mp


def make_figure(crop_vis, hm, mask_np, img_id, score, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    axes[0].imshow(crop_vis)
    axes[0].set_title(f"cropped input 392x392\n{img_id}")
    h = axes[1].imshow(hm, cmap="jet", vmin=hm.min(), vmax=hm.max())
    axes[1].set_title(f"anomaly heatmap 392x392\n(Gaussian k5 s4, top-1% score={score:.4f})")
    fig.colorbar(h, ax=axes[1], fraction=0.046)
    axes[2].imshow(mask_np, cmap="gray")
    axes[2].set_title(f"human mask 392x392\n(nearest, positive px={int(mask_np.sum())})")
    axes[0].axis("off")
    for a in axes[1:]:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ================= TRIAL =================
if MODE == "trial":
    os.makedirs(OUT, exist_ok=True)
    cat = img = None
    for c in sorted(d for d in os.listdir(test_root) if d != "good" and os.path.isdir(os.path.join(test_root, d))):
        for f in sorted(os.listdir(os.path.join(test_root, c))):
            if f.endswith(".png") and os.path.isfile(os.path.join(gt_root, c, os.path.splitext(f)[0] + "_mask.png")):
                cat, img = c, f
                break
        if cat:
            break
    assert cat, "No annotated defect image found"
    img_id = f"{CLS}/test/{cat}/{img}"
    stem = os.path.splitext(img)[0]
    img_pil, hm, en0, crop_vis, score = infer_one(os.path.join(test_root, cat, img))
    mask_np, mp = load_mask(cat, stem)
    assert mask_np is not None
    p_fig = os.path.join(OUT, f"trial_{CLS}_{cat}_{stem}_sidebyside.png")
    make_figure(crop_vis, hm, mask_np, img_id, score, p_fig)
    ratio = hm[mask_np > 0.5].mean() / hm.mean() if mask_np.sum() else float("nan")
    print(f"trial_id    : {img_id}")
    print(f"gt mask     : {mp}")
    print(f"heatmap     : shape={hm.shape} dtype={hm.dtype} range=[{hm.min():.4f},{hm.max():.4f}] score={score:.4f}")
    print(f"en0         : shape={en0.shape} dtype={en0.dtype}")
    print(f"mask        : shape={mask_np.shape} positive={int(mask_np.sum())} px")
    print(f"Mean score inside mask / image mean = {ratio:.2f}")
    print(f"figure      : {p_fig}")
    sys.exit(0)

# ================= FULL =================
for sub in ("heatmap", "en0", "mask"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

records, failures, zero_after_crop = [], [], []
scores_by_cat = {}
t_all = time.perf_counter()

cats = sorted(d for d in os.listdir(test_root) if os.path.isdir(os.path.join(test_root, d)))
with torch.no_grad():
    for cat in cats:
        cdir = os.path.join(test_root, cat)
        for sub in ("heatmap", "en0", "mask"):
            os.makedirs(os.path.join(OUT, sub, cat), exist_ok=True)
        for fn in sorted(os.listdir(cdir)):
            if not fn.lower().endswith(".png"):
                continue
            img_id = f"{CLS}/test/{cat}/{fn}"
            stem = os.path.splitext(fn)[0]
            try:
                img_pil, hm, en0, crop_vis, score = infer_one(os.path.join(cdir, fn))
                if cat == "good":
                    mask_np = np.zeros((392, 392), dtype=np.float32)
                else:
                    mask_np, mp = load_mask(cat, stem)
                    if mask_np is None:
                        failures.append((img_id, f"missing GT mask: {mp}"))
                        continue
                    if mask_np.sum() == 0:
                        zero_after_crop.append(img_id)
                p_hm = os.path.join(OUT, "heatmap", cat, stem + ".npy")
                p_en = os.path.join(OUT, "en0", cat, stem + ".npy")
                p_mk = os.path.join(OUT, "mask", cat, stem + ".npy")
                np.save(p_hm, hm)
                np.save(p_en, en0)
                np.save(p_mk, mask_np)
                records.append({
                    "image_id": img_id, "defect_category": cat,
                    "heatmap_path": os.path.relpath(p_hm, OUT),
                    "en0_path": os.path.relpath(p_en, OUT),
                    "mask_path": os.path.relpath(p_mk, OUT)})
                scores_by_cat.setdefault(cat, []).append(score)
            except Exception as e:
                failures.append((img_id, f"{type(e).__name__}: {e}"))
                traceback.print_exc()

torch.mps.synchronize()
print(f"[{CLS}] wall time: {time.perf_counter() - t_all:.1f} s | ok: {len(records)} | failures: {len(failures)}")

with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["image_id", "defect_category",
                                      "heatmap_path", "en0_path", "mask_path"])
    w.writeheader()
    w.writerows(records)

if failures:
    with open(os.path.join(OUT, "failures.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "error"])
        w.writerows(failures)

print("per-category top-1% score summary:")
for cat, ss in sorted(scores_by_cat.items()):
    ss = np.array(ss)
    print(f"  {cat:12s} n={len(ss):3d} min={ss.min():.4f} mean={ss.mean():.4f} max={ss.max():.4f}")
print(f"zero-mask-after-crop defect images: {zero_after_crop if zero_after_crop else 'none'}")
if failures:
    print("FAILURES:")
    for iid, err in failures:
        print(f"  {iid}: {err}")
print(f"manifest: {os.path.join(OUT, 'manifest.csv')}")
