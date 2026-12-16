"""Local dashboard over the project's frozen cache and archived experiments."""
import base64
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Literal
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from PIL import Image
import torch

from refinement.pipeline import Project
from refinement.paths import MASK_METHODS, ROOT

torch.set_num_threads(min(4, torch.get_num_threads()))
app = FastAPI(title="Dinomaly Vision")
project = Project()
methods = dict(zip(("baseline", "v1", "v2"), MASK_METHODS))
Model = Literal["baseline", "v1", "v2"]
ids = list(project.images.index)
raw_dir = Path(os.environ.get("MVTEC_ROOT", ROOT.parent / "mvtec_anomaly_detection")).expanduser()
crop_dir = ROOT / ".runs" / "crops"


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=14))


def key(i):
    if not 0 <= i < len(ids):
        raise HTTPException(404, "Unknown sample")
    return ids[i]


def png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def uri(array):
    return "data:image/png;base64," + base64.b64encode(png(array)).decode()


def crop(image_id):
    try:
        cached = crop_dir / image_id
        if cached.is_file() and "MVTEC_ROOT" not in os.environ:
            with Image.open(cached) as im:
                return np.array(im.convert("RGB"))
        with Image.open(raw_dir / image_id) as im:
            return np.array(im.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
                            .crop((28, 28, 420, 420)))
    except OSError:
        return None


@lru_cache(maxsize=16)
def maps(i):
    return project.score_maps(key(i))


@app.get("/api/catalog")
def catalog():
    return {"images": records(project.images.reset_index()[["image_id", "category", "defect_category", "split"]]),
            "summary": records(project.summary), "heldout": records(project.heldout),
            "types": records(project.type_predictions()[["image_id", "prediction"]]),
            "thresholds": {c: {k: float(project._predictor(c).thresholds[m]) for k, m in methods.items()}
                           for c in project.images.category.unique()}}


@app.get("/api/review")
def review():
    columns = ["label", "type_prediction", "score_combined", "score_area", "score_type", "reward_choice",
               "gt_area_pct", "cnn_v2_area_pct", "area_regression_area_pct", "cnn_v1_area_pct",
               "threshold_baseline_area_pct", "pass", "fold", "area_ok", "type_ok"]
    return records(project.review.loc[ids, columns].reset_index())


@app.get("/api/sample/{i}")
def sample(i: int):
    image_id = key(i)
    rgb = crop(image_id)
    scores, thresholds, gt = maps(i)
    heat = scores[MASK_METHODS[0]]
    # Per-image normalization for color display only. Thresholds use the stored scores.
    values = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    colored = cv2.applyColorMap(values, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    return {"i": i, "original": uri(rgb) if rgb is not None else None, "heat": uri(colored),
            "lo": float(heat.min()), "hi": float(heat.max()), "gt": uri(gt),
            "masks": {k: uri(scores[m] > thresholds[m]) for k, m in methods.items()}}


def measure(i, model, threshold):
    scores, defaults, gt = maps(i)
    method = methods[model]
    t = float(defaults[method]) if threshold is None else threshold
    mask = scores[method] > t
    total = int(mask.sum())
    actual = int(gt.sum())
    overlap = int((mask & gt).sum())
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    regions = []
    for idx, (box, center) in enumerate(zip(stats[1:], centers[1:]), start=1):
        x, y, w, h, size = box.tolist()
        regions.append(dict(id=idx, x=x, y=y, width=w, height=h, pixels=size,
                            cx=float(center[0]), cy=float(center[1]), area=100 * size / mask.size))
    info = dict(i=i, image_id=key(i), model=model, method=method, threshold=t, regions=regions,
                pixels=total, area=100 * total / mask.size, gtArea=100 * actual / mask.size,
                error=100 * abs(total - actual) / mask.size, dice=2 * overlap / (total + actual) if actual else None)
    return info, mask


@app.get("/api/measure/{i}")
def inspect(i: int, model: Model = "v2", threshold: float | None = Query(None, ge=0, le=2)):
    info, mask = measure(i, model, threshold)
    return {**info, "mask": uri(mask)}


@app.get("/api/export/{i}")
def export(i: int, model: Model = "v2", threshold: float | None = Query(None, ge=0, le=2)):
    info, mask = measure(i, model, threshold)
    image_id = key(i)
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("inspection.json", json.dumps({**info, "split": project.images.at[image_id, "split"],
                                                       "grid": [392, 392]}, indent=2))
        bundle.writestr("regions.csv", pd.DataFrame(info["regions"], columns=[
            "id", "x", "y", "width", "height", "pixels", "cx", "cy", "area"]).to_csv(index=False))
        bundle.writestr("mask.png", png(mask))
        bundle.writestr("ground_truth.png", png(maps(i)[2]))
        bundle.writestr("heatmap.png", base64.b64decode(sample(i)["heat"].split(",")[1]))
        rgb = crop(image_id)
        if rgb is not None:
            bundle.writestr("input.png", png(rgb))
            rgb[mask] = rgb[mask] * .4 + np.array([255, 86, 53]) * .6
            for r in info["regions"]:
                cv2.rectangle(rgb, (r["x"], r["y"]), (r["x"]+r["width"]-1, r["y"]+r["height"]-1),
                              (24, 244, 208), 1)
            bundle.writestr("overlay.png", png(rgb))
    name = image_id.replace("/test/", "-").replace("/", "-")[:-4]
    return Response(output.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}-{model}.zip"'})


app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True, check_dir=False), name="ui")

if __name__ == "__main__":
    import uvicorn
    if not (ROOT / "web/dist/index.html").is_file():
        raise SystemExit("Build the UI first: cd web && npm ci && npm run build")
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8765")))
