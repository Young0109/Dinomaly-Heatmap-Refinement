"""Run the integrated project from the Git checkout, without changing archived results."""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from refinement.baseline import baseline_regions, evaluate_baseline
from refinement.pipeline import Project
from refinement.paths import AREA_METHODS, MASK_METHODS, CATEGORIES, ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(project):
    images = project.images
    counts = pd.crosstab(images.category, images.split).loc[CATEGORIES, ["train", "val", "test"]]
    require(counts.values.tolist() == [[47, 16, 16], [69, 24, 24], [69, 23, 23]],
            f"Unexpected split sizes:\n{counts}")
    test_ids = images.index[images.split == "test"]
    expected = pd.MultiIndex.from_product([test_ids, AREA_METHODS])
    heldout = project.heldout.set_index(["image_id", "method"])
    require(heldout.index.sort_values().equals(expected.sort_values()), "Held-out test IDs or methods differ")
    defects = images.index[images.defect_category != "good"]
    labels = project.classification
    require(set(labels.image_id) == set(defects) and
            not labels.duplicated(["image_id", "setting", "model"]).any() and
            (labels.groupby("image_id").size() == 12).all(), "Incomplete classification predictions")
    for frame, label in [(project.heldout, "defect_category"), (labels, "label")]:
        ref = images.loc[frame.image_id]
        for col in ("category", "split", "defect_category"):
            key = label if col == "defect_category" else col
            if key in frame:
                require(np.array_equal(ref[col], frame[key]), f"Incorrect {key} in per-image predictions")
    require(len(project.type_predictions()) == 96, "Unexpected classification evaluation subset")
    for key in ("score_area", "score_combined", "score_type"):
        scores = project.review[key]
        if key == "score_type":
            scores = scores.loc[defects]
        require(scores.between(0, 1).all(), f"Invalid {key}")

    for category in CATEGORIES:
        actual = evaluate_baseline(category, project.root)
        reference = project.baseline.loc[category]
        for name, value in reference.items():
            if isinstance(value, str):
                require(actual[name] == value, f"{category}: {name} differs")
            else:
                np.testing.assert_allclose(actual[name], value, atol=1e-8, err_msg=f"{category}: {name}")
        regions = baseline_regions(category, actual["Threshold"], project.root)
        archived = pd.read_csv(project.root / "results/baseline" / f"{category}_test_regions.csv")
        pd.testing.assert_frame_equal(regions, archived, check_dtype=False, check_exact=False)

    for image_id in images.index:
        if image_id in test_ids:
            case = project.inspect(image_id)
            gt = case["ground_truth"]
            for method in MASK_METHODS:
                mask = case["masks"][method]
                row = heldout.loc[(image_id, method)]
                np.testing.assert_allclose([100 * mask.mean(), 100 * gt.mean()],
                                           [row.pred_area_pct, row.gt_area_pct], atol=1e-7, err_msg=image_id)
                if gt.any():
                    dice = 2 * (mask & gt).sum() / (mask.sum() + gt.sum())
                    np.testing.assert_allclose(dice, row.dice, err_msg=image_id)
                else:
                    require(pd.isna(row.dice), f"{image_id}: normal image with Dice")
        else:
            gt = project.arrays(image_id)["mask"] > 0
        np.testing.assert_allclose(project.review.at[image_id, "gt_area_pct"], 100 * gt.mean(), err_msg=image_id)
    for row in project.summary.itertuples():
        group = project.heldout.loc[project.heldout.method == row.method]
        if row.category != "pooled":
            group = group.loc[group.category == row.category]
        np.testing.assert_allclose([len(group), (group.pred_area_pct - group.gt_area_pct).abs().mean(),
                                    group.dice.mean()],
                                   [row.test_images, row.area_mae_pp, row.mean_dice_defective],
                                   equal_nan=True, err_msg=f"{row.category}: {row.method}")
    print("Verified 311 images, 933 arrays, 63 held-out cases, 237 defect labels and 311 review records.")
    print(counts)


def run(stage):
    """Reuse original module entry points. Keep run data separate from checked-in files."""
    root = ROOT / ".runs" / stage
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runs" / "mpl"))

    def execute(module, *args):
        print(f"Running {module}", flush=True)
        subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)

    if stage in ("evaluate", "all"):
        rows = []
        for category in CATEGORIES:
            result = evaluate_baseline(category)
            rows.append(result)
            baseline_regions(category, result["Threshold"]).to_csv(root / f"{category}_test_regions.csv", index=False)
        baseline_file = root / "baseline_summary.csv"
        pd.DataFrame(rows).to_csv(baseline_file, index=False)
        for category in CATEGORIES:
            execute("refinement.evaluate_cnn", ROOT / "data" / category, "--category", category,
                    "--baseline", baseline_file, "--output-dir", root / category)
        execute("refinement.evaluation", "--baseline", baseline_file, "--out", root / "evaluation")
    if stage in ("classify", "all"):
        execute("refinement.classification", "--out", root / "classification")
    out = root / "reliability"
    if stage in ("cv", "all"):
        args = ["--comparison", root / "evaluation/heldout_comparison.csv"] if stage == "all" else []
        execute("refinement.cross_validation", "--out", out, *args)
    if stage == "score":
        out.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "results/reliability/pipeline_oof.csv", out / "pipeline_oof.csv")
    if stage in ("score", "cv", "all"):
        execute("refinement.reliability", "--out", out)
    print(f"Outputs: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="check",
                        choices=("check", "evaluate", "classify", "score", "cv", "all"))
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.stage in ("check", "evaluate", "all"):
        project = Project()
        check(project)
        print("Archived held-out results")
        print(project.summary.loc[project.summary.category == "pooled",
                                  ["method", "area_mae_pp", "mean_dice_defective"]].to_string(index=False, na_rep="—"))
    if args.stage != "check":
        run(args.stage)


if __name__ == "__main__":
    main()
