# Dinomaly Heatmap Refinement

**COMS 4995 · Deep Learning for Computer Vision**

How accurately can a detector measure the area of a defect? We use frozen Dinomaly-B heatmaps and DINOv2 features to compare thresholding, area regression and CNN mask refinement on wood, tile and metal nut from MVTec AD. On 63 held-out images, adding DINOv2 features to the refinement CNN reduced area MAE from **2.857 to 1.319 percentage points**.

[Experiment notebook](final.ipynb) · [Dashboard](#dashboard) · [Results](#results) · [Reproduce the experiments](#reproduce-the-experiments)

## Quick start

Run from the repository root with Python 3.10 or later. The CPU workflow includes all 311 cached samples and six trained CNN checkpoints. You can run it without downloading the original images or Dinomaly weights.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py check
```

The check verifies 933 arrays, the data splits and archived predictions. It also recreates the masks for all 63 test images and checks their areas and Dice scores.

Open [final.ipynb](final.ipynb) with the same Python environment and run the cells in order. The notebook recalculates the baseline, inspects failure cases and displays the archived comparisons, classification results and review scores.

## Dashboard

With the Python environment above active, install the GUI dependencies and build the frontend using Node.js 22.12 or later.

```sh
python -m pip install -r requirements-gui.txt
(cd web && npm ci && npm run build)
python dashboard.py
```

Open [Dinomaly Vision](http://127.0.0.1:8765). On macOS, you can also use `Start Dashboard.command` after setup. Set `PORT` to change the port. Press Ctrl+C to stop the server.

- **Inspection** lets you choose a cached sample, adjust the pixel threshold, inspect connected regions and export masks and measurements. The type prediction uses the fixed CNN v2 mask.
- **Comparison** shows the 63 test cases at the validation-selected thresholds. Only methods that produce masks have Dice scores.
- **Review** ranks 311 out-of-fold predictions by reliability. Change the review budget to see the estimated pass rate among automatically accepted samples. Review decisions stay in your browser.

The app uses cached samples only. Heatmaps and masks work immediately. For RGB images and overlays, set `MVTEC_ROOT` to the extracted directory containing `wood/`, `tile/` and `metal_nut/`, or place it at `../mvtec_anomaly_detection/`. Local 392 × 392 crops in `.runs/crops/<image_id>` are also supported when `MVTEC_ROOT` is unset.

## Results

### Defect area and localization

We measure area as a percentage of the 392 × 392 crop. Area MAE covers all 63 test images. Mean Dice covers the 48 defective test images.

| Method (pooled over 63 test images) | Area MAE (pp) | Mean Dice on defects |
| --- | ---: | ---: |
| Dinomaly threshold | 2.855 | 0.652 |
| Area MLP, original | 2.482 | – |
| Area MLP, improved | 2.013 | – |
| CNN v1 (heatmap) | 2.857 | 0.653 |
| CNN v2 (heatmap + DINOv2) | 1.319 | 0.823 |

[Area regression and evaluation](results/evaluation/README.md) · [Per-image results](results/evaluation/heldout_per_image.csv) · [Refinement examples](results/refinement/mvtec_refinement_cases.png)

### Defect classification

All columns below use the same **96 defective validation and test images**. Scores are the mean of the three category-level macro F1 scores from stratified five-fold cross-validation. The region classifiers train on annotated regions. The whole-image classifiers train on full crops.

| Classifier | Annotated region | CNN v2 region | Whole image |
| --- | ---: | ---: | ---: |
| Shape + heatmap | 0.642 | 0.645 | 0.546 |
| ViT linear probe | 0.923 | 0.958 | 0.814 |
| ViT + Transformer head | 0.916 | 0.916 | 0.833 |

[Classification methods](results/classification/README.md) · [Scores and confidence intervals](results/classification/classification_summary.csv)

### Reliability and review

In a separate five-fold experiment on 311 images, we required area error within one percentage point and a correct type for defective images. Sending the 93 lowest-scoring cases to review raised the pass rate among the remaining images from **70.7% to 80.7%**. The area selector averaged 0.924 pp MAE, slightly above CNN v2 alone at 0.915 pp. These models were fitted separately from the fixed test checkpoints.

[Reliability analysis](results/reliability/README.md) · [Review curves](results/reliability/review_curves.csv)

## Reproduce the experiments

Run the commands below from the repository root. New results go to `.runs/<command>/`. The notebook writes to `.runs/notebook/`. The tables above use the committed results. Refitting can produce small numerical differences across environments.

| Command | Purpose |
| --- | --- |
| `python run_pipeline.py evaluate` | Recompute the baseline and regions, evaluate both CNNs and refit the area regressors. |
| `python run_pipeline.py classify` | Train and evaluate the defect classifiers. |
| `python run_pipeline.py score` | Refit the reliability and selection models from archived fold predictions. |
| `python run_pipeline.py cv` | Regenerate the fold predictions and run scoring. |
| `python run_pipeline.py all` | Run evaluation, classification, cross-validation and scoring. |
| `python -m unittest discover -s tests -v` | Run the pipeline tests and, if installed, the dashboard tests. |

To retrain the CNNs separately, run these examples for wood. Use the matching folder and category for tile or metal nut. New checkpoints go to `.runs/checkpoints/`.

```sh
python -m refinement.train_cnn data/wood --category wood
python -m refinement.train_cnn data/wood --category wood --features
```

### Python example

```python
from refinement.pipeline import Project

project = Project()
case = project.inspect("wood/test/hole/005.png")
print(case["heldout"][["method", "pred_area_pct", "dice"]])
predicted_mask = case["masks"]["cnn_v2_heatmap_en0"]
type_results = project.type_predictions()
review_queue = project.review.sort_values("score_combined")
```

## Repository layout

| Location | Contents |
| --- | --- |
| [refinement/](refinement/) | Dataset loaders, threshold baseline, CNNs, area regression, classification, cross-validation and reliability scoring |
| [data/](data/) | Cached arrays, manifests and fixed split tables by product category |
| [results/](results/) | [Baseline](results/baseline/), [CNN checkpoints](results/refinement/), [evaluation](results/evaluation/), [classification](results/classification/) and [reliability](results/reliability/) |
| [scripts/](scripts/README.md) | Optional instructions and exporter for regenerating the cache with the original Dinomaly weights on Apple Silicon |
| [web/](web/) and [dashboard.py](dashboard.py) | React frontend and FastAPI server |
| [tests/](tests/) | Checks for the pipeline, dashboard and downloads |

## Data and attribution

We created a custom split of the original MVTec AD test images for the downstream models. Each category's `manifest.csv` and split table share an `image_id`. The array paths are relative to the category folder. Each sample contains a Gaussian-smoothed heatmap and binary mask (392 × 392), plus `en0` features (768 × 28 × 28).

| Category | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| [Wood](data/wood/wood_split.csv) | 47 | 16 | 16 | 79 |
| [Tile](data/tile/tile_split.csv) | 69 | 24 | 24 | 117 |
| [Metal nut](data/metal_nut/metal_nut_split.csv) | 69 | 23 | 23 | 115 |
| **Total** | **185** | **63** | **63** | **311** |

The resized masks, model features and heatmaps are derived from images and annotations in the [MVTec Anomaly Detection Dataset (MVTec AD)](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). See [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the [dataset license](data/MVTec-LICENSE.txt).

Dinomaly implementation and model information are available in the [official Dinomaly repository](https://github.com/guojiajeremy/Dinomaly).
