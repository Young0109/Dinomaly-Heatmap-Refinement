# Defect Type Classification with Frozen ViT Tokens

Install the [project dependencies](../../README.md#quick-start) and run from the repository root. It uses only the cached data in `data/` and the CNN v2 checkpoints in `results/refinement/`, and it runs on CPU. The full run takes about 40 minutes on a 2-core machine.

```bash
python run_pipeline.py classify
```

## What it does

The classifiers predict defect types within each product category across 237 defective images. The five wood labels are color, combined, hole, liquid and scratch.

Dinomaly's encoder is a DINOv2 ViT-B/14. The cached `en0` features are its 28 × 28 grid of 768-d patch tokens over the same 392 × 392 crop as the heatmaps, one token per 14 × 14 patch. The ViT stays frozen, and only small heads are trained.

- **Region sources.** Region tokens come from one of three sources: the annotated mask (`gt_region`), the mask predicted by CNN v2 (`cnn_v2_region`), or the whole image (`whole_image`, 2 × 2-pooled to 196 tokens for the Transformer).
- **Models.** Four classifiers are compared:
  - majority class
  - a no-ViT baseline: logistic regression on region shape and heatmap statistics
  - a ViT linear probe: logistic regression on the coverage-weighted mean region token
  - a ViT Transformer head: `[CLS]` token, 2 pre-norm blocks, width 128, 4 heads, learned positions, a 3-seed ensemble, and early stopping on a 20% inner split
- **Evaluation.** Stratified 5-fold cross-validation within each category, with 95% bootstrap confidence intervals. Region-based classifiers train on annotated regions and are evaluated on annotated or CNN v2 regions. Whole-image classifiers use whole images during both training and evaluation. Because CNN v2 was trained on the train split, `cnn_v2_region` is scored only on the 96 images from the val and test splits (`eval_images = heldout_split`), alongside the other settings on the same images.

## Archived outputs

- [Summary](classification_summary.csv), [per-image predictions](classification_per_image.csv), [training log](classification_training.csv)
- [Macro F1 plot](classification_f1.png), [confusion matrices](confusion_matrices.png)
- [Whole-image attention examples](attention_examples.png) and [attention inside the defect for every image](attention_whole_image.csv)
