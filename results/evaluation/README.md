# Area Regression and Held-Out Evaluation

Install the [project dependencies](../../README.md#quick-start) and run from the repository root. The evaluator uses the existing cached data, splits, and CNN checkpoints and runs on CPU in under a minute.

```bash
python run_pipeline.py evaluate
```

## What the evaluator does

- **Area regression.** The basic MLP has 8 inputs, 16 hidden units and 1 output. Its inputs are the mean, standard deviation, maximum and five quantiles of a heatmap. The extended MLP adds five fractions of pixels above 0.5, 0.75, 1, 1.5 and 2 times the baseline threshold, giving it 13 inputs. Validation MAE selected the basic features for wood and tile and the extended set for metal nut. Each configuration is a 5-seed ensemble trained for up to 3,000 epochs with early stopping (patience 300). The original single-seed, 300-epoch model is kept as `area_regression_v0` for comparison. Test data is not used for any choice.
- **Held-out comparison.** It compares the threshold baseline, both MLPs and both CNNs on the same 63 held-out images, and reports 95% bootstrap confidence intervals and paired differences against the baseline. It checks the three existing mask methods against `results/refinement/mvtec_heldout_comparison.csv`.
- **Localization.** It splits every predicted and annotated mask into 8-connected regions, using the same convention as `results/baseline/*_test_regions.csv`. It then matches regions one to one by pixel IoU (≥ 0.1) and reports region recall and precision, box IoU, and center error.
- **Failure analysis.** It breaks area error down by defect type, defect size, and how well the baseline detected each defect, and draws overlays for selected cases.

## Archived outputs

- [Held-out summary by category](heldout_comparison.csv), [pooled](heldout_pooled.csv), [paired differences vs. baseline](paired_differences.csv), [per-image predictions](heldout_per_image.csv)
- [MLP training and validation runs](area_regression_training.csv)
- [Localization summary](localization_summary.csv) and [every region with bbox and center](localization_regions.csv)
- Breakdowns by [defect type](breakdown_defect_type.csv), [size](breakdown_size.csv), and [baseline detection strength](breakdown_detection.csv)
- [Metrics plot](heldout_metrics.png), [predicted vs. annotated area](area_scatter.png), [failure-case overlays](failure_cases.png) with [case details](selected_cases.csv)
