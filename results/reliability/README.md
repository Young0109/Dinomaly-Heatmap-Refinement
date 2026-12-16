# Self-Assessment with Reliability Scores and Reward-Model Selection

Install the [project dependencies](../../README.md#quick-start) and run from the repository root. Both stages run on CPU and use only the cached arrays. Stage 1 takes about 15 minutes on a 2-core machine, and stage 2 about 3 minutes.

```bash
python run_pipeline.py cv
```

## What it does

We test whether reliability scores can help reviewers find errors in the area estimates and defect labels.

1. **Cross-fitted outputs (stage 1).** Five-fold cross-validation produces predictions for all 311 images using the validation-selected threshold, the area MLP, CNN v1, CNN v2, and the ViT linear-probe type classifier on CNN v2 regions. Every image then has outputs from models that never saw it. The scorer learns from these out-of-fold errors to avoid the optimistic estimates that training images can give.
2. **Reliability scorers (stage 2).** Three logistic-regression scorers are trained, all scored out-of-fold:
   - **Area:** P(the CNN v2 area is within 1 pp of the annotated area).
   - **Type:** P(the predicted type is correct).
   - **Combined:** P(the area passes and, for defects, the type is also correct).

   Each scorer is compared with three references: training-free signals (the spread of the four area estimates, and the classifier's top probability), the category alone, and the predicted defect size alone. Results are reported for the main absolute criterion (1 pp, fixed in advance) and for a relative criterion (25% of the annotated area + 0.25 pp).
3. **Reward-model selection.** A gradient-boosted regressor predicts the error of each of the four area estimates for an image, and the estimate with the lowest predicted error is kept. It is compared with always using CNN v2, with averaging the four estimates, and with the oracle.

## Main results

- **Combined scorer.** AUROC 0.769 under the 1 pp criterion, against 0.669 for training-free signals and 0.713 for predicted size alone. Under the relative criterion it reaches 0.827, against 0.546 and 0.488. It is well calibrated (ECE 0.035).
- **Human review.** Sending the 30% least reliable images to review raises the pass rate of the accepted rest from 71% to 81% (1 pp criterion), or from 82% to 92% (relative criterion).
- **Type reliability.** The learned score reaches an AUROC of 0.845 overall, compared with 0.830 for the category alone. Within wood, its AUROC is 0.538 across 60 samples with nine errors.
- **Reward-model selection.** It does not beat always using CNN v2 (0.924 vs. 0.915 pp), even though an oracle choice would reach 0.754 pp.

## Archived outputs

- Stage 1 — [cross-fitted outputs per image](pipeline_oof.csv), [cross-fitted vs. official metrics](pipeline_cv_summary.csv)
- Stage 2
  - Scorer quality — [AUROC table](reliability_auroc.csv), [AUROC by category](reliability_auroc_by_category.csv), [overview](reliability_overview.csv)
  - Scores and review — [scores per image](reliability_per_image.csv), [review curves](review_curves.csv)
  - Calibration and features — [calibration](calibration.csv), [combined-scorer coefficients](combined_scorer_coefficients.csv)
  - Reward model — [selection summary](reward_selection.csv), [selection per image](reward_per_image.csv)
- Figures — [AUROC](scorer_auroc.png), [review curves](review_curves.png), [calibration](calibration.png), [reward selection](reward_selection.png)
