# Evaluation protocol

This is the complete protocol of the study. All numbers in the paper are test-fold results obtained with it.

## Cohorts

| | OASIS-1 | ADNI-1 |
|---|---|---|
| Subjects | 235 with complete clinical documentation | 628 (639 screening scans, 11 rejected by quality control) |
| Classes | Normal (CDR 0), Very Mild (CDR 0.5), Mild/Moderate (CDR ≥ 1) | CN, MCI, AD |
| Scans per subject | one | one |
| Primary clinical inputs | age, sex, years of education, socioeconomic status | age, sex, number of APOE ε4 alleles |
| Secondary setting | adds MMSE | adds MMSE |
| Never used as inputs | CDR; eTIV, nWBV and ASF (deep models) | CDR, visit code |

**ADNI scan choice**, fixed before any model was run: screening visit of the "ADNI1: Complete 1Yr 1.5T" collection; the original rather than the re-scaled series, the first rather than the repeat acquisition, then the lowest image identifier (`code/r1_adni_select.py`).

**ADNI quality control** does not use the diagnosis: a scan fails if the median intensity inside the brain mask is below half of the maximum. Flagged scans are re-processed (N4 bias correction, neck removal, multi-start affine initialisation, brain-only refinement); scans that still fail are excluded.

## Splits and selection

- 5-fold stratified cross-validation on subjects. Inside every training portion a stratified 20 % validation split (seed 1000 + fold).
- Early stopping and every selection decision use only the validation split, criterion 0.5 × accuracy + 0.5 × macro F1.
- The test fold is never used for early stopping or selection.
- Repetition: OASIS-1, partition seeds 99, 11, 22, 33, 44 and training seeds 0, 1 (50 runs per configuration, ten test predictions per subject). ADNI-1, partition seeds 99, 11 and training seeds 0, 1 (20 runs, four predictions per subject).
- **Design freeze:** architecture and hyper-parameters were fixed on OASIS-1 validation folds before any OASIS test fold was evaluated, and applied to ADNI-1 unchanged.

## Training

| Item | Setting |
|---|---|
| Image input | three orthogonal 224 × 224 slices at fixed atlas coordinates (coronal y = 104, axial z = 62, sagittal x = 58); slice jitter of up to ± 4 voxels in training |
| Augmentation | horizontal flip, random affine (rotation ± 10°, translation 5 %, scale 0.9–1.1); no CutMix or Mixup |
| Optimiser | AdamW, 5-epoch linear warm-up, cosine decay, gradient-norm clipping at 1.0 |
| Batch size and epochs | 16; at most 150 with patience 30 |
| Loss | class-weighted focal loss (γ = 2, effective-number class weights) on the fused output and on each expert, unweighted sum |
| HBM-Net learning rates | image path 3 × 10⁻⁵ (weight decay 10⁻⁵); regional branch 3 × 10⁻³ and clinical head 10⁻² (weight decay 10⁻²) |
| Test-time averaging | five slice offsets, each with its horizontal flip |

## Baselines

Each baseline was trained at 10⁻⁴, 3 × 10⁻⁵ and 10⁻⁵ and the rate with the best mean validation score on OASIS-1 was used on both cohorts.

| Rate | Baselines |
|---|---|
| 10⁻⁴ | EfficientNetV2-S, MaxViT-Tiny, TransUNet-Style, CLIP-, BLIP- and Flamingo-style fusion |
| 3 × 10⁻⁵ | Swin-Base, DeiT III-Base |
| 10⁻⁵ | ConvNeXt-Tiny, ViT-Base, ViT-Attn |

Baselines receive the same slices, augmentation, test-time averaging and stopping rule as HBM-Net, and the fusion baselines receive the same clinical variables.

Tabular controls: logistic regression on standardised inputs and a random forest with 500 trees, both with balanced class weights, on demographics, on regional grey-matter and CSF fractions of all 109 atlas regions, and on both.

## Statistics

- Accuracy, macro precision, macro recall, macro F1, macro specificity and one-vs-rest macro AUC: mean ± standard deviation over runs.
- For inference, the probabilities each subject receives across runs are averaged. Methods are compared on these with a paired, class-stratified bootstrap over subjects (2000 resamples; 95 % confidence intervals and two-sided p-values) and the exact McNemar test. No correction for multiple comparisons.
- Calibration: top-label expected calibration error (15 bins), multi-class Brier score and negative log-likelihood, without recalibration.
