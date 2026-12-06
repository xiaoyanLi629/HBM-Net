<p align="center">
  <a href="https://lixiaoyan629.com/HBM-Net/">
    <img src="assets/brain_stages.gif" width="920" alt="A rotating 3D brain highlighting in turn the Braak I–II, III–IV and V–VI region groups, with the test AUC obtained when the model sees only that group">
  </a>
</p>

<h1 align="center">HBM-Net: A Hierarchical Brain-Aware Multimodal Network for Alzheimer's Disease Diagnosis by Integrating MRI Patterns and Clinical Indicators</h1>

<p align="center">
  Xiaoyan Li, Cuicui Jiang, Liwen Xu, Zijing Chen, Yutong Wang, Dongyuan Zhang, Juanjuan Ye, Jiaoping Chen<br>
  Published online in <em>CAAI Artificial Intelligence Research</em>, 2026 &nbsp;|&nbsp; <a href="https://doi.org/10.26599/AIR.2026.9150018">doi:10.26599/AIR.2026.9150018</a>
</p>

<p align="center">
  <a href="https://lixiaoyan629.com/HBM-Net/"><strong>Open the interactive 3D companion</strong></a>
  &nbsp;&nbsp;|&nbsp;&nbsp; <a href="#what-the-evidence-says">Results</a>
  &nbsp;&nbsp;|&nbsp;&nbsp; <a href="#reproduce">Reproduce</a>
  &nbsp;&nbsp;|&nbsp;&nbsp; <a href="PROTOCOL.md">Evaluation protocol</a>
  &nbsp;&nbsp;|&nbsp;&nbsp; <a href="#cite">Cite</a>
</p>

## Abstract

Reported accuracies above 85% for magnetic resonance imaging (MRI) classification of Alzheimer's disease often rest on subject leakage, test-fold tuning or label-defining cognitive scores. Our Hierarchical Brain-Aware Multimodal Network (HBM-Net) combines a tri-planar image path, Braak-inspired regional feature groups, a screening-then-grading head and additive fusion with non-cognitive clinical variables. Under repeated nested cross-validation with one scan per subject and no Mini-Mental State Examination (MMSE), HBM-Net attains 60.4% accuracy and 76.0% area under the receiver operating characteristic curve (AUC) on Open Access Series of Imaging Studies (OASIS-1) and, with the design frozen, 51.2% and 69.8% on an independent Alzheimer's Disease Neuroimaging Initiative (ADNI-1) cohort, on par with, not significantly better than, the best of eleven deep baselines and a regional-feature random forest. Regional features, especially from early Braak stages, carry the signal; stage-wise encoders and the hierarchical head add interpretability, not accuracy. With MMSE, HBM-Net does not outperform MMSE-only logistic regression.

## How it works

<p align="center"><img src="assets/architecture.svg" width="960" alt="Animated diagram: an image path, a Braak-region branch and a clinical head each score the three classes; the scores are summed and passed through a softmax"></p>

| Module | What it does |
|---|---|
| **MS-BAFP** (Multi-Scale Braak-Aware Feature Processing) | Reads grey-matter and cerebrospinal-fluid fractions from 102 Harvard–Oxford regions of the registered 3D volume, groups them into Braak stages I–II, III–IV and V–VI, encodes each group separately and weighs the groups per subject. |
| **HCRN** (Hierarchical Clinical Reasoning Network) | Classifies in two steps, screening for impairment and then grading it, and composes the two by the chain rule in training and at inference. |
| **ACMF** (Adaptive Cross-Modal Fusion) | Sums the class scores of three separately supervised experts: the image path, the regional branch and a clinical head. |

The anatomical correspondence is fixed by the atlas, not learned. The grouping is *Braak-inspired*: it is not validated against tau PET or neuropathology and assigns no Braak stage to any individual.

## Look at the anatomy

[![Preview of the interactive companion page](assets/site_preview.png)](https://lixiaoyan629.com/HBM-Net/)

The [interactive companion](https://lixiaoyan629.com/HBM-Net/) lets you rotate the brain, switch region groups, read region names, try the fusion rule, split a toy cohort with and without subject leakage, and browse every result with its confidence interval.

You can also turn the model below right here on GitHub: the two hippocampi, which belong to the stage I–II group (the four regions of that group alone were not distinguishable from all 102 regions). Larger surfaces are in [`assets/3d/`](assets/3d/): [left cortex](assets/3d/cortex_left.stl), [right cortex](assets/3d/cortex_right.stl), [deep structures](assets/3d/deep_structures.stl).

```stl
solid hippocampi
facet normal 0.98 0.03 0.19
 outer loop
  vertex 38.2 -22.2 -14.4
  vertex 38.0 -20.7 -13.8
  vertex 37.9 -23.8 -12.3
 endloop
endfacet
facet normal 0.98 -0.10 0.19
 outer loop
  vertex 36.9 -30.2 -10.7
  vertex 37.9 -23.8 -12.3
  vertex 36.3 -30.4 -7.7
 endloop
endfacet
facet normal 0.94 -0.21 -0.27
 outer loop
  vertex 36.9 -30.2 -10.7
  vertex 36.7 -24.9 -15.4
  vertex 37.9 -23.8 -12.3
 endloop
endfacet
facet normal 0.89 -0.42 -0.18
 outer loop
  vertex 37.9 -23.8 -12.3
  vertex 36.7 -24.9 -15.4
  vertex 38.2 -22.2 -14.4
 endloop
endfacet
facet normal 0.83 0.20 0.51
 outer loop
  vertex 36.4 -20.9 -11.1
  vertex 37.9 -23.8 -12.3
  vertex 38.0 -20.7 -13.8
 endloop
endfacet
facet normal 0.75 0.45 0.48
 outer loop
  vertex 38.0 -20.7 -13.8
  vertex 36.5 -16.6 -15.2
  vertex 36.4 -20.9 -11.1
 endloop
endfacet
facet normal 0.87 0.42 0.25
 outer loop
  vertex 38.0 -20.7 -13.8
  vertex 37.1 -16.1 -18.1
  vertex 36.5 -16.6 -15.2
 endloop
endfacet
facet normal 0.99 0.14 -0.07
 outer loop
  vertex 38.0 -20.7 -13.8
  vertex 38.2 -22.2 -14.4
  vertex 37.1 -16.1 -18.1
 endloop
endfacet
facet normal 0.79 -0.54 -0.30
 outer loop
  vertex 36.9 -30.2 -10.7
  vertex 35.3 -34.7 -6.8
  vertex 35.7 -31.3 -11.8
 endloop
endfacet
facet normal 0.97 -0.19 0.18
 outer loop
  vertex 35.3 -34.7 -6.8
  vertex 36.9 -30.2 -10.7
  vertex 36.3 -30.4 -7.7
 endloop
endfacet
facet normal 0.80 -0.39 -0.46
 outer loop
  vertex 36.7 -24.9 -15.4
  vertex 36.9 -30.2 -10.7
  vertex 35.7 -31.3 -11.8
 endloop
endfacet
facet normal 0.82 0.19 0.54
 outer loop
  vertex 37.9 -23.8 -12.3
  vertex 35.3 -25.6 -7.7
  vertex 36.3 -30.4 -7.7
 endloop
endfacet
facet normal 0.82 0.18 0.54
 outer loop
  vertex 37.9 -23.8 -12.3
  vertex 36.4 -20.9 -11.1
  vertex 35.3 -25.6 -7.7
 endloop
endfacet
facet normal 0.82 -0.27 -0.50
 outer loop
  vertex 34.7 -17.2 -22.9
  vertex 38.2 -22.2 -14.4
  vertex 36.7 -24.9 -15.4
 endloop
endfacet
facet normal 0.85 -0.21 -0.48
 outer loop
  vertex 34.7 -17.2 -22.9
  vertex 34.9 -12.6 -24.6
  vertex 38.2 -22.2 -14.4
 endloop
endfacet
facet normal 0.94 -0.02 -0.33
 outer loop
  vertex 38.2 -22.2 -14.4
  vertex 34.9 -12.6 -24.6
  vertex 37.1 -16.1 -18.1
 endloop
endfacet
facet normal 0.95 0.02 -0.31
 outer loop
  vertex 34.9 -12.6 -24.6
  vertex 35.4 -11.9 -23.1
  vertex 37.1 -16.1 -18.1
 endloop
endfacet
facet normal 0.89 0.38 0.25
 outer loop
  vertex 36.5 -16.6 -15.2
  vertex 37.1 -16.1 -18.1
  vertex 35.5 -11.7 -19.4
 endloop
endfacet
facet normal 0.95 0.31 -0.06
 outer loop
  vertex 35.4 -11.9 -23.1
  vertex 35.5 -11.7 -19.4
  vertex 37.1 -16.1 -18.1
 endloop
endfacet
facet normal 0.67 -0.64 -0.38
 outer loop
  vertex 35.7 -31.3 -11.8
  vertex 35.3 -34.7 -6.8
  vertex 33.4 -35.9 -8.2
 endloop
endfacet
facet normal 0.91 -0.13 0.39
 outer loop
  vertex 35.3 -34.7 -6.8
  vertex 36.3 -30.4 -7.7
  vertex 33.9 -36.2 -4.0
 endloop
endfacet
facet normal 0.73 0.17 0.67
 outer loop
  vertex 33.5 -33.2 -3.9
  vertex 36.3 -30.4 -7.7
  vertex 35.3 -25.6 -7.7
 endloop
endfacet
facet normal 0.50 -0.49 -0.72
 outer loop
  vertex 34.2 -25.9 -16.5
  vertex 36.7 -24.9 -15.4
  vertex 35.7 -31.3 -11.8
 endloop
endfacet
facet normal 0.50 -0.52 -0.70
 outer loop
  vertex 34.2 -25.9 -16.5
  vertex 34.1 -21.2 -20.1
  vertex 36.7 -24.9 -15.4
 endloop
endfacet
facet normal 0.44 -0.57 -0.70
 outer loop
  vertex 34.7 -17.2 -22.9
  vertex 36.7 -24.9 -15.4
  vertex 34.1 -21.2 -20.1
 endloop
endfacet
facet normal 0.45 0.62 0.65
 outer loop
  vertex 36.5 -16.6 -15.2
  vertex 33.9 -18.3 -11.9
  vertex 36.4 -20.9 -11.1
 endloop
endfacet
facet normal 0.77 0.09 0.64
 outer loop
  vertex 36.3 -30.4 -7.7
  vertex 33.5 -33.2 -3.9
  vertex 33.9 -36.2 -4.0
 endloop
endfacet
facet normal 0.29 0.51 0.81
 outer loop
  vertex 35.3 -25.6 -7.7
  vertex 36.4 -20.9 -11.1
  vertex 33.9 -18.3 -11.9
 endloop
endfacet
facet normal 0.64 -0.29 -0.71
 outer loop
  vertex 33.1 -13.3 -25.9
  vertex 34.9 -12.6 -24.6
  vertex 34.7 -17.2 -22.9
 endloop
endfacet
facet normal 0.59 0.58 0.56
 outer loop
  vertex 35.5 -11.7 -19.4
  vertex 31.7 -8.8 -18.3
  vertex 36.5 -16.6 -15.2
 endloop
endfacet
facet normal 0.88 0.47 -0.07
 outer loop
  vertex 35.4 -11.9 -23.1
  vertex 32.3 -6.5 -25.4
  vertex 35.5 -11.7 -19.4
 endloop
endfacet
facet normal 0.63 -0.73 -0.25
 outer loop
  vertex 33.4 -35.9 -8.2
  vertex 35.3 -34.7 -6.8
  vertex 31.3 -39.1 -4.0
 endloop
endfacet
facet normal 0.79 0.09 0.61
 outer loop
  vertex 33.9 -36.2 -4.0
  vertex 33.5 -33.2 -3.9
  vertex 31.0 -36.3 -0.2
 endloop
endfacet
facet normal 0.15 0.42 0.90
 outer loop
  vertex 33.5 -33.2 -3.9
  vertex 35.3 -25.6 -7.7
  vertex 31.1 -30.8 -4.6
 endloop
endfacet
facet normal 0.17 -0.62 -0.77
 outer loop
  vertex 30.9 -29.7 -14.1
  vertex 34.2 -25.9 -16.5
  vertex 35.7 -31.3 -11.8
 endloop
endfacet
facet normal 0.17 0.51 0.84
 outer loop
  vertex 33.9 -18.3 -11.9
  vertex 32.2 -23.0 -8.7
  vertex 35.3 -25.6 -7.7
 endloop
endfacet
facet normal 0.36 -0.58 -0.73
 outer loop
  vertex 34.1 -21.2 -20.1
  vertex 32.2 -17.3 -24.0
  vertex 34.7 -17.2 -22.9
 endloop
endfacet
facet normal 0.38 -0.46 -0.80
 outer loop
  vertex 34.7 -17.2 -22.9
  vertex 32.2 -17.3 -24.0
  vertex 33.1 -13.3 -25.9
 endloop
endfacet
facet normal 0.49 0.57 0.66
 outer loop
  vertex 31.7 -8.8 -18.3
  vertex 33.9 -18.3 -11.9
  vertex 36.5 -16.6 -15.2
 endloop
endfacet
facet normal 0.56 0.11 -0.82
 outer loop
  vertex 34.9 -12.6 -24.6
  vertex 33.1 -13.3 -25.9
  vertex 31.0 -10.1 -26.9
 endloop
endfacet
facet normal 0.86 0.30 -0.42
 outer loop
  vertex 32.3 -6.5 -25.4
  vertex 35.4 -11.9 -23.1
  vertex 34.9 -12.6 -24.6
 endloop
endfacet
facet normal 0.86 0.51 -0.02
 outer loop
  vertex 32.2 -6.1 -23.2
  vertex 35.5 -11.7 -19.4
  vertex 32.3 -6.5 -25.4
 endloop
endfacet
facet normal 0.61 0.66 0.43
 outer loop
  vertex 32.2 -6.1 -23.2
  vertex 31.7 -8.8 -18.3
  vertex 35.5 -11.7 -19.4
 endloop
endfacet
facet normal 0.75 -0.67 0.02
 outer loop
  vertex 31.3 -39.1 -4.0
  vertex 35.3 -34.7 -6.8
  vertex 33.9 -36.2 -4.0
 endloop
endfacet
facet normal 0.39 0.56 0.73
 outer loop
  vertex 33.5 -33.2 -3.9
  vertex 31.9 -33.0 -3.2
  vertex 31.0 -36.3 -0.2
 endloop
endfacet
facet normal 0.08 -0.74 -0.67
 outer loop
  vertex 30.9 -29.7 -14.1
  vertex 35.7 -31.3 -11.8
  vertex 29.7 -31.8 -12.0
 endloop
endfacet
facet normal 0.38 0.59 0.71
 outer loop
  vertex 31.1 -30.8 -4.6
  vertex 31.9 -33.0 -3.2
  vertex 33.5 -33.2 -3.9
 endloop
endfacet
facet normal 0.10 0.45 0.89
 outer loop
  vertex 35.3 -25.6 -7.7
  vertex 32.2 -23.0 -8.7
  vertex 31.1 -30.8 -4.6
 endloop
endfacet
facet normal 0.13 -0.60 -0.79
 outer loop
  vertex 30.9 -21.3 -20.5
  vertex 34.1 -21.2 -20.1
  vertex 34.2 -25.9 -16.5
 endloop
endfacet
facet normal 0.53 0.56 0.64
 outer loop
  vertex 31.7 -8.8 -18.3
  vertex 31.1 -12.6 -14.5
  vertex 33.9 -18.3 -11.9
 endloop
endfacet
facet normal 0.57 0.13 -0.81
 outer loop
  vertex 34.9 -12.6 -24.6
  vertex 31.0 -10.1 -26.9
  vertex 32.3 -6.5 -25.4
 endloop
endfacet
facet normal 0.77 -0.62 0.17
 outer loop
  vertex 30.4 -38.9 0.7
  vertex 29.6 -40.2 -0.7
  vertex 31.3 -39.1 -4.0
 endloop
endfacet
facet normal 0.73 -0.66 0.17
 outer loop
  vertex 31.3 -39.1 -4.0
  vertex 33.9 -36.2 -4.0
  vertex 30.4 -38.9 0.7
 endloop
endfacet
facet normal 0.79 0.04 0.61
 outer loop
  vertex 33.9 -36.2 -4.0
  vertex 31.0 -36.3 -0.2
  vertex 30.4 -38.9 0.7
 endloop
endfacet
facet normal 0.07 -0.62 -0.78
 outer loop
  vertex 28.9 -33.9 -10.3
  vertex 29.7 -31.8 -12.0
  vertex 35.7 -31.3 -11.8
 endloop
endfacet
facet normal 0.08 -0.64 -0.77
 outer loop
  vertex 35.7 -31.3 -11.8
  vertex 33.4 -35.9 -8.2
  vertex 28.9 -33.9 -10.3
 endloop
endfacet
facet normal -0.03 -0.51 -0.86
 outer loop
  vertex 30.9 -29.7 -14.1
  vertex 29.4 -26.2 -16.1
  vertex 34.2 -25.9 -16.5
 endloop
endfacet
facet normal -0.01 -0.66 -0.75
 outer loop
  vertex 34.2 -25.9 -16.5
  vertex 29.4 -26.2 -16.1
  vertex 30.9 -21.3 -20.5
 endloop
endfacet
facet normal 0.12 -0.68 -0.72
 outer loop
  vertex 30.9 -21.3 -20.5
  vertex 32.2 -17.3 -24.0
  vertex 34.1 -21.2 -20.1
 endloop
endfacet
facet normal 0.67 0.06 -0.74
 outer loop
  vertex 29.8 -5.2 -27.6
  vertex 32.3 -6.5 -25.4
  vertex 31.0 -10.1 -26.9
 endloop
endfacet
facet normal 0.30 0.82 0.48
 outer loop
  vertex 32.2 -6.1 -23.2
  vertex 30.1 -5.0 -23.9
  vertex 31.7 -8.8 -18.3
 endloop
endfacet
facet normal 0.52 0.85 -0.09
 outer loop
  vertex 32.3 -6.5 -25.4
  vertex 30.1 -5.0 -23.9
  vertex 32.2 -6.1 -23.2
 endloop
endfacet
facet normal -0.13 -0.85 -0.51
 outer loop
  vertex 26.3 -35.6 -6.8
  vertex 28.9 -33.9 -10.3
  vertex 33.4 -35.9 -8.2
 endloop
endfacet
facet normal 0.36 0.57 0.74
 outer loop
  vertex 31.9 -33.0 -3.2
  vertex 29.1 -34.5 -0.7
  vertex 31.0 -36.3 -0.2
 endloop
endfacet
facet normal 0.34 0.59 0.73
 outer loop
  vertex 31.1 -30.8 -4.6
  vertex 29.1 -34.5 -0.7
  vertex 31.9 -33.0 -3.2
 endloop
endfacet
facet normal -0.22 0.48 0.85
 outer loop
  vertex 27.9 -28.4 -6.8
  vertex 31.1 -30.8 -4.6
  vertex 32.2 -23.0 -8.7
 endloop
endfacet
facet normal 0.07 0.39 0.92
 outer loop
  vertex 27.6 -14.6 -12.0
  vertex 27.4 -20.6 -9.4
  vertex 32.2 -23.0 -8.7
 endloop
endfacet
facet normal 0.02 -0.67 -0.75
 outer loop
  vertex 30.9 -21.3 -20.5
  vertex 29.5 -16.7 -24.7
  vertex 32.2 -17.3 -24.0
 endloop
endfacet
facet normal 0.26 0.47 0.84
 outer loop
  vertex 33.9 -18.3 -11.9
  vertex 27.6 -14.6 -12.0
  vertex 32.2 -23.0 -8.7
 endloop
endfacet
facet normal 0.11 -0.44 -0.89
 outer loop
  vertex 29.5 -16.7 -24.7
  vertex 33.1 -13.3 -25.9
  vertex 32.2 -17.3 -24.0
 endloop
endfacet
facet normal 0.12 -0.45 -0.88
 outer loop
  vertex 29.5 -16.7 -24.7
  vertex 28.4 -12.9 -26.8
  vertex 33.1 -13.3 -25.9
 endloop
endfacet
facet normal 0.29 0.52 0.80
 outer loop
  vertex 33.9 -18.3 -11.9
  vertex 31.1 -12.6 -14.5
  vertex 27.6 -14.6 -12.0
 endloop
endfacet
facet normal 0.16 -0.19 -0.97
 outer loop
  vertex 28.4 -12.9 -26.8
  vertex 31.0 -10.1 -26.9
  vertex 33.1 -13.3 -25.9
 endloop
endfacet
facet normal 0.25 0.66 0.71
 outer loop
  vertex 29.4 -8.4 -17.9
  vertex 31.1 -12.6 -14.5
  vertex 31.7 -8.8 -18.3
 endloop
endfacet
facet normal 0.61 0.04 -0.79
 outer loop
  vertex 31.0 -10.1 -26.9
  vertex 27.8 -8.0 -29.3
  vertex 29.8 -5.2 -27.6
 endloop
endfacet
facet normal 0.24 0.83 0.50
 outer loop
  vertex 30.1 -5.0 -23.9
  vertex 29.4 -8.4 -17.9
  vertex 31.7 -8.8 -18.3
 endloop
endfacet
facet normal 0.52 0.85 -0.10
 outer loop
  vertex 30.1 -5.0 -23.9
  vertex 32.3 -6.5 -25.4
  vertex 29.8 -5.2 -27.6
 endloop
endfacet
facet normal -0.03 -0.79 -0.62
 outer loop
  vertex 33.4 -35.9 -8.2
  vertex 31.3 -39.1 -4.0
  vertex 27.9 -38.8 -4.2
 endloop
endfacet
facet normal -0.17 -0.67 -0.72
 outer loop
  vertex 33.4 -35.9 -8.2
  vertex 27.9 -38.8 -4.2
  vertex 26.3 -35.6 -6.8
 endloop
endfacet
facet normal 0.33 0.94 -0.09
 outer loop
  vertex 24.8 -3.5 -28.3
  vertex 30.1 -5.0 -23.9
  vertex 29.8 -5.2 -27.6
 endloop
endfacet
facet normal -0.02 -0.94 -0.33
 outer loop
  vertex 25.7 -40.0 -1.2
  vertex 31.3 -39.1 -4.0
  vertex 29.6 -40.2 -0.7
 endloop
endfacet
facet normal -0.06 -0.92 -0.40
 outer loop
  vertex 27.9 -38.8 -4.2
  vertex 31.3 -39.1 -4.0
  vertex 25.7 -40.0 -1.2
 endloop
endfacet
facet normal 0.73 0.08 0.68
 outer loop
  vertex 25.8 -37.9 5.5
  vertex 30.4 -38.9 0.7
  vertex 31.0 -36.3 -0.2
 endloop
endfacet
facet normal -0.02 0.73 0.68
 outer loop
  vertex 24.9 -31.4 -4.2
  vertex 29.1 -34.5 -0.7
  vertex 31.1 -30.8 -4.6
 endloop
endfacet
facet normal -0.01 0.66 0.75
 outer loop
  vertex 24.9 -31.4 -4.2
  vertex 31.1 -30.8 -4.6
  vertex 27.9 -28.4 -6.8
 endloop
endfacet
facet normal -0.34 -0.57 -0.74
 outer loop
  vertex 25.3 -30.0 -11.3
  vertex 30.9 -29.7 -14.1
  vertex 29.7 -31.8 -12.0
 endloop
endfacet
facet normal 0.02 0.31 0.95
 outer loop
  vertex 32.2 -23.0 -8.7
  vertex 27.4 -20.6 -9.4
  vertex 27.9 -28.4 -6.8
 endloop
endfacet
facet normal -0.23 -0.61 -0.76
 outer loop
  vertex 30.9 -21.3 -20.5
  vertex 29.4 -26.2 -16.1
  vertex 23.9 -23.9 -16.3
 endloop
endfacet
facet normal -0.12 -0.68 -0.72
 outer loop
  vertex 22.7 -18.0 -22.2
  vertex 29.5 -16.7 -24.7
  vertex 30.9 -21.3 -20.5
 endloop
endfacet
facet normal 0.17 0.65 0.74
 outer loop
  vertex 29.4 -8.4 -17.9
  vertex 27.6 -14.6 -12.0
  vertex 31.1 -12.6 -14.5
 endloop
endfacet
facet normal 0.37 -0.39 -0.85
 outer loop
  vertex 31.0 -10.1 -26.9
  vertex 28.4 -12.9 -26.8
  vertex 27.8 -8.0 -29.3
 endloop
endfacet
facet normal -0.04 -0.99 -0.16
 outer loop
  vertex 22.2 -40.4 2.2
  vertex 25.7 -40.0 -1.2
  vertex 29.6 -40.2 -0.7
 endloop
endfacet
facet normal 0.10 0.93 0.35
 outer loop
  vertex 29.1 -34.5 -0.7
  vertex 25.8 -34.6 0.5
  vertex 22.1 -35.8 4.8
 endloop
endfacet
facet normal 0.02 0.76 0.65
 outer loop
  vertex 29.1 -34.5 -0.7
  vertex 24.9 -31.4 -4.2
  vertex 23.2 -34.1 -0.9
 endloop
endfacet
facet normal -0.34 -0.57 -0.74
 outer loop
  vertex 25.3 -30.0 -11.3
  vertex 29.4 -26.2 -16.1
  vertex 30.9 -29.7 -14.1
 endloop
endfacet
facet normal -0.05 0.31 0.95
 outer loop
  vertex 27.4 -20.6 -9.4
  vertex 23.8 -25.3 -8.0
  vertex 27.9 -28.4 -6.8
 endloop
endfacet
facet normal -0.14 -0.72 -0.68
 outer loop
  vertex 23.9 -23.9 -16.3
  vertex 22.7 -18.0 -22.2
  vertex 30.9 -21.3 -20.5
 endloop
endfacet
facet normal -0.25 0.39 0.89
 outer loop
  vertex 27.6 -14.6 -12.0
  vertex 25.9 -18.1 -10.9
  vertex 27.4 -20.6 -9.4
 endloop
endfacet
facet normal -0.01 0.69 0.72
 outer loop
  vertex 27.6 -14.6 -12.0
  vertex 29.4 -8.4 -17.9
  vertex 25.1 -9.8 -16.6
 endloop
endfacet
facet normal 0.14 -0.44 -0.89
 outer loop
  vertex 28.4 -12.9 -26.8
  vertex 25.4 -9.8 -28.8
  vertex 27.8 -8.0 -29.3
 endloop
endfacet
facet normal -0.05 0.76 0.65
 outer loop
  vertex 25.1 -9.8 -16.6
  vertex 29.4 -8.4 -17.9
  vertex 22.1 -7.9 -19.0
 endloop
endfacet
facet normal -0.02 0.87 0.49
 outer loop
  vertex 29.4 -8.4 -17.9
  vertex 30.1 -5.0 -23.9
  vertex 22.1 -7.9 -19.0
 endloop
endfacet
facet normal 0.39 0.25 -0.89
 outer loop
  vertex 29.8 -5.2 -27.6
  vertex 27.8 -8.0 -29.3
  vertex 25.8 -4.4 -29.2
 endloop
endfacet
facet normal 0.00 0.85 0.52
 outer loop
  vertex 22.1 -7.9 -19.0
  vertex 30.1 -5.0 -23.9
  vertex 23.8 -4.5 -24.6
 endloop
endfacet
facet normal 0.34 0.80 -0.49
 outer loop
  vertex 29.8 -5.2 -27.6
  vertex 25.8 -4.4 -29.2
  vertex 24.8 -3.5 -28.3
 endloop
endfacet
facet normal 0.03 0.96 0.28
 outer loop
  vertex 24.8 -3.5 -28.3
  vertex 23.8 -4.5 -24.6
  vertex 30.1 -5.0 -23.9
 endloop
endfacet
facet normal 0.03 -1.00 0.01
 outer loop
  vertex 24.8 -40.3 4.3
  vertex 22.2 -40.4 2.2
  vertex 29.6 -40.2 -0.7
 endloop
endfacet
facet normal 0.48 -0.76 0.44
 outer loop
  vertex 30.4 -38.9 0.7
  vertex 24.8 -40.3 4.3
  vertex 29.6 -40.2 -0.7
 endloop
endfacet
facet normal 0.55 -0.53 0.64
 outer loop
  vertex 30.4 -38.9 0.7
  vertex 25.8 -37.9 5.5
  vertex 24.8 -40.3 4.3
 endloop
endfacet
facet normal -0.33 -0.68 -0.65
 outer loop
  vertex 26.3 -35.6 -6.8
  vertex 27.9 -38.8 -4.2
  vertex 22.0 -35.7 -4.6
 endloop
endfacet
facet normal 0.46 0.65 0.61
 outer loop
  vertex 31.0 -36.3 -0.2
  vertex 29.1 -34.5 -0.7
  vertex 25.8 -37.9 5.5
 endloop
endfacet
facet normal 0.32 0.75 0.59
 outer loop
  vertex 29.1 -34.5 -0.7
  vertex 22.1 -35.8 4.8
  vertex 25.8 -37.9 5.5
 endloop
endfacet
facet normal 0.05 0.98 0.21
 outer loop
  vertex 29.1 -34.5 -0.7
  vertex 23.2 -34.1 -0.9
  vertex 25.8 -34.6 0.5
 endloop
endfacet
facet normal -0.32 -0.50 -0.80
 outer loop
  vertex 25.3 -30.0 -11.3
  vertex 29.7 -31.8 -12.0
  vertex 28.9 -33.9 -10.3
 endloop
endfacet
facet normal 0.12 -0.45 -0.88
 outer loop
  vertex 29.5 -16.7 -24.7
  vertex 25.4 -9.8 -28.8
  vertex 28.4 -12.9 -26.8
 endloop
endfacet
facet normal 0.05 0.06 -1.00
 outer loop
  vertex 27.8 -8.0 -29.3
  vertex 23.1 -6.5 -29.4
  vertex 25.8 -4.4 -29.2
 endloop
endfacet
facet normal -0.47 -0.60 -0.64
 outer loop
  vertex 26.3 -35.6 -6.8
  vertex 25.3 -30.0 -11.3
  vertex 28.9 -33.9 -10.3
 endloop
endfacet
facet normal 0.17 0.54 0.82
 outer loop
  vertex 22.3 -28.6 -5.5
  vertex 24.9 -31.4 -4.2
  vertex 27.9 -28.4 -6.8
 endloop
endfacet
facet normal 0.17 0.55 0.82
 outer loop
  vertex 23.8 -25.3 -8.0
  vertex 22.3 -28.6 -5.5
  vertex 27.9 -28.4 -6.8
 endloop
endfacet
facet normal -0.31 -0.60 -0.74
 outer loop
  vertex 22.4 -25.2 -13.9
  vertex 29.4 -26.2 -16.1
  vertex 25.3 -30.0 -11.3
 endloop
endfacet
facet normal -0.29 -0.74 -0.61
 outer loop
  vertex 23.9 -23.9 -16.3
  vertex 29.4 -26.2 -16.1
  vertex 22.4 -25.2 -13.9
 endloop
endfacet
facet normal -0.40 0.30 0.87
 outer loop
  vertex 25.9 -18.1 -10.9
  vertex 22.5 -22.7 -10.9
  vertex 27.4 -20.6 -9.4
 endloop
endfacet
facet normal -0.17 -0.57 -0.80
 outer loop
  vertex 29.5 -16.7 -24.7
  vertex 20.8 -16.8 -22.8
  vertex 25.4 -9.8 -28.8
 endloop
endfacet
facet normal -0.04 0.68 0.73
 outer loop
  vertex 27.6 -14.6 -12.0
  vertex 25.1 -9.8 -16.6
  vertex 20.7 -10.6 -16.1
 endloop
endfacet
facet normal 0.35 -0.51 0.78
 outer loop
  vertex 25.8 -37.9 5.5
  vertex 23.3 -38.2 6.4
  vertex 24.8 -40.3 4.3
 endloop
endfacet
facet normal 0.22 0.62 0.75
 outer loop
  vertex 23.3 -38.2 6.4
  vertex 25.8 -37.9 5.5
  vertex 22.1 -35.8 4.8
 endloop
endfacet
facet normal -0.35 -0.63 -0.70
 outer loop
  vertex 26.3 -35.6 -6.8
  vertex 20.7 -31.0 -8.1
  vertex 25.3 -30.0 -11.3
 endloop
endfacet
facet normal -0.16 -0.59 -0.79
 outer loop
  vertex 20.8 -16.8 -22.8
  vertex 29.5 -16.7 -24.7
  vertex 22.7 -18.0 -22.2
 endloop
endfacet
facet normal -0.04 -0.22 -0.97
 outer loop
  vertex 25.4 -9.8 -28.8
  vertex 23.1 -6.5 -29.4
  vertex 27.8 -8.0 -29.3
 endloop
endfacet
facet normal -0.14 0.30 -0.94
 outer loop
  vertex 22.3 -5.3 -28.9
  vertex 25.8 -4.4 -29.2
  vertex 23.1 -6.5 -29.4
 endloop
endfacet
facet normal -0.19 0.55 -0.81
 outer loop
  vertex 24.8 -3.5 -28.3
  vertex 25.8 -4.4 -29.2
  vertex 22.3 -5.3 -28.9
 endloop
endfacet
facet normal 0.21 -0.60 0.77
 outer loop
  vertex 22.4 -39.5 5.6
  vertex 24.8 -40.3 4.3
  vertex 23.3 -38.2 6.4
 endloop
endfacet
facet normal -0.32 -0.78 -0.53
 outer loop
  vertex 25.7 -40.0 -1.2
  vertex 19.7 -37.6 -1.1
  vertex 27.9 -38.8 -4.2
 endloop
endfacet
facet normal -0.34 -0.70 -0.62
 outer loop
  vertex 27.9 -38.8 -4.2
  vertex 19.7 -37.6 -1.1
  vertex 22.0 -35.7 -4.6
 endloop
endfacet
facet normal -0.45 0.78 0.43
 outer loop
  vertex 24.9 -31.4 -4.2
  vertex 21.1 -34.1 -3.2
  vertex 23.2 -34.1 -0.9
 endloop
endfacet
facet normal -0.36 -0.61 -0.71
 outer loop
  vertex 22.4 -25.2 -13.9
  vertex 25.3 -30.0 -11.3
  vertex 20.7 -31.0 -8.1
 endloop
endfacet
facet normal -0.45 0.55 0.70
 outer loop
  vertex 22.5 -22.7 -10.9
  vertex 23.8 -25.3 -8.0
  vertex 27.4 -20.6 -9.4
 endloop
endfacet
facet normal -0.50 0.38 0.78
 outer loop
  vertex 22.5 -22.7 -10.9
  vertex 25.9 -18.1 -10.9
  vertex 21.6 -21.2 -12.2
 endloop
endfacet
facet normal -0.07 0.33 0.94
 outer loop
  vertex 27.6 -14.6 -12.0
  vertex 21.0 -16.5 -11.8
  vertex 25.9 -18.1 -10.9
 endloop
endfacet
facet normal -0.28 -0.51 -0.81
 outer loop
  vertex 20.8 -16.8 -22.8
  vertex 21.6 -9.8 -27.4
  vertex 25.4 -9.8 -28.8
 endloop
endfacet
facet normal -0.30 -0.38 -0.87
 outer loop
  vertex 21.6 -9.8 -27.4
  vertex 23.1 -6.5 -29.4
  vertex 25.4 -9.8 -28.8
 endloop
endfacet
facet normal -0.11 -0.92 0.38
 outer loop
  vertex 18.0 -39.7 3.9
  vertex 24.8 -40.3 4.3
  vertex 22.4 -39.5 5.6
 endloop
endfacet
facet normal -0.13 -0.96 -0.25
 outer loop
  vertex 25.7 -40.0 -1.2
  vertex 22.2 -40.4 2.2
  vertex 18.0 -39.7 1.6
 endloop
endfacet
facet normal -0.09 0.52 0.85
 outer loop
  vertex 23.3 -38.2 6.4
  vertex 22.1 -35.8 4.8
  vertex 19.7 -37.5 5.6
 endloop
endfacet
facet normal 0.01 0.96 0.28
 outer loop
  vertex 22.1 -35.8 4.8
  vertex 25.8 -34.6 0.5
  vertex 23.2 -34.1 -0.9
 endloop
endfacet
facet normal -0.28 0.94 0.22
 outer loop
  vertex 20.7 -35.3 1.1
  vertex 22.1 -35.8 4.8
  vertex 23.2 -34.1 -0.9
 endloop
endfacet
facet normal -0.30 -0.75 -0.59
 outer loop
  vertex 26.3 -35.6 -6.8
  vertex 22.0 -35.7 -4.6
  vertex 18.2 -33.0 -6.0
 endloop
endfacet
facet normal -0.44 0.66 0.61
 outer loop
  vertex 22.3 -28.6 -5.5
  vertex 23.8 -25.3 -8.0
  vertex 21.8 -26.1 -8.6
 endloop
endfacet
facet normal -0.43 0.57 0.71
 outer loop
  vertex 22.5 -22.7 -10.9
  vertex 21.8 -26.1 -8.6
  vertex 23.8 -25.3 -8.0
 endloop
endfacet
facet normal -0.38 -0.68 -0.63
 outer loop
  vertex 20.4 -22.0 -16.2
  vertex 23.9 -23.9 -16.3
  vertex 22.4 -25.2 -13.9
 endloop
endfacet
facet normal -0.15 0.58 0.80
 outer loop
  vertex 21.0 -16.5 -11.8
  vertex 27.6 -14.6 -12.0
  vertex 18.2 -13.1 -14.8
 endloop
endfacet
facet normal -0.15 0.57 0.81
 outer loop
  vertex 27.6 -14.6 -12.0
  vertex 20.7 -10.6 -16.1
  vertex 18.2 -13.1 -14.8
 endloop
endfacet
facet normal -0.49 0.80 -0.34
 outer loop
  vertex 22.3 -5.3 -28.9
  vertex 18.3 -5.4 -23.4
  vertex 24.8 -3.5 -28.3
 endloop
endfacet
facet normal -0.10 0.97 0.24
 outer loop
  vertex 24.8 -3.5 -28.3
  vertex 18.3 -5.4 -23.4
  vertex 23.8 -4.5 -24.6
 endloop
endfacet
facet normal -0.10 -0.98 0.16
 outer loop
  vertex 18.0 -39.7 3.9
  vertex 22.2 -40.4 2.2
  vertex 24.8 -40.3 4.3
 endloop
endfacet
facet normal -0.28 -0.67 -0.69
 outer loop
  vertex 25.7 -40.0 -1.2
  vertex 18.0 -39.7 1.6
  vertex 19.7 -37.6 -1.1
 endloop
endfacet
facet normal -0.26 -0.34 0.90
 outer loop
  vertex 22.4 -39.5 5.6
  vertex 23.3 -38.2 6.4
  vertex 19.7 -37.5 5.6
 endloop
endfacet
facet normal -0.25 0.94 0.25
 outer loop
  vertex 21.1 -34.1 -3.2
  vertex 20.7 -35.3 1.1
  vertex 23.2 -34.1 -0.9
 endloop
endfacet
facet normal -0.09 0.98 0.16
 outer loop
  vertex 20.7 -35.3 1.1
  vertex 16.1 -36.4 4.7
  vertex 22.1 -35.8 4.8
 endloop
endfacet
facet normal -0.56 -0.83 -0.06
 outer loop
  vertex 21.0 -35.0 -3.8
  vertex 18.2 -33.0 -6.0
  vertex 22.0 -35.7 -4.6
 endloop
endfacet
facet normal -0.26 -0.55 -0.80
 outer loop
  vertex 18.2 -33.0 -6.0
  vertex 20.7 -31.0 -8.1
  vertex 26.3 -35.6 -6.8
 endloop
endfacet
facet normal -0.03 0.39 0.92
 outer loop
  vertex 18.5 -31.1 -4.5
  vertex 21.1 -34.1 -3.2
  vertex 24.9 -31.4 -4.2
 endloop
endfacet
facet normal -0.02 0.41 0.91
 outer loop
  vertex 22.3 -28.6 -5.5
  vertex 18.5 -31.1 -4.5
  vertex 24.9 -31.4 -4.2
 endloop
endfacet
facet normal -0.92 -0.07 -0.39
 outer loop
  vertex 21.4 -25.4 -11.5
  vertex 22.4 -25.2 -13.9
  vertex 20.8 -28.3 -9.6
 endloop
endfacet
facet normal -0.87 -0.20 -0.46
 outer loop
  vertex 20.8 -28.3 -9.6
  vertex 22.4 -25.2 -13.9
  vertex 20.7 -31.0 -8.1
 endloop
endfacet
facet normal -0.81 0.12 0.57
 outer loop
  vertex 20.4 -21.7 -13.8
  vertex 21.4 -25.4 -11.5
  vertex 21.6 -21.2 -12.2
 endloop
endfacet
facet normal -0.21 0.58 0.79
 outer loop
  vertex 21.6 -21.2 -12.2
  vertex 21.8 -26.1 -8.6
  vertex 22.5 -22.7 -10.9
 endloop
endfacet
facet normal -0.99 0.05 0.13
 outer loop
  vertex 21.6 -21.2 -12.2
  vertex 21.4 -25.4 -11.5
  vertex 21.8 -26.1 -8.6
 endloop
endfacet
facet normal -0.22 -0.11 0.97
 outer loop
  vertex 21.6 -21.2 -12.2
  vertex 25.9 -18.1 -10.9
  vertex 21.0 -16.5 -11.8
 endloop
endfacet
facet normal -0.12 0.98 0.17
 outer loop
  vertex 18.3 -5.4 -23.4
  vertex 16.6 -6.1 -20.6
  vertex 23.8 -4.5 -24.6
 endloop
endfacet
facet normal -0.69 -0.33 -0.65
 outer loop
  vertex 19.7 -37.6 -1.1
  vertex 21.0 -35.0 -3.8
  vertex 22.0 -35.7 -4.6
 endloop
endfacet
facet normal -0.82 0.42 -0.38
 outer loop
  vertex 21.1 -34.1 -3.2
  vertex 21.0 -35.0 -3.8
  vertex 18.4 -36.5 0.2
 endloop
endfacet
facet normal -0.50 0.84 0.19
 outer loop
  vertex 18.4 -36.5 0.2
  vertex 20.7 -35.3 1.1
  vertex 21.1 -34.1 -3.2
 endloop
endfacet
facet normal -0.30 0.71 0.63
 outer loop
  vertex 18.5 -31.1 -4.5
  vertex 22.3 -28.6 -5.5
  vertex 21.8 -26.1 -8.6
 endloop
endfacet
facet normal -0.72 0.66 0.23
 outer loop
  vertex 21.4 -25.4 -11.5
  vertex 18.5 -31.1 -4.5
  vertex 21.8 -26.1 -8.6
 endloop
endfacet
facet normal -0.87 -0.14 -0.47
 outer loop
  vertex 21.4 -25.4 -11.5
  vertex 20.8 -28.3 -9.6
  vertex 18.5 -31.1 -4.5
 endloop
endfacet
facet normal -0.81 -0.45 -0.37
 outer loop
  vertex 21.4 -25.4 -11.5
  vertex 20.4 -21.7 -13.8
  vertex 22.4 -25.2 -13.9
 endloop
endfacet
facet normal -0.86 -0.50 0.08
 outer loop
  vertex 20.4 -22.0 -16.2
  vertex 22.4 -25.2 -13.9
  vertex 20.4 -21.7 -13.8
 endloop
endfacet
facet normal -0.45 -0.82 -0.36
 outer loop
  vertex 17.6 -18.8 -20.2
  vertex 23.9 -23.9 -16.3
  vertex 20.4 -22.0 -16.2
 endloop
endfacet
facet normal -0.17 -0.72 -0.67
 outer loop
  vertex 23.9 -23.9 -16.3
  vertex 17.6 -18.8 -20.2
  vertex 22.7 -18.0 -22.2
 endloop
endfacet
facet normal -0.51 -0.44 -0.74
 outer loop
  vertex 20.8 -16.8 -22.8
  vertex 18.0 -11.3 -24.1
  vertex 21.6 -9.8 -27.4
 endloop
endfacet
facet normal -0.65 -0.14 -0.75
 outer loop
  vertex 21.6 -9.8 -27.4
  vertex 18.0 -11.3 -24.1
  vertex 23.1 -6.5 -29.4
 endloop
endfacet
facet normal -0.66 -0.11 -0.74
 outer loop
  vertex 23.1 -6.5 -29.4
  vertex 18.0 -11.3 -24.1
  vertex 22.3 -5.3 -28.9
 endloop
endfacet
facet normal -0.17 -0.99 -0.01
 outer loop
  vertex 22.2 -40.4 2.2
  vertex 18.0 -39.7 3.9
  vertex 18.0 -39.7 1.6
 endloop
endfacet
facet normal -0.31 -0.41 0.86
 outer loop
  vertex 18.0 -39.7 3.9
  vertex 22.4 -39.5 5.6
  vertex 19.7 -37.5 5.6
 endloop
endfacet
facet normal -0.77 -0.23 -0.59
 outer loop
  vertex 18.4 -36.5 0.2
  vertex 21.0 -35.0 -3.8
  vertex 19.7 -37.6 -1.1
 endloop
endfacet
facet normal -0.40 -0.87 -0.29
 outer loop
  vertex 21.0 -35.0 -3.8
  vertex 17.4 -33.0 -4.7
  vertex 18.2 -33.0 -6.0
 endloop
endfacet
facet normal -0.46 -0.46 0.76
 outer loop
  vertex 21.0 -35.0 -3.8
  vertex 21.1 -34.1 -3.2
  vertex 17.4 -33.0 -4.7
 endloop
endfacet
facet normal -0.37 0.09 0.93
 outer loop
  vertex 18.5 -31.1 -4.5
  vertex 17.4 -33.0 -4.7
  vertex 21.1 -34.1 -3.2
 endloop
endfacet
facet normal -0.54 -0.38 -0.75
 outer loop
  vertex 20.8 -28.3 -9.6
  vertex 20.7 -31.0 -8.1
  vertex 17.4 -33.0 -4.7
 endloop
endfacet
facet normal -0.86 0.50 -0.11
 outer loop
  vertex 18.5 -31.1 -4.5
  vertex 20.8 -28.3 -9.6
  vertex 17.4 -33.0 -4.7
 endloop
endfacet
facet normal -0.72 -0.30 0.63
 outer loop
  vertex 21.6 -21.2 -12.2
  vertex 15.6 -13.9 -15.7
  vertex 20.4 -21.7 -13.8
 endloop
endfacet
facet normal -0.62 -0.15 0.77
 outer loop
  vertex 21.0 -16.5 -11.8
  vertex 15.6 -13.9 -15.7
  vertex 21.6 -21.2 -12.2
 endloop
endfacet
facet normal -0.24 -0.68 -0.70
 outer loop
  vertex 15.4 -16.4 -21.4
  vertex 20.8 -16.8 -22.8
  vertex 22.7 -18.0 -22.2
 endloop
endfacet
facet normal -0.66 -0.12 -0.74
 outer loop
  vertex 18.0 -11.3 -24.1
  vertex 17.2 -8.4 -23.8
  vertex 22.3 -5.3 -28.9
 endloop
endfacet
facet normal -0.06 0.75 0.66
 outer loop
  vertex 25.1 -9.8 -16.6
  vertex 22.1 -7.9 -19.0
  vertex 20.7 -10.6 -16.1
 endloop
endfacet
facet normal 0.12 0.83 0.54
 outer loop
  vertex 16.6 -6.1 -20.6
  vertex 22.1 -7.9 -19.0
  vertex 23.8 -4.5 -24.6
 endloop
endfacet
facet normal -0.32 -0.64 -0.70
 outer loop
  vertex 19.7 -37.6 -1.1
  vertex 18.0 -39.7 1.6
  vertex 15.4 -37.3 0.6
 endloop
endfacet
facet normal -0.37 0.90 -0.22
 outer loop
  vertex 20.7 -35.3 1.1
  vertex 18.4 -36.5 0.2
  vertex 16.1 -36.4 4.7
 endloop
endfacet
facet normal -0.07 0.50 0.86
 outer loop
  vertex 16.1 -36.4 4.7
  vertex 19.7 -37.5 5.6
  vertex 22.1 -35.8 4.8
 endloop
endfacet
facet normal -0.77 0.41 -0.50
 outer loop
  vertex 17.4 -33.0 -4.7
  vertex 20.7 -31.0 -8.1
  vertex 18.2 -33.0 -6.0
 endloop
endfacet
facet normal -0.71 -0.70 0.11
 outer loop
  vertex 20.4 -22.0 -16.2
  vertex 20.4 -21.7 -13.8
  vertex 17.0 -18.9 -18.1
 endloop
endfacet
facet normal -0.59 -0.78 -0.22
 outer loop
  vertex 17.0 -18.9 -18.1
  vertex 17.6 -18.8 -20.2
  vertex 20.4 -22.0 -16.2
 endloop
endfacet
facet normal -0.23 -0.59 -0.77
 outer loop
  vertex 15.4 -16.4 -21.4
  vertex 22.7 -18.0 -22.2
  vertex 17.6 -18.8 -20.2
 endloop
endfacet
facet normal -0.40 0.39 0.83
 outer loop
  vertex 21.0 -16.5 -11.8
  vertex 18.2 -13.1 -14.8
  vertex 15.6 -13.9 -15.7
 endloop
endfacet
facet normal -0.71 0.03 -0.70
 outer loop
  vertex 16.3 -6.5 -22.9
  vertex 22.3 -5.3 -28.9
  vertex 17.2 -8.4 -23.8
 endloop
endfacet
facet normal -0.52 0.77 -0.37
 outer loop
  vertex 16.3 -6.5 -22.9
  vertex 18.3 -5.4 -23.4
  vertex 22.3 -5.3 -28.9
 endloop
endfacet
facet normal 0.18 -0.98 -0.01
 outer loop
  vertex 18.0 -39.7 1.6
  vertex 18.0 -39.7 3.9
  vertex 14.5 -40.4 2.7
 endloop
endfacet
facet normal -0.27 0.59 -0.76
 outer loop
  vertex 15.4 -37.3 0.6
  vertex 18.4 -36.5 0.2
  vertex 19.7 -37.6 -1.1
 endloop
endfacet
facet normal -0.67 -0.71 -0.23
 outer loop
  vertex 15.4 -16.4 -21.4
  vertex 17.6 -18.8 -20.2
  vertex 17.0 -18.9 -18.1
 endloop
endfacet
facet normal -0.81 -0.49 0.33
 outer loop
  vertex 20.4 -21.7 -13.8
  vertex 16.3 -16.3 -16.0
  vertex 17.0 -18.9 -18.1
 endloop
endfacet
facet normal -0.73 -0.31 0.61
 outer loop
  vertex 16.3 -16.3 -16.0
  vertex 20.4 -21.7 -13.8
  vertex 15.6 -13.9 -15.7
 endloop
endfacet
facet normal 0.02 0.44 0.90
 outer loop
  vertex 18.2 -13.1 -14.8
  vertex 20.7 -10.6 -16.1
  vertex 13.4 -10.7 -15.9
 endloop
endfacet
facet normal 0.04 0.72 0.69
 outer loop
  vertex 16.6 -6.1 -20.6
  vertex 20.7 -10.6 -16.1
  vertex 22.1 -7.9 -19.0
 endloop
endfacet
facet normal 0.03 -0.91 0.40
 outer loop
  vertex 13.2 -39.5 4.8
  vertex 14.5 -40.4 2.7
  vertex 18.0 -39.7 3.9
 endloop
endfacet
facet normal 0.11 -0.65 0.75
 outer loop
  vertex 19.7 -37.5 5.6
  vertex 13.2 -39.5 4.8
  vertex 18.0 -39.7 3.9
 endloop
endfacet
facet normal -0.27 -0.43 -0.86
 outer loop
  vertex 13.9 -12.3 -22.9
  vertex 20.8 -16.8 -22.8
  vertex 15.4 -16.4 -21.4
 endloop
endfacet
facet normal -0.19 -0.32 -0.93
 outer loop
  vertex 18.0 -11.3 -24.1
  vertex 20.8 -16.8 -22.8
  vertex 13.9 -12.3 -22.9
 endloop
endfacet
facet normal -0.28 -0.14 0.95
 outer loop
  vertex 18.2 -13.1 -14.8
  vertex 13.4 -10.7 -15.9
  vertex 15.6 -13.9 -15.7
 endloop
endfacet
facet normal 0.13 0.76 0.64
 outer loop
  vertex 20.7 -10.6 -16.1
  vertex 16.6 -6.1 -20.6
  vertex 12.2 -8.0 -17.4
 endloop
endfacet
facet normal -0.08 0.98 0.19
 outer loop
  vertex 18.3 -5.4 -23.4
  vertex 11.8 -6.5 -20.7
  vertex 16.6 -6.1 -20.6
 endloop
endfacet
facet normal -0.12 -0.65 -0.75
 outer loop
  vertex 12.6 -38.5 1.4
  vertex 18.0 -39.7 1.6
  vertex 14.5 -40.4 2.7
 endloop
endfacet
facet normal -0.78 -0.62 -0.11
 outer loop
  vertex 10.7 -11.0 -18.6
  vertex 15.4 -16.4 -21.4
  vertex 17.0 -18.9 -18.1
 endloop
endfacet
facet normal -0.46 -0.46 -0.76
 outer loop
  vertex 11.9 -12.0 -21.8
  vertex 13.9 -12.3 -22.9
  vertex 15.4 -16.4 -21.4
 endloop
endfacet
facet normal 0.01 0.50 0.87
 outer loop
  vertex 12.2 -8.0 -17.4
  vertex 13.4 -10.7 -15.9
  vertex 20.7 -10.6 -16.1
 endloop
endfacet
facet normal -0.41 0.33 -0.85
 outer loop
  vertex 16.3 -6.5 -22.9
  vertex 11.8 -6.5 -20.7
  vertex 18.3 -5.4 -23.4
 endloop
endfacet
facet normal -0.07 -0.44 -0.90
 outer loop
  vertex 15.4 -37.3 0.6
  vertex 18.0 -39.7 1.6
  vertex 12.6 -38.5 1.4
 endloop
endfacet
facet normal -0.02 -0.29 0.96
 outer loop
  vertex 19.7 -37.5 5.6
  vertex 11.7 -37.5 5.4
  vertex 13.2 -39.5 4.8
 endloop
endfacet
facet normal -0.02 0.60 0.80
 outer loop
  vertex 16.1 -36.4 4.7
  vertex 11.7 -37.5 5.4
  vertex 19.7 -37.5 5.6
 endloop
endfacet
facet normal -0.27 0.62 -0.74
 outer loop
  vertex 11.7 -36.6 2.6
  vertex 18.4 -36.5 0.2
  vertex 15.4 -37.3 0.6
 endloop
endfacet
facet normal -0.02 1.00 -0.05
 outer loop
  vertex 18.4 -36.5 0.2
  vertex 11.7 -36.6 2.6
  vertex 16.1 -36.4 4.7
 endloop
endfacet
facet normal -0.19 0.93 0.31
 outer loop
  vertex 11.7 -36.6 2.6
  vertex 11.7 -37.5 5.4
  vertex 16.1 -36.4 4.7
 endloop
endfacet
facet normal -0.74 -0.56 0.37
 outer loop
  vertex 17.0 -18.9 -18.1
  vertex 12.2 -12.1 -17.2
  vertex 10.7 -11.0 -18.6
 endloop
endfacet
facet normal -0.71 -0.55 0.44
 outer loop
  vertex 16.3 -16.3 -16.0
  vertex 12.2 -12.1 -17.2
  vertex 17.0 -18.9 -18.1
 endloop
endfacet
facet normal -0.52 -0.28 0.81
 outer loop
  vertex 15.6 -13.9 -15.7
  vertex 12.2 -12.1 -17.2
  vertex 16.3 -16.3 -16.0
 endloop
endfacet
facet normal -0.54 -0.32 0.78
 outer loop
  vertex 13.4 -10.7 -15.9
  vertex 12.2 -12.1 -17.2
  vertex 15.6 -13.9 -15.7
 endloop
endfacet
facet normal -0.28 0.01 -0.96
 outer loop
  vertex 17.2 -8.4 -23.8
  vertex 18.0 -11.3 -24.1
  vertex 13.9 -12.3 -22.9
 endloop
endfacet
facet normal -0.29 0.31 -0.91
 outer loop
  vertex 11.5 -8.6 -22.1
  vertex 16.3 -6.5 -22.9
  vertex 17.2 -8.4 -23.8
 endloop
endfacet
facet normal -0.37 0.53 -0.76
 outer loop
  vertex 11.8 -6.5 -20.7
  vertex 16.3 -6.5 -22.9
  vertex 11.5 -8.6 -22.1
 endloop
endfacet
facet normal -0.77 -0.64 -0.07
 outer loop
  vertex 10.7 -11.0 -18.6
  vertex 11.9 -12.0 -21.8
  vertex 15.4 -16.4 -21.4
 endloop
endfacet
facet normal -0.30 0.02 -0.95
 outer loop
  vertex 11.5 -8.6 -22.1
  vertex 17.2 -8.4 -23.8
  vertex 13.9 -12.3 -22.9
 endloop
endfacet
facet normal -0.08 0.89 0.44
 outer loop
  vertex 16.6 -6.1 -20.6
  vertex 11.8 -6.5 -20.7
  vertex 12.2 -8.0 -17.4
 endloop
endfacet
facet normal -0.37 -0.76 -0.53
 outer loop
  vertex 14.5 -40.4 2.7
  vertex 10.9 -38.9 3.2
  vertex 12.6 -38.5 1.4
 endloop
endfacet
facet normal -0.34 -0.92 0.17
 outer loop
  vertex 13.2 -39.5 4.8
  vertex 10.9 -38.9 3.2
  vertex 14.5 -40.4 2.7
 endloop
endfacet
facet normal -0.39 0.33 -0.86
 outer loop
  vertex 12.6 -38.5 1.4
  vertex 11.7 -36.6 2.6
  vertex 15.4 -37.3 0.6
 endloop
endfacet
facet normal -0.46 -0.11 -0.88
 outer loop
  vertex 11.9 -12.0 -21.8
  vertex 11.5 -8.6 -22.1
  vertex 13.9 -12.3 -22.9
 endloop
endfacet
facet normal -0.03 0.90 0.44
 outer loop
  vertex 12.2 -8.0 -17.4
  vertex 11.8 -6.5 -20.7
  vertex 10.8 -7.6 -18.4
 endloop
endfacet
facet normal -0.55 -0.60 0.58
 outer loop
  vertex 10.9 -38.9 3.2
  vertex 13.2 -39.5 4.8
  vertex 11.7 -37.5 5.4
 endloop
endfacet
facet normal -0.31 0.90 0.30
 outer loop
  vertex 11.7 -36.6 2.6
  vertex 10.7 -37.4 4.0
  vertex 11.7 -37.5 5.4
 endloop
endfacet
facet normal -0.72 -0.04 0.70
 outer loop
  vertex 13.4 -10.7 -15.9
  vertex 10.8 -7.6 -18.4
  vertex 10.7 -11.0 -18.6
 endloop
endfacet
facet normal -0.71 -0.09 0.70
 outer loop
  vertex 12.2 -12.1 -17.2
  vertex 13.4 -10.7 -15.9
  vertex 10.7 -11.0 -18.6
 endloop
endfacet
facet normal -0.52 0.23 0.82
 outer loop
  vertex 10.8 -7.6 -18.4
  vertex 13.4 -10.7 -15.9
  vertex 12.2 -8.0 -17.4
 endloop
endfacet
facet normal -0.80 -0.33 0.50
 outer loop
  vertex 11.7 -37.5 5.4
  vertex 10.7 -37.4 4.0
  vertex 10.9 -38.9 3.2
 endloop
endfacet
facet normal -0.84 0.18 -0.51
 outer loop
  vertex 10.7 -37.4 4.0
  vertex 11.7 -36.6 2.6
  vertex 10.9 -38.9 3.2
 endloop
endfacet
facet normal -0.72 0.10 -0.69
 outer loop
  vertex 10.9 -38.9 3.2
  vertex 11.7 -36.6 2.6
  vertex 12.6 -38.5 1.4
 endloop
endfacet
facet normal -0.90 -0.38 -0.20
 outer loop
  vertex 11.9 -12.0 -21.8
  vertex 10.7 -11.0 -18.6
  vertex 10.3 -9.2 -20.2
 endloop
endfacet
facet normal -0.82 -0.12 -0.56
 outer loop
  vertex 10.3 -9.2 -20.2
  vertex 11.5 -8.6 -22.1
  vertex 11.9 -12.0 -21.8
 endloop
endfacet
facet normal -0.97 -0.00 0.25
 outer loop
  vertex 10.8 -7.6 -18.4
  vertex 10.3 -9.2 -20.2
  vertex 10.7 -11.0 -18.6
 endloop
endfacet
facet normal -0.83 0.36 -0.42
 outer loop
  vertex 10.3 -9.2 -20.2
  vertex 11.8 -6.5 -20.7
  vertex 11.5 -8.6 -22.1
 endloop
endfacet
facet normal -0.89 0.43 -0.17
 outer loop
  vertex 10.3 -9.2 -20.2
  vertex 10.8 -7.6 -18.4
  vertex 11.8 -6.5 -20.7
 endloop
endfacet
facet normal 0.79 -0.01 0.62
 outer loop
  vertex -10.3 -40.5 5.5
  vertex -8.8 -40.8 3.5
  vertex -8.7 -38.4 3.4
 endloop
endfacet
facet normal 0.77 -0.04 -0.64
 outer loop
  vertex -10.6 -40.8 1.3
  vertex -8.7 -38.4 3.4
  vertex -8.8 -40.8 3.5
 endloop
endfacet
facet normal 0.78 -0.07 -0.62
 outer loop
  vertex -8.7 -38.4 3.4
  vertex -10.6 -40.8 1.3
  vertex -10.2 -38.1 1.4
 endloop
endfacet
facet normal 0.68 0.17 0.72
 outer loop
  vertex -8.7 -38.4 3.4
  vertex -10.4 -38.5 5.1
  vertex -10.3 -40.5 5.5
 endloop
endfacet
facet normal 0.40 -0.86 -0.31
 outer loop
  vertex -8.8 -40.8 3.5
  vertex -11.9 -42.3 3.7
  vertex -10.6 -40.8 1.3
 endloop
endfacet
facet normal 0.42 -0.79 0.45
 outer loop
  vertex -10.3 -40.5 5.5
  vertex -11.9 -42.3 3.7
  vertex -8.8 -40.8 3.5
 endloop
endfacet
facet normal 0.48 -0.02 -0.88
 outer loop
  vertex -14.8 -38.5 -1.0
  vertex -10.2 -38.1 1.4
  vertex -10.6 -40.8 1.3
 endloop
endfacet
facet normal 0.45 0.87 -0.21
 outer loop
  vertex -10.2 -38.1 1.4
  vertex -11.6 -37.0 2.9
  vertex -8.7 -38.4 3.4
 endloop
endfacet
facet normal 0.70 -0.08 0.71
 outer loop
  vertex -12.8 -11.4 -16.6
  vertex -10.4 -11.9 -19.0
  vertex -11.1 -8.2 -17.9
 endloop
endfacet
facet normal 0.99 0.11 -0.08
 outer loop
  vertex -10.7 -11.2 -20.9
  vertex -11.0 -8.2 -20.8
  vertex -10.4 -11.9 -19.0
 endloop
endfacet
facet normal 0.99 0.16 0.03
 outer loop
  vertex -10.4 -11.9 -19.0
  vertex -11.0 -8.2 -20.8
  vertex -11.1 -8.2 -17.9
 endloop
endfacet
facet normal 0.17 0.86 -0.47
 outer loop
  vertex -14.8 -38.5 -1.0
  vertex -11.6 -37.0 2.9
  vertex -10.2 -38.1 1.4
 endloop
endfacet
facet normal 0.35 0.85 0.40
 outer loop
  vertex -8.7 -38.4 3.4
  vertex -11.6 -37.0 2.9
  vertex -10.4 -38.5 5.1
 endloop
endfacet
facet normal 0.79 -0.37 -0.49
 outer loop
  vertex -12.2 -12.6 -22.3
  vertex -10.7 -11.2 -20.9
  vertex -12.2 -14.6 -20.9
 endloop
endfacet
facet normal 0.88 -0.40 -0.27
 outer loop
  vertex -12.2 -14.6 -20.9
  vertex -10.7 -11.2 -20.9
  vertex -10.4 -11.9 -19.0
 endloop
endfacet
facet normal 0.62 0.10 -0.78
 outer loop
  vertex -11.0 -8.2 -20.8
  vertex -10.7 -11.2 -20.9
  vertex -12.2 -12.6 -22.3
 endloop
endfacet
facet normal 0.47 0.88 -0.01
 outer loop
  vertex -14.5 -6.4 -20.5
  vertex -11.1 -8.2 -17.9
  vertex -11.0 -8.2 -20.8
 endloop
endfacet
facet normal 0.05 -0.71 0.70
 outer loop
  vertex -14.6 -41.1 5.1
  vertex -11.9 -42.3 3.7
  vertex -10.3 -40.5 5.5
 endloop
endfacet
facet normal 0.05 0.18 0.98
 outer loop
  vertex -10.4 -38.5 5.1
  vertex -16.2 -38.2 5.3
  vertex -10.3 -40.5 5.5
 endloop
endfacet
facet normal 0.24 0.83 -0.51
 outer loop
  vertex -18.2 -36.9 -0.0
  vertex -11.6 -37.0 2.9
  vertex -14.8 -38.5 -1.0
 endloop
endfacet
facet normal 0.30 0.85 0.43
 outer loop
  vertex -10.4 -38.5 5.1
  vertex -11.6 -37.0 2.9
  vertex -14.3 -36.9 4.7
 endloop
endfacet
facet normal 0.68 -0.67 0.30
 outer loop
  vertex -14.6 -15.0 -16.5
  vertex -12.2 -14.6 -20.9
  vertex -10.4 -11.9 -19.0
 endloop
endfacet
facet normal 0.69 -0.43 -0.59
 outer loop
  vertex -12.2 -12.6 -22.3
  vertex -12.2 -14.6 -20.9
  vertex -13.7 -15.7 -21.9
 endloop
endfacet
facet normal 0.64 -0.30 0.70
 outer loop
  vertex -10.4 -11.9 -19.0
  vertex -12.8 -11.4 -16.6
  vertex -14.6 -15.0 -16.5
 endloop
endfacet
facet normal 0.12 0.32 0.94
 outer loop
  vertex -11.1 -8.2 -17.9
  vertex -13.0 -8.2 -17.6
  vertex -12.8 -11.4 -16.6
 endloop
endfacet
facet normal 0.40 0.43 -0.81
 outer loop
  vertex -15.1 -8.1 -22.8
  vertex -15.3 -6.3 -21.9
  vertex -11.0 -8.2 -20.8
 endloop
endfacet
facet normal 0.44 0.86 -0.24
 outer loop
  vertex -11.0 -8.2 -20.8
  vertex -15.3 -6.3 -21.9
  vertex -14.5 -6.4 -20.5
 endloop
endfacet
facet normal 0.14 -0.88 -0.46
 outer loop
  vertex -10.6 -40.8 1.3
  vertex -11.9 -42.3 3.7
  vertex -18.1 -42.3 1.7
 endloop
endfacet
facet normal 0.06 0.38 0.92
 outer loop
  vertex -16.2 -38.2 5.3
  vertex -10.4 -38.5 5.1
  vertex -14.3 -36.9 4.7
 endloop
endfacet
facet normal 0.28 -0.27 -0.92
 outer loop
  vertex -13.7 -15.7 -21.9
  vertex -16.9 -13.1 -23.6
  vertex -12.2 -12.6 -22.3
 endloop
endfacet
facet normal 0.43 0.19 -0.89
 outer loop
  vertex -15.1 -8.1 -22.8
  vertex -11.0 -8.2 -20.8
  vertex -12.2 -12.6 -22.3
 endloop
endfacet
facet normal 0.04 0.85 0.53
 outer loop
  vertex -11.1 -8.2 -17.9
  vertex -14.5 -6.4 -20.5
  vertex -13.0 -8.2 -17.6
 endloop
endfacet
facet normal 0.07 1.00 0.07
 outer loop
  vertex -18.5 -36.5 2.7
  vertex -14.3 -36.9 4.7
  vertex -11.6 -37.0 2.9
 endloop
endfacet
facet normal 0.98 -0.22 0.00
 outer loop
  vertex -15.3 -35.2 -5.9
  vertex -14.9 -33.5 -5.7
  vertex -15.2 -34.8 -4.1
 endloop
endfacet
facet normal 0.63 -0.77 -0.12
 outer loop
  vertex -12.2 -14.6 -20.9
  vertex -16.2 -17.9 -20.3
  vertex -13.7 -15.7 -21.9
 endloop
endfacet
facet normal 0.61 -0.76 -0.23
 outer loop
  vertex -12.2 -14.6 -20.9
  vertex -15.7 -18.2 -18.0
  vertex -16.2 -17.9 -20.3
 endloop
endfacet
facet normal 0.80 -0.45 0.39
 outer loop
  vertex -14.6 -15.0 -16.5
  vertex -15.7 -18.2 -18.0
  vertex -12.2 -14.6 -20.9
 endloop
endfacet
facet normal 0.45 -0.20 0.87
 outer loop
  vertex -12.8 -11.4 -16.6
  vertex -17.3 -13.7 -14.8
  vertex -14.6 -15.0 -16.5
 endloop
endfacet
facet normal 0.26 0.07 -0.96
 outer loop
  vertex -12.2 -12.6 -22.3
  vertex -16.9 -13.1 -23.6
  vertex -15.1 -8.1 -22.8
 endloop
endfacet
facet normal -0.18 0.30 0.94
 outer loop
  vertex -17.4 -9.1 -18.2
  vertex -12.8 -11.4 -16.6
  vertex -13.0 -8.2 -17.6
 endloop
endfacet
facet normal -0.19 0.78 0.60
 outer loop
  vertex -13.0 -8.2 -17.6
  vertex -14.5 -6.4 -20.5
  vertex -21.5 -6.6 -22.5
 endloop
endfacet
facet normal -0.06 -0.10 0.99
 outer loop
  vertex -14.6 -41.1 5.1
  vertex -10.3 -40.5 5.5
  vertex -16.2 -38.2 5.3
 endloop
endfacet
facet normal 0.07 0.99 -0.15
 outer loop
  vertex -18.2 -36.9 -0.0
  vertex -18.5 -36.5 2.7
  vertex -11.6 -37.0 2.9
 endloop
endfacet
facet normal 0.24 -0.44 -0.86
 outer loop
  vertex -10.6 -40.8 1.3
  vertex -18.4 -39.9 -1.4
  vertex -14.8 -38.5 -1.0
 endloop
endfacet
facet normal 0.12 -0.77 -0.62
 outer loop
  vertex -10.6 -40.8 1.3
  vertex -18.1 -42.3 1.7
  vertex -18.4 -39.9 -1.4
 endloop
endfacet
facet normal 0.19 -0.28 -0.94
 outer loop
  vertex -18.2 -38.0 -1.8
  vertex -14.8 -38.5 -1.0
  vertex -18.4 -39.9 -1.4
 endloop
endfacet
facet normal 0.24 0.83 -0.51
 outer loop
  vertex -18.2 -38.0 -1.8
  vertex -18.2 -36.9 -0.0
  vertex -14.8 -38.5 -1.0
 endloop
endfacet
facet normal 0.59 -0.08 -0.80
 outer loop
  vertex -15.3 -35.2 -5.9
  vertex -17.1 -31.7 -7.5
  vertex -14.9 -33.5 -5.7
 endloop
endfacet
facet normal 0.47 0.66 0.58
 outer loop
  vertex -15.2 -34.8 -4.1
  vertex -14.9 -33.5 -5.7
  vertex -18.6 -30.2 -6.6
 endloop
endfacet
facet normal 0.80 -0.45 0.40
 outer loop
  vertex -14.6 -15.0 -16.5
  vertex -17.8 -18.3 -13.7
  vertex -15.7 -18.2 -18.0
 endloop
endfacet
facet normal 0.76 -0.61 -0.24
 outer loop
  vertex -18.1 -20.9 -18.7
  vertex -16.2 -17.9 -20.3
  vertex -15.7 -18.2 -18.0
 endloop
endfacet
facet normal 0.17 -0.39 -0.91
 outer loop
  vertex -18.6 -16.4 -22.5
  vertex -16.9 -13.1 -23.6
  vertex -13.7 -15.7 -21.9
 endloop
endfacet
facet normal -0.23 0.72 0.65
 outer loop
  vertex -21.5 -6.6 -22.5
  vertex -17.4 -9.1 -18.2
  vertex -13.0 -8.2 -17.6
 endloop
endfacet
facet normal 0.49 -0.86 0.17
 outer loop
  vertex -18.1 -36.3 -3.4
  vertex -15.3 -35.2 -5.9
  vertex -15.2 -34.8 -4.1
 endloop
endfacet
facet normal 0.22 -0.96 -0.19
 outer loop
  vertex -18.1 -36.3 -3.4
  vertex -20.4 -36.3 -5.8
  vertex -15.3 -35.2 -5.9
 endloop
endfacet
facet normal 0.49 -0.16 -0.86
 outer loop
  vertex -15.3 -35.2 -5.9
  vertex -18.9 -33.4 -8.2
  vertex -17.1 -31.7 -7.5
 endloop
endfacet
facet normal 0.68 0.72 -0.12
 outer loop
  vertex -14.9 -33.5 -5.7
  vertex -17.1 -31.7 -7.5
  vertex -18.6 -30.2 -6.6
 endloop
endfacet
facet normal 0.75 -0.66 -0.04
 outer loop
  vertex -18.1 -20.9 -18.7
  vertex -15.7 -18.2 -18.0
  vertex -19.3 -22.6 -14.5
 endloop
endfacet
facet normal 0.83 -0.37 0.42
 outer loop
  vertex -19.3 -22.6 -14.5
  vertex -15.7 -18.2 -18.0
  vertex -17.8 -18.3 -13.7
 endloop
endfacet
facet normal 0.19 -0.69 -0.70
 outer loop
  vertex -16.2 -17.9 -20.3
  vertex -18.6 -16.4 -22.5
  vertex -13.7 -15.7 -21.9
 endloop
endfacet
facet normal 0.69 -0.13 -0.71
 outer loop
  vertex -21.5 -7.3 -29.0
  vertex -15.1 -8.1 -22.8
  vertex -16.9 -13.1 -23.6
 endloop
endfacet
facet normal 0.67 0.38 -0.64
 outer loop
  vertex -15.1 -8.1 -22.8
  vertex -21.5 -7.3 -29.0
  vertex -15.3 -6.3 -21.9
 endloop
endfacet
facet normal 0.22 0.97 -0.10
 outer loop
  vertex -20.7 -5.4 -25.0
  vertex -14.5 -6.4 -20.5
  vertex -15.3 -6.3 -21.9
 endloop
endfacet
facet normal 0.41 0.60 0.69
 outer loop
  vertex -18.1 -36.3 -3.4
  vertex -19.3 -36.5 -2.5
  vertex -18.2 -38.0 -1.8
 endloop
endfacet
facet normal -0.15 0.61 0.78
 outer loop
  vertex -19.9 -37.3 4.0
  vertex -16.2 -38.2 5.3
  vertex -14.3 -36.9 4.7
 endloop
endfacet
facet normal 0.83 0.49 -0.28
 outer loop
  vertex -18.2 -38.0 -1.8
  vertex -19.3 -36.5 -2.5
  vertex -18.2 -36.9 -0.0
 endloop
endfacet
facet normal -0.12 0.89 0.44
 outer loop
  vertex -14.3 -36.9 4.7
  vertex -18.5 -36.5 2.7
  vertex -19.9 -37.3 4.0
 endloop
endfacet
facet normal 0.15 -0.67 -0.72
 outer loop
  vertex -20.4 -36.3 -5.8
  vertex -18.9 -33.4 -8.2
  vertex -15.3 -35.2 -5.9
 endloop
endfacet
facet normal 0.62 -0.35 -0.70
 outer loop
  vertex -17.1 -31.7 -7.5
  vertex -18.9 -33.4 -8.2
  vertex -19.1 -30.3 -10.0
 endloop
endfacet
facet normal 0.76 -0.07 -0.65
 outer loop
  vertex -18.8 -28.3 -9.8
  vertex -17.1 -31.7 -7.5
  vertex -19.1 -30.3 -10.0
 endloop
endfacet
facet normal 0.78 0.57 0.28
 outer loop
  vertex -18.8 -28.3 -9.8
  vertex -18.6 -30.2 -6.6
  vertex -17.1 -31.7 -7.5
 endloop
endfacet
facet normal 0.92 -0.36 0.13
 outer loop
  vertex -19.8 -24.1 -15.2
  vertex -18.1 -20.9 -18.7
  vertex -19.3 -22.6 -14.5
 endloop
endfacet
facet normal 0.70 -0.36 0.61
 outer loop
  vertex -20.2 -21.4 -12.8
  vertex -19.3 -22.6 -14.5
  vertex -17.8 -18.3 -13.7
 endloop
endfacet
facet normal 0.31 -0.59 -0.75
 outer loop
  vertex -18.6 -16.4 -22.5
  vertex -16.2 -17.9 -20.3
  vertex -18.1 -20.9 -18.7
 endloop
endfacet
facet normal 0.55 0.15 0.82
 outer loop
  vertex -14.6 -15.0 -16.5
  vertex -20.4 -17.0 -12.3
  vertex -17.8 -18.3 -13.7
 endloop
endfacet
facet normal 0.56 0.11 0.82
 outer loop
  vertex -17.3 -13.7 -14.8
  vertex -20.4 -17.0 -12.3
  vertex -14.6 -15.0 -16.5
 endloop
endfacet
facet normal 0.73 0.19 -0.66
 outer loop
  vertex -21.5 -7.3 -29.0
  vertex -20.1 -6.2 -27.1
  vertex -15.3 -6.3 -21.9
 endloop
endfacet
facet normal -0.13 0.92 0.38
 outer loop
  vertex -20.7 -5.4 -25.0
  vertex -21.5 -6.6 -22.5
  vertex -14.5 -6.4 -20.5
 endloop
endfacet
facet normal 0.30 0.92 -0.25
 outer loop
  vertex -20.1 -6.2 -27.1
  vertex -20.7 -5.4 -25.0
  vertex -15.3 -6.3 -21.9
 endloop
endfacet
facet normal -0.00 -1.00 -0.01
 outer loop
  vertex -18.1 -42.3 1.7
  vertex -11.9 -42.3 3.7
  vertex -23.7 -42.3 3.1
 endloop
endfacet
facet normal 0.46 -0.68 -0.58
 outer loop
  vertex -22.1 -41.1 -2.8
  vertex -18.4 -39.9 -1.4
  vertex -18.1 -42.3 1.7
 endloop
endfacet
facet normal -0.03 -0.79 0.62
 outer loop
  vertex -14.6 -41.1 5.1
  vertex -23.7 -42.3 3.1
  vertex -11.9 -42.3 3.7
 endloop
endfacet
facet normal 0.79 -0.25 -0.56
 outer loop
  vertex -20.4 -36.3 -5.8
  vertex -18.2 -38.0 -1.8
  vertex -18.4 -39.9 -1.4
 endloop
endfacet
facet normal -0.12 -0.13 0.98
 outer loop
  vertex -16.2 -38.2 5.3
  vertex -23.6 -40.6 4.1
  vertex -14.6 -41.1 5.1
 endloop
endfacet
facet normal -0.20 0.13 0.97
 outer loop
  vertex -16.2 -38.2 5.3
  vertex -22.9 -38.9 4.0
  vertex -23.6 -40.6 4.1
 endloop
endfacet
facet normal 0.63 -0.52 -0.58
 outer loop
  vertex -20.4 -36.3 -5.8
  vertex -18.1 -36.3 -3.4
  vertex -18.2 -38.0 -1.8
 endloop
endfacet
facet normal -0.22 0.44 0.87
 outer loop
  vertex -19.9 -37.3 4.0
  vertex -22.9 -38.9 4.0
  vertex -16.2 -38.2 5.3
 endloop
endfacet
facet normal 0.52 0.85 -0.08
 outer loop
  vertex -19.3 -36.5 -2.5
  vertex -18.5 -36.5 2.7
  vertex -18.2 -36.9 -0.0
 endloop
endfacet
facet normal 0.04 0.36 0.93
 outer loop
  vertex -22.4 -31.1 -5.2
  vertex -18.1 -36.3 -3.4
  vertex -15.2 -34.8 -4.1
 endloop
endfacet
facet normal 0.73 -0.29 -0.62
 outer loop
  vertex -18.9 -33.4 -8.2
  vertex -21.6 -26.2 -14.9
  vertex -19.1 -30.3 -10.0
 endloop
endfacet
facet normal 0.15 0.55 0.82
 outer loop
  vertex -18.6 -30.2 -6.6
  vertex -22.4 -31.1 -5.2
  vertex -15.2 -34.8 -4.1
 endloop
endfacet
facet normal 0.90 0.41 0.18
 outer loop
  vertex -20.0 -24.7 -12.0
  vertex -18.6 -30.2 -6.6
  vertex -18.8 -28.3 -9.8
 endloop
endfacet
facet normal 0.95 -0.14 -0.29
 outer loop
  vertex -19.1 -30.3 -10.0
  vertex -19.8 -24.1 -15.2
  vertex -18.8 -28.3 -9.8
 endloop
endfacet
facet normal 0.92 0.38 0.12
 outer loop
  vertex -19.8 -24.1 -15.2
  vertex -20.0 -24.7 -12.0
  vertex -18.8 -28.3 -9.8
 endloop
endfacet
facet normal 0.95 -0.30 -0.00
 outer loop
  vertex -19.8 -24.1 -15.2
  vertex -19.3 -22.6 -14.5
  vertex -20.0 -24.7 -12.0
 endloop
endfacet
facet normal 0.91 0.16 0.37
 outer loop
  vertex -20.0 -24.7 -12.0
  vertex -19.3 -22.6 -14.5
  vertex -20.2 -21.4 -12.8
 endloop
endfacet
facet normal 0.40 -0.56 -0.73
 outer loop
  vertex -21.3 -20.1 -21.2
  vertex -18.6 -16.4 -22.5
  vertex -18.1 -20.9 -18.7
 endloop
endfacet
facet normal 0.46 -0.10 0.88
 outer loop
  vertex -17.8 -18.3 -13.7
  vertex -20.4 -17.0 -12.3
  vertex -20.2 -21.4 -12.8
 endloop
endfacet
facet normal 0.50 -0.49 -0.72
 outer loop
  vertex -20.4 -14.8 -24.8
  vertex -16.9 -13.1 -23.6
  vertex -18.6 -16.4 -22.5
 endloop
endfacet
facet normal 0.48 -0.41 -0.77
 outer loop
  vertex -16.9 -13.1 -23.6
  vertex -20.4 -14.8 -24.8
  vertex -22.6 -9.1 -29.2
 endloop
endfacet
facet normal 0.04 0.56 0.83
 outer loop
  vertex -24.0 -11.1 -16.2
  vertex -17.3 -13.7 -14.8
  vertex -12.8 -11.4 -16.6
 endloop
endfacet
facet normal 0.57 -0.28 -0.77
 outer loop
  vertex -22.6 -9.1 -29.2
  vertex -21.5 -7.3 -29.0
  vertex -16.9 -13.1 -23.6
 endloop
endfacet
facet normal 0.04 0.64 0.77
 outer loop
  vertex -12.8 -11.4 -16.6
  vertex -17.4 -9.1 -18.2
  vertex -24.0 -11.1 -16.2
 endloop
endfacet
facet normal 0.01 -1.00 0.05
 outer loop
  vertex -23.7 -42.3 3.1
  vertex -24.0 -42.5 -0.7
  vertex -18.1 -42.3 1.7
 endloop
endfacet
facet normal -0.12 -0.50 0.86
 outer loop
  vertex -14.6 -41.1 5.1
  vertex -23.6 -40.6 4.1
  vertex -23.7 -42.3 3.1
 endloop
endfacet
facet normal 0.46 -0.59 -0.67
 outer loop
  vertex -18.4 -39.9 -1.4
  vertex -22.1 -41.1 -2.8
  vertex -20.4 -36.3 -5.8
 endloop
endfacet
facet normal -0.19 0.91 0.37
 outer loop
  vertex -18.5 -36.5 2.7
  vertex -24.2 -36.7 0.2
  vertex -19.9 -37.3 4.0
 endloop
endfacet
facet normal 0.25 0.82 0.52
 outer loop
  vertex -23.9 -35.1 -2.5
  vertex -19.3 -36.5 -2.5
  vertex -18.1 -36.3 -3.4
 endloop
endfacet
facet normal 0.15 0.56 0.81
 outer loop
  vertex -18.6 -30.2 -6.6
  vertex -23.9 -25.7 -8.7
  vertex -22.4 -31.1 -5.2
 endloop
endfacet
facet normal 0.49 -0.53 -0.69
 outer loop
  vertex -21.6 -26.2 -14.9
  vertex -19.8 -24.1 -15.2
  vertex -19.1 -30.3 -10.0
 endloop
endfacet
facet normal 0.58 0.64 0.50
 outer loop
  vertex -22.2 -24.3 -9.9
  vertex -18.6 -30.2 -6.6
  vertex -20.0 -24.7 -12.0
 endloop
endfacet
facet normal 0.73 -0.65 -0.22
 outer loop
  vertex -18.1 -20.9 -18.7
  vertex -19.8 -24.1 -15.2
  vertex -21.6 -26.2 -14.9
 endloop
endfacet
facet normal 0.32 -0.69 -0.65
 outer loop
  vertex -21.6 -26.2 -14.9
  vertex -21.3 -20.1 -21.2
  vertex -18.1 -20.9 -18.7
 endloop
endfacet
facet normal 0.51 0.24 0.83
 outer loop
  vertex -20.2 -21.4 -12.8
  vertex -23.7 -20.8 -10.9
  vertex -20.0 -24.7 -12.0
 endloop
endfacet
facet normal 0.42 -0.57 -0.71
 outer loop
  vertex -20.4 -14.8 -24.8
  vertex -18.6 -16.4 -22.5
  vertex -21.3 -20.1 -21.2
 endloop
endfacet
facet normal 0.05 0.58 0.81
 outer loop
  vertex -24.0 -11.1 -16.2
  vertex -20.4 -17.0 -12.3
  vertex -17.3 -13.7 -14.8
 endloop
endfacet
facet normal -0.05 0.78 0.62
 outer loop
  vertex -24.0 -11.1 -16.2
  vertex -17.4 -9.1 -18.2
  vertex -24.5 -8.5 -19.6
 endloop
endfacet
facet normal 0.67 0.31 -0.68
 outer loop
  vertex -20.1 -6.2 -27.1
  vertex -21.5 -7.3 -29.0
  vertex -22.1 -5.0 -28.6
 endloop
endfacet
facet normal 0.58 0.81 -0.13
 outer loop
  vertex -20.1 -6.2 -27.1
  vertex -22.1 -5.0 -28.6
  vertex -20.7 -5.4 -25.0
 endloop
endfacet
facet normal 0.20 -0.89 -0.40
 outer loop
  vertex -18.1 -42.3 1.7
  vertex -24.0 -42.5 -0.7
  vertex -22.1 -41.1 -2.8
 endloop
endfacet
facet normal 0.38 -0.59 -0.72
 outer loop
  vertex -24.8 -36.0 -8.4
  vertex -20.4 -36.3 -5.8
  vertex -22.1 -41.1 -2.8
 endloop
endfacet
facet normal 0.25 0.82 0.51
 outer loop
  vertex -24.2 -36.7 0.2
  vertex -19.3 -36.5 -2.5
  vertex -23.9 -35.1 -2.5
 endloop
endfacet
facet normal -0.04 1.00 0.01
 outer loop
  vertex -19.3 -36.5 -2.5
  vertex -24.2 -36.7 0.2
  vertex -18.5 -36.5 2.7
 endloop
endfacet
facet normal 0.14 0.56 0.82
 outer loop
  vertex -22.2 -24.3 -9.9
  vertex -23.9 -25.7 -8.7
  vertex -18.6 -30.2 -6.6
 endloop
endfacet
facet normal 0.65 0.44 0.62
 outer loop
  vertex -23.7 -20.8 -10.9
  vertex -22.2 -24.3 -9.9
  vertex -20.0 -24.7 -12.0
 endloop
endfacet
facet normal 0.47 -0.09 0.87
 outer loop
  vertex -20.4 -17.0 -12.3
  vertex -23.7 -20.8 -10.9
  vertex -20.2 -21.4 -12.8
 endloop
endfacet
facet normal -0.03 0.85 0.53
 outer loop
  vertex -21.5 -6.6 -22.5
  vertex -24.5 -8.5 -19.6
  vertex -17.4 -9.1 -18.2
 endloop
endfacet
facet normal 0.37 -0.60 -0.71
 outer loop
  vertex -24.8 -36.0 -8.4
  vertex -27.0 -32.5 -12.5
  vertex -20.4 -36.3 -5.8
 endloop
endfacet
facet normal 0.23 0.49 0.84
 outer loop
  vertex -22.4 -31.1 -5.2
  vertex -23.9 -35.1 -2.5
  vertex -18.1 -36.3 -3.4
 endloop
endfacet
facet normal 0.27 -0.69 -0.67
 outer loop
  vertex -27.0 -32.5 -12.5
  vertex -18.9 -33.4 -8.2
  vertex -20.4 -36.3 -5.8
 endloop
endfacet
facet normal 0.33 -0.57 -0.75
 outer loop
  vertex -27.0 -32.5 -12.5
  vertex -21.6 -26.2 -14.9
  vertex -18.9 -33.4 -8.2
 endloop
endfacet
facet normal 0.14 -0.58 -0.80
 outer loop
  vertex -25.4 -20.3 -21.7
  vertex -20.4 -14.8 -24.8
  vertex -21.3 -20.1 -21.2
 endloop
endfacet
facet normal 0.36 -0.48 -0.80
 outer loop
  vertex -24.3 -11.8 -28.4
  vertex -22.6 -9.1 -29.2
  vertex -20.4 -14.8 -24.8
 endloop
endfacet
facet normal 0.12 0.03 -0.99
 outer loop
  vertex -22.6 -9.1 -29.2
  vertex -26.0 -6.2 -29.5
  vertex -21.5 -7.3 -29.0
 endloop
endfacet
facet normal 0.16 0.22 -0.96
 outer loop
  vertex -26.0 -6.2 -29.5
  vertex -22.1 -5.0 -28.6
  vertex -21.5 -7.3 -29.0
 endloop
endfacet
facet normal 0.29 0.96 0.01
 outer loop
  vertex -22.1 -5.0 -28.6
  vertex -24.5 -4.2 -27.4
  vertex -20.7 -5.4 -25.0
 endloop
endfacet
facet normal 0.12 -0.88 -0.46
 outer loop
  vertex -22.1 -41.1 -2.8
  vertex -24.0 -42.5 -0.7
  vertex -25.9 -40.5 -5.1
 endloop
endfacet
facet normal -0.35 0.68 0.64
 outer loop
  vertex -19.9 -37.3 4.0
  vertex -30.4 -36.7 -2.5
  vertex -22.9 -38.9 4.0
 endloop
endfacet
facet normal -0.15 0.93 0.32
 outer loop
  vertex -19.9 -37.3 4.0
  vertex -24.2 -36.7 0.2
  vertex -30.4 -36.7 -2.5
 endloop
endfacet
facet normal 0.13 -0.71 -0.69
 outer loop
  vertex -21.6 -26.2 -14.9
  vertex -25.4 -20.3 -21.7
  vertex -21.3 -20.1 -21.2
 endloop
endfacet
facet normal 0.23 -0.67 -0.70
 outer loop
  vertex -21.6 -26.2 -14.9
  vertex -25.1 -24.0 -18.2
  vertex -25.4 -20.3 -21.7
 endloop
endfacet
facet normal 0.10 0.89 0.45
 outer loop
  vertex -26.4 -4.5 -25.7
  vertex -21.5 -6.6 -22.5
  vertex -20.7 -5.4 -25.0
 endloop
endfacet
facet normal 0.13 0.96 0.26
 outer loop
  vertex -26.4 -4.5 -25.7
  vertex -20.7 -5.4 -25.0
  vertex -24.5 -4.2 -27.4
 endloop
endfacet
facet normal 0.06 -0.90 -0.44
 outer loop
  vertex -28.2 -40.8 -4.7
  vertex -25.9 -40.5 -5.1
  vertex -24.0 -42.5 -0.7
 endloop
endfacet
facet normal 0.32 -0.62 -0.72
 outer loop
  vertex -25.9 -40.5 -5.1
  vertex -24.8 -36.0 -8.4
  vertex -22.1 -41.1 -2.8
 endloop
endfacet
facet normal -0.23 0.48 0.85
 outer loop
  vertex -23.9 -25.7 -8.7
  vertex -27.3 -28.8 -7.9
  vertex -22.4 -31.1 -5.2
 endloop
endfacet
facet normal 0.33 0.38 0.87
 outer loop
  vertex -23.9 -25.7 -8.7
  vertex -22.2 -24.3 -9.9
  vertex -23.7 -20.8 -10.9
 endloop
endfacet
facet normal 0.22 0.39 0.89
 outer loop
  vertex -23.7 -20.8 -10.9
  vertex -26.4 -21.4 -10.0
  vertex -23.9 -25.7 -8.7
 endloop
endfacet
facet normal 0.31 0.08 0.95
 outer loop
  vertex -20.4 -17.0 -12.3
  vertex -26.4 -21.4 -10.0
  vertex -23.7 -20.8 -10.9
 endloop
endfacet
facet normal 0.22 -0.62 -0.75
 outer loop
  vertex -25.4 -20.3 -21.7
  vertex -26.1 -15.6 -25.9
  vertex -20.4 -14.8 -24.8
 endloop
endfacet
facet normal 0.23 -0.61 -0.76
 outer loop
  vertex -26.1 -15.6 -25.9
  vertex -24.3 -11.8 -28.4
  vertex -20.4 -14.8 -24.8
 endloop
endfacet
facet normal 0.01 -0.30 -0.95
 outer loop
  vertex -24.3 -11.8 -28.4
  vertex -26.2 -9.6 -29.1
  vertex -22.6 -9.1 -29.2
 endloop
endfacet
facet normal -0.01 -0.12 -0.99
 outer loop
  vertex -26.0 -6.2 -29.5
  vertex -22.6 -9.1 -29.2
  vertex -26.2 -9.6 -29.1
 endloop
endfacet
facet normal 0.01 0.83 0.55
 outer loop
  vertex -26.4 -4.5 -25.7
  vertex -24.5 -8.5 -19.6
  vertex -21.5 -6.6 -22.5
 endloop
endfacet
facet normal 0.04 0.51 -0.86
 outer loop
  vertex -26.5 -4.7 -28.7
  vertex -22.1 -5.0 -28.6
  vertex -26.0 -6.2 -29.5
 endloop
endfacet
facet normal 0.07 0.92 -0.39
 outer loop
  vertex -26.5 -4.7 -28.7
  vertex -24.5 -4.2 -27.4
  vertex -22.1 -5.0 -28.6
 endloop
endfacet
facet normal -0.27 -0.96 0.07
 outer loop
  vertex -28.7 -41.3 -2.3
  vertex -24.0 -42.5 -0.7
  vertex -23.7 -42.3 3.1
 endloop
endfacet
facet normal -0.56 -0.41 0.72
 outer loop
  vertex -23.6 -40.6 4.1
  vertex -28.8 -40.1 0.4
  vertex -23.7 -42.3 3.1
 endloop
endfacet
facet normal -0.11 0.86 0.50
 outer loop
  vertex -24.2 -36.7 0.2
  vertex -23.9 -35.1 -2.5
  vertex -28.8 -35.2 -3.4
 endloop
endfacet
facet normal 0.36 -0.58 -0.73
 outer loop
  vertex -27.0 -32.5 -12.5
  vertex -27.1 -27.8 -16.3
  vertex -21.6 -26.2 -14.9
 endloop
endfacet
facet normal 0.35 -0.55 -0.76
 outer loop
  vertex -25.1 -24.0 -18.2
  vertex -21.6 -26.2 -14.9
  vertex -27.1 -27.8 -16.3
 endloop
endfacet
facet normal 0.04 0.42 0.91
 outer loop
  vertex -20.4 -17.0 -12.3
  vertex -27.7 -15.4 -12.6
  vertex -26.4 -21.4 -10.0
 endloop
endfacet
facet normal 0.10 0.60 0.79
 outer loop
  vertex -24.0 -11.1 -16.2
  vertex -28.5 -13.2 -14.1
  vertex -20.4 -17.0 -12.3
 endloop
endfacet
facet normal 0.08 0.57 0.82
 outer loop
  vertex -28.5 -13.2 -14.1
  vertex -27.7 -15.4 -12.6
  vertex -20.4 -17.0 -12.3
 endloop
endfacet
facet normal -0.17 0.98 -0.06
 outer loop
  vertex -26.5 -4.7 -28.7
  vertex -26.4 -4.5 -25.7
  vertex -24.5 -4.2 -27.4
 endloop
endfacet
facet normal -0.16 0.60 0.78
 outer loop
  vertex -23.9 -35.1 -2.5
  vertex -22.4 -31.1 -5.2
  vertex -28.8 -35.2 -3.4
 endloop
endfacet
facet normal -0.15 0.59 0.80
 outer loop
  vertex -22.4 -31.1 -5.2
  vertex -27.3 -28.8 -7.9
  vertex -28.8 -35.2 -3.4
 endloop
endfacet
facet normal 0.42 -0.56 -0.71
 outer loop
  vertex -27.1 -27.8 -16.3
  vertex -28.1 -23.0 -20.7
  vertex -25.1 -24.0 -18.2
 endloop
endfacet
facet normal 0.37 -0.64 -0.68
 outer loop
  vertex -28.1 -23.0 -20.7
  vertex -25.4 -20.3 -21.7
  vertex -25.1 -24.0 -18.2
 endloop
endfacet
facet normal 0.32 -0.60 -0.73
 outer loop
  vertex -29.0 -18.4 -24.9
  vertex -26.1 -15.6 -25.9
  vertex -25.4 -20.3 -21.7
 endloop
endfacet
facet normal -0.12 -0.51 -0.85
 outer loop
  vertex -29.5 -13.2 -26.9
  vertex -24.3 -11.8 -28.4
  vertex -26.1 -15.6 -25.9
 endloop
endfacet
facet normal -0.15 -0.42 -0.90
 outer loop
  vertex -29.5 -13.2 -26.9
  vertex -26.2 -9.6 -29.1
  vertex -24.3 -11.8 -28.4
 endloop
endfacet
facet normal -0.01 0.83 0.55
 outer loop
  vertex -24.5 -8.5 -19.6
  vertex -26.4 -4.5 -25.7
  vertex -31.3 -7.7 -20.9
 endloop
endfacet
facet normal -0.17 -0.96 -0.23
 outer loop
  vertex -28.7 -41.3 -2.3
  vertex -28.2 -40.8 -4.7
  vertex -24.0 -42.5 -0.7
 endloop
endfacet
facet normal -0.51 -0.79 0.33
 outer loop
  vertex -28.7 -41.3 -2.3
  vertex -23.7 -42.3 3.1
  vertex -28.8 -40.1 0.4
 endloop
endfacet
facet normal -0.55 0.26 0.79
 outer loop
  vertex -22.9 -38.9 4.0
  vertex -28.8 -40.1 0.4
  vertex -23.6 -40.6 4.1
 endloop
endfacet
facet normal 0.18 -0.62 -0.77
 outer loop
  vertex -25.9 -40.5 -5.1
  vertex -30.8 -35.4 -10.3
  vertex -24.8 -36.0 -8.4
 endloop
endfacet
facet normal -0.29 0.70 0.65
 outer loop
  vertex -30.4 -36.7 -2.5
  vertex -24.2 -36.7 0.2
  vertex -28.8 -35.2 -3.4
 endloop
endfacet
facet normal 0.32 -0.60 -0.73
 outer loop
  vertex -29.0 -18.4 -24.9
  vertex -25.4 -20.3 -21.7
  vertex -28.1 -23.0 -20.7
 endloop
endfacet
facet normal 0.02 -0.36 -0.93
 outer loop
  vertex -26.1 -15.6 -25.9
  vertex -29.0 -18.4 -24.9
  vertex -29.5 -13.2 -26.9
 endloop
endfacet
facet normal -0.13 0.83 0.54
 outer loop
  vertex -31.0 -12.0 -16.5
  vertex -28.5 -13.2 -14.1
  vertex -24.0 -11.1 -16.2
 endloop
endfacet
facet normal -0.12 0.77 0.62
 outer loop
  vertex -31.0 -12.0 -16.5
  vertex -24.0 -11.1 -16.2
  vertex -24.5 -8.5 -19.6
 endloop
endfacet
facet normal -0.44 0.33 -0.84
 outer loop
  vertex -29.8 -6.5 -27.7
  vertex -26.5 -4.7 -28.7
  vertex -26.0 -6.2 -29.5
 endloop
endfacet
facet normal -0.19 0.98 -0.06
 outer loop
  vertex -29.3 -5.1 -26.3
  vertex -26.4 -4.5 -25.7
  vertex -26.5 -4.7 -28.7
 endloop
endfacet
facet normal -0.00 -0.72 -0.70
 outer loop
  vertex -28.2 -40.8 -4.7
  vertex -30.8 -35.4 -10.3
  vertex -25.9 -40.5 -5.1
 endloop
endfacet
facet normal -0.54 0.37 0.75
 outer loop
  vertex -28.8 -40.1 0.4
  vertex -22.9 -38.9 4.0
  vertex -30.4 -36.7 -2.5
 endloop
endfacet
facet normal 0.14 -0.72 -0.68
 outer loop
  vertex -30.8 -35.4 -10.3
  vertex -27.0 -32.5 -12.5
  vertex -24.8 -36.0 -8.4
 endloop
endfacet
facet normal -0.07 0.58 0.81
 outer loop
  vertex -28.8 -35.2 -3.4
  vertex -27.3 -28.8 -7.9
  vertex -31.8 -33.6 -4.8
 endloop
endfacet
facet normal 0.00 -0.62 -0.78
 outer loop
  vertex -27.0 -32.5 -12.5
  vertex -31.2 -29.4 -15.0
  vertex -27.1 -27.8 -16.3
 endloop
endfacet
facet normal 0.05 -0.69 -0.72
 outer loop
  vertex -31.2 -29.4 -15.0
  vertex -30.7 -24.4 -19.8
  vertex -27.1 -27.8 -16.3
 endloop
endfacet
facet normal 0.11 -0.66 -0.75
 outer loop
  vertex -28.1 -23.0 -20.7
  vertex -27.1 -27.8 -16.3
  vertex -30.7 -24.4 -19.8
 endloop
endfacet
facet normal -0.02 0.27 0.96
 outer loop
  vertex -26.4 -21.4 -10.0
  vertex -27.3 -28.8 -7.9
  vertex -23.9 -25.7 -8.7
 endloop
endfacet
facet normal -0.10 0.39 0.92
 outer loop
  vertex -27.7 -15.4 -12.6
  vertex -33.3 -27.2 -8.2
  vertex -26.4 -21.4 -10.0
 endloop
endfacet
facet normal -0.46 -0.12 -0.88
 outer loop
  vertex -29.8 -6.5 -27.7
  vertex -26.2 -9.6 -29.1
  vertex -29.5 -13.2 -26.9
 endloop
endfacet
facet normal -0.05 0.71 0.70
 outer loop
  vertex -31.0 -12.0 -16.5
  vertex -24.5 -8.5 -19.6
  vertex -31.3 -7.7 -20.9
 endloop
endfacet
facet normal -0.43 -0.08 -0.90
 outer loop
  vertex -29.8 -6.5 -27.7
  vertex -26.0 -6.2 -29.5
  vertex -26.2 -9.6 -29.1
 endloop
endfacet
facet normal -0.53 0.67 -0.51
 outer loop
  vertex -29.8 -6.5 -27.7
  vertex -29.3 -5.1 -26.3
  vertex -26.5 -4.7 -28.7
 endloop
endfacet
facet normal -0.46 -0.84 -0.27
 outer loop
  vertex -30.8 -39.7 -3.7
  vertex -28.2 -40.8 -4.7
  vertex -28.7 -41.3 -2.3
 endloop
endfacet
facet normal -0.70 -0.67 0.27
 outer loop
  vertex -28.8 -40.1 0.4
  vertex -30.8 -39.7 -3.7
  vertex -28.7 -41.3 -2.3
 endloop
endfacet
facet normal -0.84 -0.42 0.36
 outer loop
  vertex -32.0 -37.4 -3.9
  vertex -30.8 -39.7 -3.7
  vertex -28.8 -40.1 0.4
 endloop
endfacet
facet normal -0.14 -0.74 -0.66
 outer loop
  vertex -28.2 -40.8 -4.7
  vertex -32.2 -37.1 -8.1
  vertex -30.8 -35.4 -10.3
 endloop
endfacet
facet normal -0.71 0.23 0.67
 outer loop
  vertex -30.4 -36.7 -2.5
  vertex -32.0 -37.4 -3.9
  vertex -28.8 -40.1 0.4
 endloop
endfacet
facet normal -0.07 0.58 0.81
 outer loop
  vertex -31.8 -33.6 -4.8
  vertex -30.4 -36.7 -2.5
  vertex -28.8 -35.2 -3.4
 endloop
endfacet
facet normal 0.07 0.49 0.87
 outer loop
  vertex -31.8 -33.6 -4.8
  vertex -27.3 -28.8 -7.9
  vertex -33.3 -27.2 -8.2
 endloop
endfacet
facet normal 0.01 0.27 0.96
 outer loop
  vertex -33.3 -27.2 -8.2
  vertex -27.3 -28.8 -7.9
  vertex -26.4 -21.4 -10.0
 endloop
endfacet
facet normal -0.04 -0.46 -0.88
 outer loop
  vertex -31.3 -21.7 -21.2
  vertex -28.1 -23.0 -20.7
  vertex -30.7 -24.4 -19.8
 endloop
endfacet
facet normal -0.14 -0.68 -0.72
 outer loop
  vertex -31.3 -21.7 -21.2
  vertex -29.0 -18.4 -24.9
  vertex -28.1 -23.0 -20.7
 endloop
endfacet
facet normal -0.17 0.41 0.89
 outer loop
  vertex -27.7 -15.4 -12.6
  vertex -33.7 -22.2 -10.7
  vertex -33.3 -27.2 -8.2
 endloop
endfacet
facet normal -0.26 0.90 0.34
 outer loop
  vertex -31.3 -7.7 -20.9
  vertex -26.4 -4.5 -25.7
  vertex -29.3 -5.1 -26.3
 endloop
endfacet
facet normal -0.48 -0.82 -0.33
 outer loop
  vertex -32.2 -37.1 -8.1
  vertex -28.2 -40.8 -4.7
  vertex -30.8 -39.7 -3.7
 endloop
endfacet
facet normal 0.01 -0.62 -0.78
 outer loop
  vertex -31.2 -29.4 -15.0
  vertex -27.0 -32.5 -12.5
  vertex -30.8 -35.4 -10.3
 endloop
endfacet
facet normal -0.22 -0.64 -0.73
 outer loop
  vertex -31.6 -18.2 -24.3
  vertex -29.0 -18.4 -24.9
  vertex -31.3 -21.7 -21.2
 endloop
endfacet
facet normal -0.24 -0.37 -0.90
 outer loop
  vertex -29.0 -18.4 -24.9
  vertex -31.6 -18.2 -24.3
  vertex -29.5 -13.2 -26.9
 endloop
endfacet
facet normal -0.85 0.18 -0.49
 outer loop
  vertex -29.8 -6.5 -27.7
  vertex -32.2 -11.6 -25.4
  vertex -31.9 -7.4 -24.4
 endloop
endfacet
facet normal -0.76 0.57 -0.33
 outer loop
  vertex -31.9 -7.4 -24.4
  vertex -29.3 -5.1 -26.3
  vertex -29.8 -6.5 -27.7
 endloop
endfacet
facet normal -0.59 0.79 0.16
 outer loop
  vertex -29.3 -5.1 -26.3
  vertex -31.9 -7.4 -24.4
  vertex -31.3 -7.7 -20.9
 endloop
endfacet
facet normal -0.24 -0.69 -0.68
 outer loop
  vertex -30.8 -35.4 -10.3
  vertex -32.2 -37.1 -8.1
  vertex -34.0 -34.0 -10.6
 endloop
endfacet
facet normal -0.25 0.47 0.85
 outer loop
  vertex -28.5 -13.2 -14.1
  vertex -33.7 -22.2 -10.7
  vertex -27.7 -15.4 -12.6
 endloop
endfacet
facet normal -0.56 -0.19 -0.81
 outer loop
  vertex -32.2 -11.6 -25.4
  vertex -29.5 -13.2 -26.9
  vertex -31.6 -18.2 -24.3
 endloop
endfacet
facet normal -0.54 -0.12 -0.84
 outer loop
  vertex -32.2 -11.6 -25.4
  vertex -29.8 -6.5 -27.7
  vertex -29.5 -13.2 -26.9
 endloop
endfacet
facet normal -0.88 -0.47 0.02
 outer loop
  vertex -30.8 -39.7 -3.7
  vertex -32.0 -37.4 -3.9
  vertex -32.2 -37.1 -8.1
 endloop
endfacet
facet normal -0.79 -0.62 0.00
 outer loop
  vertex -34.1 -34.7 -7.0
  vertex -32.2 -37.1 -8.1
  vertex -32.0 -37.4 -3.9
 endloop
endfacet
facet normal -0.70 0.20 0.68
 outer loop
  vertex -30.4 -36.7 -2.5
  vertex -31.8 -33.6 -4.8
  vertex -32.0 -37.4 -3.9
 endloop
endfacet
facet normal -0.20 -0.61 -0.76
 outer loop
  vertex -31.2 -29.4 -15.0
  vertex -30.8 -35.4 -10.3
  vertex -34.0 -34.0 -10.6
 endloop
endfacet
facet normal -0.40 -0.62 -0.68
 outer loop
  vertex -33.8 -25.2 -17.3
  vertex -30.7 -24.4 -19.8
  vertex -31.2 -29.4 -15.0
 endloop
endfacet
facet normal -0.48 -0.48 -0.73
 outer loop
  vertex -31.3 -21.7 -21.2
  vertex -30.7 -24.4 -19.8
  vertex -33.8 -25.2 -17.3
 endloop
endfacet
facet normal -0.39 0.51 0.76
 outer loop
  vertex -34.6 -18.1 -13.8
  vertex -33.7 -22.2 -10.7
  vertex -28.5 -13.2 -14.1
 endloop
endfacet
facet normal -0.81 -0.16 -0.57
 outer loop
  vertex -32.2 -11.6 -25.4
  vertex -31.6 -18.2 -24.3
  vertex -34.4 -18.6 -20.2
 endloop
endfacet
facet normal -0.88 0.44 0.19
 outer loop
  vertex -31.9 -7.4 -24.4
  vertex -34.1 -14.0 -19.7
  vertex -31.3 -7.7 -20.9
 endloop
endfacet
facet normal -0.72 0.20 0.66
 outer loop
  vertex -31.8 -33.6 -4.8
  vertex -34.1 -34.7 -7.0
  vertex -32.0 -37.4 -3.9
 endloop
endfacet
facet normal -0.69 -0.01 0.73
 outer loop
  vertex -31.8 -33.6 -4.8
  vertex -34.2 -31.7 -7.1
  vertex -34.1 -34.7 -7.0
 endloop
endfacet
facet normal -0.51 0.31 0.80
 outer loop
  vertex -34.2 -31.7 -7.1
  vertex -31.8 -33.6 -4.8
  vertex -33.3 -27.2 -8.2
 endloop
endfacet
facet normal -0.26 -0.58 -0.77
 outer loop
  vertex -34.0 -34.0 -10.6
  vertex -33.8 -25.2 -17.3
  vertex -31.2 -29.4 -15.0
 endloop
endfacet
facet normal -0.60 -0.37 -0.71
 outer loop
  vertex -34.4 -18.6 -20.2
  vertex -31.3 -21.7 -21.2
  vertex -33.8 -25.2 -17.3
 endloop
endfacet
facet normal -0.69 -0.51 -0.52
 outer loop
  vertex -31.3 -21.7 -21.2
  vertex -34.4 -18.6 -20.2
  vertex -31.6 -18.2 -24.3
 endloop
endfacet
facet normal -0.43 0.56 0.71
 outer loop
  vertex -28.5 -13.2 -14.1
  vertex -31.0 -12.0 -16.5
  vertex -34.6 -18.1 -13.8
 endloop
endfacet
facet normal -0.95 0.09 -0.29
 outer loop
  vertex -34.4 -18.6 -20.2
  vertex -34.1 -14.0 -19.7
  vertex -32.2 -11.6 -25.4
 endloop
endfacet
facet normal -0.54 0.58 0.61
 outer loop
  vertex -31.0 -12.0 -16.5
  vertex -31.3 -7.7 -20.9
  vertex -34.6 -18.1 -13.8
 endloop
endfacet
facet normal -0.95 0.13 -0.28
 outer loop
  vertex -31.9 -7.4 -24.4
  vertex -32.2 -11.6 -25.4
  vertex -34.1 -14.0 -19.7
 endloop
endfacet
facet normal -0.81 -0.57 -0.14
 outer loop
  vertex -32.2 -37.1 -8.1
  vertex -34.1 -34.7 -7.0
  vertex -34.0 -34.0 -10.6
 endloop
endfacet
facet normal -0.89 -0.45 -0.12
 outer loop
  vertex -35.2 -31.7 -9.7
  vertex -34.0 -34.0 -10.6
  vertex -34.1 -34.7 -7.0
 endloop
endfacet
facet normal -0.93 -0.02 0.37
 outer loop
  vertex -35.2 -31.7 -9.7
  vertex -34.1 -34.7 -7.0
  vertex -34.2 -31.7 -7.1
 endloop
endfacet
facet normal -0.51 0.31 0.80
 outer loop
  vertex -33.3 -27.2 -8.2
  vertex -35.5 -23.9 -10.9
  vertex -34.2 -31.7 -7.1
 endloop
endfacet
facet normal -0.82 0.14 0.56
 outer loop
  vertex -35.5 -23.9 -10.9
  vertex -36.1 -26.6 -11.1
  vertex -34.2 -31.7 -7.1
 endloop
endfacet
facet normal -0.46 0.35 0.81
 outer loop
  vertex -33.3 -27.2 -8.2
  vertex -33.7 -22.2 -10.7
  vertex -35.5 -23.9 -10.9
 endloop
endfacet
facet normal -0.76 -0.32 -0.56
 outer loop
  vertex -33.8 -25.2 -17.3
  vertex -36.0 -26.6 -13.6
  vertex -34.4 -18.6 -20.2
 endloop
endfacet
facet normal -0.53 0.45 0.72
 outer loop
  vertex -33.7 -22.2 -10.7
  vertex -34.6 -18.1 -13.8
  vertex -35.5 -23.9 -10.9
 endloop
endfacet
facet normal -0.93 0.09 -0.35
 outer loop
  vertex -34.1 -14.0 -19.7
  vertex -34.4 -18.6 -20.2
  vertex -35.3 -16.8 -17.3
 endloop
endfacet
facet normal -0.79 0.50 0.37
 outer loop
  vertex -31.3 -7.7 -20.9
  vertex -35.3 -16.8 -17.3
  vertex -34.6 -18.1 -13.8
 endloop
endfacet
facet normal -0.91 0.42 0.04
 outer loop
  vertex -31.3 -7.7 -20.9
  vertex -34.1 -14.0 -19.7
  vertex -35.3 -16.8 -17.3
 endloop
endfacet
facet normal -0.93 -0.05 0.37
 outer loop
  vertex -34.2 -31.7 -7.1
  vertex -36.1 -26.6 -11.1
  vertex -35.2 -31.7 -9.7
 endloop
endfacet
facet normal -0.88 -0.37 -0.32
 outer loop
  vertex -35.2 -31.7 -9.7
  vertex -36.0 -26.6 -13.6
  vertex -34.0 -34.0 -10.6
 endloop
endfacet
facet normal -0.98 -0.17 -0.04
 outer loop
  vertex -36.0 -26.6 -13.6
  vertex -35.2 -31.7 -9.7
  vertex -36.1 -26.6 -11.1
 endloop
endfacet
facet normal -0.70 -0.42 -0.57
 outer loop
  vertex -36.0 -26.6 -13.6
  vertex -33.8 -25.2 -17.3
  vertex -34.0 -34.0 -10.6
 endloop
endfacet
facet normal -0.94 -0.08 -0.32
 outer loop
  vertex -36.0 -26.6 -13.6
  vertex -35.9 -22.1 -15.0
  vertex -34.4 -18.6 -20.2
 endloop
endfacet
facet normal -0.95 0.25 0.20
 outer loop
  vertex -34.6 -18.1 -13.8
  vertex -35.9 -22.1 -15.0
  vertex -35.5 -23.9 -10.9
 endloop
endfacet
facet normal -0.96 -0.03 -0.29
 outer loop
  vertex -35.3 -16.8 -17.3
  vertex -34.4 -18.6 -20.2
  vertex -35.9 -22.1 -15.0
 endloop
endfacet
facet normal -0.93 0.22 0.30
 outer loop
  vertex -35.3 -16.8 -17.3
  vertex -35.9 -22.1 -15.0
  vertex -34.6 -18.1 -13.8
 endloop
endfacet
facet normal -1.00 0.01 -0.04
 outer loop
  vertex -36.0 -26.6 -13.6
  vertex -36.1 -26.6 -11.1
  vertex -35.9 -22.1 -15.0
 endloop
endfacet
facet normal -0.96 0.20 0.18
 outer loop
  vertex -35.9 -22.1 -15.0
  vertex -36.1 -26.6 -11.1
  vertex -35.5 -23.9 -10.9
 endloop
endfacet
endsolid hippocampi
```

## What the evidence says

<p align="center"><img src="assets/leakage.svg" width="960" alt="Animated illustration: splitting scans at random puts the same subjects in training and test data and gives about 85 percent accuracy; keeping each subject in one fold gives about 44 percent, chance level"></p>

Primary setting (no Mini-Mental State Examination), one scan per subject, repeated nested cross-validation; mean ± standard deviation over test folds.

| Cohort | Method | Accuracy (%) | Macro F1 (%) | AUC (%) | ΔAUC (HBM-Net − method), *p* |
|---|---|---|---|---|---|
| OASIS-1 | **HBM-Net** | 60.4 ± 5.7 | 50.8 ± 7.2 | 76.0 ± 5.4 | – |
| OASIS-1 | ConvNeXt-Tiny (best deep baseline by AUC) | 58.4 ± 7.3 | 50.9 ± 8.1 | 75.3 ± 7.1 | +0.016, *p* = 0.424 |
| OASIS-1 | Random forest, regional features + demographics | 63.1 ± 6.1 | 50.7 ± 7.9 | 79.8 ± 5.9 | -0.015, *p* = 0.257 |
| ADNI-1 | **HBM-Net** | 51.2 ± 3.1 | 49.4 ± 3.5 | 69.8 ± 2.5 | – |
| ADNI-1 | CLIP-Fusion (best deep baseline by AUC, tied with BLIP-Fusion) | 52.3 ± 4.7 | 50.6 ± 4.8 | 70.7 ± 3.1 | -0.000, *p* = 0.974 |
| ADNI-1 | Random forest, regional features + demographics | 55.9 ± 3.3 | 42.8 ± 4.6 | 73.1 ± 2.5 | -0.018, *p* = 0.084 |

- HBM-Net is **on par with** the strongest of eleven deep baselines and with a random forest on regional features. It is **not significantly better** than them.
- The regional features carry the signal, early Braak-stage regions above all. Using stages V–VI alone is significantly worse on both cohorts.
- The stage-wise encoders and the hierarchical head add interpretability but **no measurable accuracy**.
- With MMSE as an input, HBM-Net does not outperform a logistic regression on MMSE alone.

<details><summary>All methods, OASIS-1, primary setting</summary>

| Method | Accuracy | Precision | Recall | F1 | Specificity | AUC |
|---|---|---|---|---|---|---|
| HBM-Net (ours) | 60.4 ± 5.7 | 52.3 ± 8.3 | 51.8 ± 7.1 | 50.8 ± 7.2 | 78.6 ± 2.9 | 76.0 ± 5.4 |
| CLIP-Fusion | 57.9 ± 5.8 | 51.9 ± 10.1 | 49.3 ± 6.4 | 47.5 ± 6.7 | 77.3 ± 3.8 | 73.8 ± 5.6 |
| BLIP-Fusion | 57.1 ± 6.9 | 50.4 ± 8.5 | 47.9 ± 6.8 | 47.0 ± 6.7 | 75.9 ± 3.9 | 72.5 ± 5.7 |
| Flamingo-Style | 56.2 ± 6.2 | 48.4 ± 9.5 | 47.0 ± 7.2 | 45.4 ± 7.0 | 76.4 ± 3.9 | 72.9 ± 6.2 |
| EfficientNetV2-S | 57.4 ± 7.4 | 51.8 ± 10.9 | 51.0 ± 8.6 | 48.9 ± 8.7 | 77.4 ± 4.2 | 73.5 ± 6.2 |
| ConvNeXt-Tiny | 58.4 ± 7.3 | 55.1 ± 9.8 | 53.2 ± 8.4 | 50.9 ± 8.1 | 78.3 ± 3.8 | 75.3 ± 7.1 |
| MaxViT-Tiny | 56.9 ± 7.1 | 53.5 ± 10.9 | 49.8 ± 8.1 | 48.4 ± 8.0 | 77.4 ± 3.5 | 74.6 ± 5.7 |
| Swin-Base | 55.5 ± 12.5 | 52.5 ± 14.0 | 53.3 ± 9.3 | 49.5 ± 12.4 | 78.4 ± 4.6 | 74.1 ± 8.7 |
| DeiT3-Base | 57.8 ± 6.8 | 54.9 ± 10.0 | 52.9 ± 8.3 | 50.5 ± 8.0 | 78.3 ± 3.3 | 74.3 ± 5.9 |
| ViT-Base | 55.7 ± 8.2 | 52.5 ± 8.7 | 51.5 ± 7.9 | 48.7 ± 7.4 | 77.6 ± 3.6 | 73.7 ± 5.4 |
| TransUNet-Style | 53.8 ± 7.6 | 52.1 ± 6.6 | 54.9 ± 7.5 | 49.0 ± 6.7 | 78.2 ± 3.3 | 73.4 ± 4.9 |
| ViT-Attn | 55.9 ± 7.6 | 52.1 ± 8.0 | 52.4 ± 7.4 | 48.9 ± 6.6 | 77.9 ± 3.4 | 73.4 ± 5.1 |
| LR (demographics) | 48.3 ± 7.6 | 44.3 ± 6.9 | 44.9 ± 7.0 | 41.6 ± 6.8 | 74.4 ± 3.5 | 67.0 ± 7.3 |
| RF (demographics) | 54.4 ± 6.5 | 40.2 ± 8.0 | 40.6 ± 7.5 | 40.0 ± 7.7 | 73.2 ± 4.1 | 62.6 ± 5.5 |
| LR (ROI features) | 60.9 ± 5.2 | 48.9 ± 7.6 | 49.1 ± 7.2 | 48.3 ± 7.1 | 78.2 ± 3.3 | 73.8 ± 4.9 |
| RF (ROI features) | 61.6 ± 7.0 | 55.4 ± 13.1 | 48.5 ± 7.8 | 49.2 ± 8.9 | 76.3 ± 3.9 | 79.2 ± 6.1 |
| LR (ROI features + demographics) | 62.8 ± 5.6 | 52.3 ± 8.6 | 51.2 ± 6.9 | 50.6 ± 6.9 | 79.2 ± 3.3 | 75.4 ± 4.8 |
| RF (ROI features + demographics) | 63.1 ± 6.1 | 57.5 ± 12.7 | 49.8 ± 6.7 | 50.7 ± 7.9 | 77.2 ± 3.1 | 79.8 ± 5.9 |

</details>

<details><summary>All methods, ADNI-1, primary setting</summary>

| Method | Accuracy | Precision | Recall | F1 | Specificity | AUC |
|---|---|---|---|---|---|---|
| HBM-Net (ours) | 51.2 ± 3.1 | 49.8 ± 3.4 | 50.0 ± 4.0 | 49.4 ± 3.5 | 73.7 ± 2.0 | 69.8 ± 2.5 |
| CLIP-Fusion | 52.3 ± 4.7 | 51.5 ± 4.8 | 51.3 ± 4.9 | 50.6 ± 4.8 | 74.2 ± 2.6 | 70.7 ± 3.1 |
| BLIP-Fusion | 51.2 ± 5.3 | 50.5 ± 5.3 | 51.5 ± 5.4 | 49.8 ± 5.2 | 74.3 ± 3.0 | 70.7 ± 4.0 |
| Flamingo-Style | 51.1 ± 5.0 | 50.3 ± 5.0 | 50.7 ± 5.1 | 49.1 ± 4.8 | 73.7 ± 2.6 | 69.3 ± 3.6 |
| EfficientNetV2-S | 48.6 ± 4.6 | 47.9 ± 5.2 | 46.6 ± 4.6 | 45.4 ± 5.0 | 72.0 ± 2.3 | 66.1 ± 3.8 |
| ConvNeXt-Tiny | 50.4 ± 3.3 | 49.9 ± 3.6 | 48.5 ± 3.7 | 48.3 ± 3.8 | 72.7 ± 1.7 | 67.4 ± 3.1 |
| MaxViT-Tiny | 50.6 ± 3.5 | 50.6 ± 3.7 | 48.8 ± 4.8 | 48.3 ± 4.4 | 72.9 ± 2.4 | 67.9 ± 3.3 |
| Swin-Base | 38.6 ± 13.6 | 33.0 ± 19.5 | 43.4 ± 8.8 | 34.5 ± 17.7 | 70.4 ± 3.4 | 60.5 ± 9.6 |
| DeiT3-Base | 49.6 ± 7.4 | 49.8 ± 7.1 | 50.1 ± 5.6 | 48.0 ± 8.0 | 73.4 ± 2.7 | 68.1 ± 4.1 |
| ViT-Base | 49.8 ± 3.6 | 49.2 ± 3.6 | 50.2 ± 4.7 | 48.4 ± 4.0 | 73.5 ± 2.1 | 67.3 ± 3.8 |
| TransUNet-Style | 36.0 ± 7.1 | 28.2 ± 10.0 | 42.6 ± 6.2 | 29.7 ± 6.0 | 69.9 ± 2.1 | 61.4 ± 4.1 |
| ViT-Attn | 49.5 ± 4.7 | 48.9 ± 4.8 | 49.5 ± 4.4 | 47.9 ± 4.5 | 73.2 ± 2.2 | 68.2 ± 3.1 |
| LR (demographics) | 44.1 ± 4.3 | 46.1 ± 4.0 | 47.8 ± 3.4 | 42.8 ± 4.6 | 73.0 ± 1.8 | 62.8 ± 3.2 |
| RF (demographics) | 41.2 ± 3.1 | 36.9 ± 3.0 | 36.9 ± 3.0 | 36.8 ± 3.0 | 68.8 ± 1.8 | 58.5 ± 3.6 |
| LR (ROI features) | 45.0 ± 2.9 | 43.6 ± 3.1 | 44.6 ± 3.9 | 43.8 ± 3.2 | 70.7 ± 1.7 | 62.1 ± 3.7 |
| RF (ROI features) | 55.3 ± 3.9 | 55.9 ± 12.8 | 44.2 ± 4.1 | 42.5 ± 5.4 | 72.3 ± 2.3 | 72.1 ± 2.2 |
| LR (ROI features + demographics) | 48.5 ± 3.0 | 46.9 ± 3.1 | 47.8 ± 3.5 | 47.1 ± 3.2 | 72.5 ± 1.6 | 65.4 ± 3.2 |
| RF (ROI features + demographics) | 55.9 ± 3.3 | 56.0 ± 12.4 | 44.7 ± 3.5 | 42.8 ± 4.6 | 72.6 ± 2.0 | 73.1 ± 2.5 |

</details>

<details><summary>Secondary setting (MMSE added)</summary>

**OASIS-1**

| Method | Accuracy | Precision | Recall | F1 | Specificity | AUC |
|---|---|---|---|---|---|---|
| HBM-Net + MMSE | 66.0 ± 7.4 | 59.6 ± 8.6 | 59.7 ± 8.6 | 58.6 ± 8.8 | 81.6 ± 4.3 | 81.7 ± 5.9 |
| CLIP-Fusion + MMSE | 66.1 ± 5.8 | 59.1 ± 10.5 | 56.8 ± 7.8 | 55.3 ± 7.6 | 81.7 ± 3.7 | 82.2 ± 4.8 |
| BLIP-Fusion + MMSE | 65.7 ± 7.9 | 58.6 ± 8.5 | 58.1 ± 8.5 | 56.8 ± 8.4 | 81.0 ± 4.5 | 80.5 ± 4.8 |
| Flamingo-Style + MMSE | 65.5 ± 6.9 | 60.0 ± 9.3 | 55.8 ± 6.1 | 55.2 ± 6.5 | 80.3 ± 4.1 | 80.6 ± 5.6 |
| LR (MMSE only) | 73.7 ± 4.9 | 68.4 ± 8.1 | 69.7 ± 6.6 | 66.6 ± 6.5 | 84.7 ± 3.0 | 84.2 ± 4.7 |
| RF (MMSE only) | 70.6 ± 5.8 | 66.9 ± 8.0 | 66.4 ± 7.0 | 65.1 ± 6.2 | 83.6 ± 3.0 | 81.9 ± 5.6 |
| LR (demographics + MMSE) | 71.1 ± 7.0 | 64.8 ± 7.9 | 67.2 ± 8.7 | 64.6 ± 8.0 | 84.2 ± 4.1 | 84.3 ± 4.9 |
| RF (demographics + MMSE) | 74.0 ± 5.7 | 67.1 ± 7.9 | 64.0 ± 7.6 | 64.1 ± 7.4 | 85.4 ± 3.6 | 84.8 ± 4.7 |
| LR (ROI + demographics + MMSE) | 66.0 ± 5.1 | 56.4 ± 7.6 | 55.0 ± 7.2 | 54.7 ± 6.9 | 81.1 ± 3.4 | 79.7 ± 4.2 |
| RF (ROI + demographics + MMSE) | 65.9 ± 6.9 | 59.2 ± 11.7 | 52.5 ± 7.1 | 53.2 ± 8.1 | 79.5 ± 3.9 | 82.1 ± 5.6 |

**ADNI-1**

| Method | Accuracy | Precision | Recall | F1 | Specificity | AUC |
|---|---|---|---|---|---|---|
| HBM-Net + MMSE | 64.1 ± 3.6 | 64.6 ± 3.5 | 63.8 ± 3.7 | 63.9 ± 3.4 | 80.1 ± 2.2 | 81.8 ± 2.0 |
| CLIP-Fusion + MMSE | 69.5 ± 5.5 | 69.3 ± 5.3 | 72.6 ± 4.9 | 70.0 ± 5.1 | 84.1 ± 2.8 | 86.7 ± 3.0 |
| BLIP-Fusion + MMSE | 67.3 ± 5.4 | 67.3 ± 5.1 | 71.3 ± 4.4 | 67.8 ± 5.2 | 83.2 ± 2.5 | 86.0 ± 3.3 |
| Flamingo-Style + MMSE | 68.4 ± 3.8 | 68.8 ± 4.2 | 71.5 ± 2.9 | 68.8 ± 3.5 | 83.4 ± 1.6 | 85.5 ± 2.3 |
| LR (MMSE only) | 65.4 ± 4.7 | 65.1 ± 4.5 | 70.0 ± 4.3 | 66.2 ± 4.5 | 82.3 ± 2.5 | 86.2 ± 2.4 |
| RF (MMSE only) | 59.1 ± 1.8 | 62.6 ± 4.1 | 68.7 ± 2.5 | 58.8 ± 2.1 | 80.5 ± 1.1 | 86.1 ± 2.5 |
| LR (demographics + MMSE) | 66.6 ± 4.7 | 66.4 ± 4.1 | 70.8 ± 3.9 | 67.2 ± 4.3 | 82.9 ± 2.4 | 87.5 ± 2.3 |
| RF (demographics + MMSE) | 61.3 ± 3.7 | 61.7 ± 3.7 | 60.5 ± 3.4 | 60.9 ± 3.4 | 78.3 ± 2.0 | 82.6 ± 1.9 |
| LR (ROI + demographics + MMSE) | 59.5 ± 3.3 | 59.8 ± 3.8 | 60.2 ± 3.3 | 59.8 ± 3.4 | 77.9 ± 1.7 | 76.8 ± 2.5 |
| RF (ROI + demographics + MMSE) | 60.7 ± 3.1 | 70.4 ± 6.0 | 51.0 ± 3.9 | 51.6 ± 4.9 | 75.6 ± 2.0 | 82.7 ± 2.0 |

</details>

<details><summary>Ablation study</summary>

*p* values compare each variant with the full model (paired bootstrap on pooled per-subject predictions).

| Variant | AUC, OASIS-1 | *p* | AUC, ADNI-1 | *p* |
|---|---|---|---|---|
| HBM-Net (full) | 76.0 ± 5.4 | – | 69.8 ± 2.5 | – |
| w/o ROI branch (CNN + clinical) | 70.2 ± 7.0 | 0.002 | 67.7 ± 3.6 | 0.053 |
| w/o CNN path (ROI + clinical) | 74.3 ± 8.1 | 0.569 | 70.6 ± 2.9 | 0.655 |
| w/o clinical head (imaging only) | 76.9 ± 5.4 | 0.298 | 67.4 ± 2.6 | <0.001 |
| w/o stage-wise encoders | 75.0 ± 5.9 | 0.356 | 70.5 ± 2.4 | 0.808 |
| w/o hierarchical inference | 75.7 ± 5.1 | 0.773 | 71.0 ± 2.1 | 0.228 |
| stage I–II only | 75.3 ± 6.2 | 0.359 | 70.3 ± 3.1 | 0.877 |
| stage III–IV only | 76.3 ± 6.4 | 0.876 | 70.5 ± 1.8 | 0.666 |
| stage V–VI only | 71.9 ± 5.6 | <0.001 | 65.8 ± 2.5 | 0.003 |
| stages I–IV | 77.8 ± 6.1 | 0.140 | 71.8 ± 2.8 | 0.303 |
| stages III–VI | 75.3 ± 6.7 | 0.525 | 69.3 ± 2.8 | 0.254 |

</details>

## Reproduce

No participant data are distributed here. You obtain the two datasets under their own agreements, and the code rebuilds cohorts, folds, predictions, statistics and figures.

```mermaid
flowchart LR
  A[OASIS-1 download] --> C[build cohort and atlas regions]
  B[ADNI download] --> D[select one screening scan per subject<br>register, skull-strip, segment]
  C --> E[repeated nested cross-validation<br>HBM-Net, 11 baselines, ablations]
  D --> E
  E --> F[paired bootstrap, calibration<br>tables and figures]
```

| Cohort | Source | Where to put it |
|---|---|---|
| OASIS-1 (cross-sectional) | https://sites.wustl.edu/oasisbrains/ | `data/OASIS/` with the unpacked `disc*/` folders and the demographics `.xlsx` |
| ADNI | LONI IDA, collection "ADNI1: Complete 1Yr 1.5T" (all NIfTI zip files and the metadata zip) | any folder; passed to `r1_adni_select.py` |
| ADNI, multi-visit (control experiment only) | LONI IDA, collection "ADNI1: Complete 2Yr 3T" (NIfTI files and the CSV) | `data/ADNI/`: the CSV, plus each unzipped download in a folder whose name contains `ADNI1_Complete`, with its `ADNI/` directory inside |

Python 3.10 and `pip install -r requirements.txt`. The study used NVIDIA RTX 5090 GPUs. `HBMNET_ROOT` (default: the repository root) holds `data/` and `results/`; `HBMNET_SCRATCH` holds large temporary caches.

```bash
export HBMNET_ROOT=$PWD HBMNET_SCRATCH=$PWD/scratch
mkdir -p data results scratch
```

<details><summary><strong>1. Atlas and cohorts</strong></summary>

```bash
python code/r1_fetch_atlas.py                      # Harvard-Oxford atlas and MNI152NLin6Asym template
# OASIS-1
python code/build_oasis_cache.py
mkdir -p data/oasis_cache_r1 && cp scratch/oasis_cache/{vol.npy,seg.npy,clinical.csv} data/oasis_cache_r1/
python code/r1_build_braak_rois.py                 # Braak-inspired region groups on the common grid
python code/r1_probe_roi.py                        # regional GM/CSF features
OASIS_CACHE=$PWD/data/oasis_cache_r1 python code/r1_adni_extras.py      # tri-planar slices and wavelet descriptor
# ADNI-1
python code/r1_adni_select.py IDA_Metadata.zip data/adni_r1_raw/sc_subset part*.zip
export ADNI_LOCAL=$PWD/scratch/adni_cache_r1
python code/r1_adni_prep.py template
python code/r1_adni_prep.py all 8                  # 8 parallel workers
python code/r1_adni_prep.py assemble
python code/r1_adni_prep.py redo_flagged   && python code/r1_adni_prep.py assemble
python code/r1_adni_prep.py redo2_flagged  && python code/r1_adni_prep.py assemble
OASIS_CACHE=$ADNI_LOCAL python code/r1_adni_extras.py
python code/r1_adni_finalize.py
```

</details>

<details><summary><strong>2. Training</strong></summary>

`code/pargrid_g.sh <script> <job list> <workers> "<gpu ids>"` runs a job list and skips finished jobs. `R1_OUT` names the folder under `results/`. For ADNI set `OASIS_CACHE=$PWD/data/adni_cache_final`.

| Runs | Script | Job list in `jobs/` | `R1_OUT` |
|---|---|---|---|
| OASIS, HBM-Net and ablations | `r1_oasis_v3.py` | `r1f2_jobs_v3.txt` | `r1_final2_v3` |
| OASIS, baselines | `r1_oasis.py` | `r1f2_jobs_baselines.txt` | `r1_final2_bl` |
| ADNI, HBM-Net and ablations | `r1_oasis_v3.py` | `r1adni_jobs_v3.txt` | `r1_adni_v3` |
| ADNI, baselines | `r1_oasis.py` | `r1adni_jobs_baselines.txt` | `r1_adni_bl` |
| Input-modality controls | `r1_oasis_v3.py` | `r1ctrl_jobs_{oasis,adni}.txt` | `r1_ctrl_{oasis,adni}` |
| Stage-attention read-out | `r1_oasis_v3.py` | `r1att_jobs_{oasis,adni}.txt` | `r1_att_{oasis,adni}` |

```bash
R1_OUT=r1_final2_v3 bash code/pargrid_g.sh r1_oasis_v3.py ../jobs/r1f2_jobs_v3.txt 4 "0"
```

`mk_final2.sh`, `mk_adni.sh` and `mk_controls.sh` are the launch scripts used in the study; they start `tmux` sessions and assume particular GPU identifiers.

</details>

<details><summary><strong>3. Statistics, tables and figures</strong></summary>

```bash
python code/r1_tabular2_oasis.py && python code/r1_adni_tabular.py     # tabular controls
python code/r1_final2_oasis.py && python code/r1_final_adni.py         # paired bootstrap statistics
python code/r1_calibration.py r1_final2_oasis && python code/r1_calibration.py r1_final_adni
python code/r1_controls.py oasis && python code/r1_controls.py adni
python code/r1_make_tables.py oasis && python code/r1_make_tables.py adni
python code/r1_complexity.py && python code/r1_supp_tables.py
python figures/result_figures.py                   # result figures -> results/figures/
```

`figures/atlas_figure.py` and `figures/architecture_figure.py` draw the atlas and architecture figures; their arguments are given at the top of each file.

</details>

<details><summary><strong>4. Control experiment on subject leakage</strong></summary>

The paper contrasts two ways of splitting a multi-visit ADNI subset (84 subjects, 305 scans). Put the multi-visit collection into `data/ADNI/`, then:

```bash
python code/build_adni_multivisit_cache.py     # writes results/adni_cached_data.pt (participant-level: keep it private)
python code/run_hbmnet_adni.py                 # scans split at random, stopping epoch chosen on the test fold
python code/run_hbmnet_adni_grouped.py         # subjects kept in one fold, separate validation split
python code/run_baselines_adni.py
python code/run_baselines_adni_grouped.py
```

`HBMNET_NUM_GPUS` and `HBMNET_WORKERS_PER_GPU` set the parallelism. These scripts train the earlier implementation in `code/hbmnet.py`, not the final model; they exist to show the effect of the split, not to estimate diagnostic performance. The random-split runs date from April 2026 and some shared code changed afterwards, so retrained numbers may differ.

</details>

### What reproduces exactly

- **Folds** are fixed by the subject order that the cohort scripts produce and by the seeds in the training scripts. For the cohorts used in the paper, regenerating them gave the same test folds as all stored runs.
- **ADNI quality control** relies on non-linear registration, which is not bit-exact across runs, so the set of scans rejected by the label-free rule (11 of 639 in the paper) may differ slightly, and with it the folds.
- **Predictions** come from GPU training, which is not bit-exact; retrained models give close but not identical numbers.
- **The multi-visit cache** of the control experiment rebuilds identically from the same download (all 305 scans checked).

### Names used in the code

| Key in the code | Name in the paper |
|---|---|
| `medvit` (class `MedicalViT`) | ViT-Attn: ViT-B/16 with an additional attention layer. It is not the MedViT of Manzari et al. |
| `transunet` | TransUNet-Style, a classification adaptation of TransUNet |

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | cohort building, models, training, statistics |
| `jobs/` | job lists of the runs reported in the paper |
| `figures/` | figure scripts |
| `docs/` | the interactive companion page |
| `assets/` | animations and 3D models used on this page |

## Data and acknowledgments

Data used in the preparation of this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). As such, the investigators within the ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in the analysis or writing. A complete listing of ADNI investigators can be found at http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf.

Data were provided in part by OASIS: OASIS-1: Cross-Sectional: Principal Investigators: D. Marcus, R. Buckner, J. Csernansky, and J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, and U24 RR021382.

This work was supported by the Young Elite Scientists Sponsorship Program of the China Association for Science and Technology (No. 2023QNRC001).

## Cite

```bibtex
@article{li2026hbmnet,
  title   = {{HBM-Net}: A Hierarchical Brain-Aware Multimodal Network for Alzheimer's Disease Diagnosis by Integrating {MRI} Patterns and Clinical Indicators},
  author  = {Li, Xiaoyan and Jiang, Cuicui and Xu, Liwen and Chen, Zijing and Wang, Yutong and Zhang, Dongyuan and Ye, Juanjuan and Chen, Jiaoping},
  journal = {CAAI Artificial Intelligence Research},
  year    = {2026},
  doi     = {10.26599/AIR.2026.9150018}
}
```

## Terms

Research code, not a medical device. The authors' code and documentation are released under the [MIT License](LICENSE). Third-party components and the 3D assets derived from them are not covered by it and keep their own terms, listed in [NOTICE.md](NOTICE.md). The licence grants no rights to the OASIS or ADNI data, which are governed by their own agreements.
