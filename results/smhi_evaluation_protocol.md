# PlanktonTriage SMHI v2 evaluation protocol (frozen before modelling)

Frozen 2026-12-19, before any SMHI image was fetched or embedded.
Split manifest: `results/smhi_split_manifest.json`
(builder: `scripts/build_smhi_split.py`, seed 20261219).

## Question

Does the v1 pipeline still work on **new water samples**, not just new
images? SYKE v1 could only test image-level generalisation (no acquisition
metadata). SMHI v2 holds out whole samples.

## Data

SMHI IFCB Plankton Image Reference Library v7 (CC BY 4.0,
DOI 10.17044/SCILIFELAB.25883455), **IFCB134 only** (2022–2026, RV Svea;
IFCB110/2016 excluded because instrument is confounded with era/source).
Sample key parsed from every filename (`D<date>T<time>_IFCB134`).

- Known (8): Mesodinium rubrum, Nodularia spumigena filament,
  Dactyliosolen fragilissimus, Octactis speculum,
  Aphanizomenon flosaquae filament, Snowella–Woronichinia,
  Skeletonema spp., Heterocapsa rotundata
- Withheld for validation (2): Oocystis spp., Cerataulina pelagica
- Withheld for test (2): Pseudosolenia calcar-avis, Chaetoceros danicus

## Split

One global assignment: all 658 IFCB134 samples containing a selected class
are assigned whole to train/val/test (395/131/132), 60/20/20 stratified by
year. A sample id therefore appears in exactly one split across all
classes. Known classes draw from their samples in each split;
withheld-validation classes only from val samples, withheld-test only from
test samples; their other images are unused. Caps: ≤10 images per class
per sample, ≤270/90/90 per known class (train/val/test, matching the v1
budget), ≤250 per unfamiliar class; round-robin across samples.

Resulting counts: train 2,160 (380 samples), val_known 695 (124),
test_known 678 (127), val_unfamiliar 101 (34), test_unfamiliar 145 (35).
Unfamiliar counts are far below v1's 500/467 — that is the honest cost of
holding out whole samples plus the per-sample cap, and is reported, not
hidden. Some known classes fall below cap in val/test (e.g. Octactis
speculum test 58) because their held-out samples contain fewer images.

## Model and selection discipline (same family as v1)

Frozen ResNet18 ImageNet embeddings (128×128, aspect-preserving white pad),
multinomial logistic regression head, cosine NN retrieval against train
references only. Unfamiliarity scorer chosen by AUROC on val_known vs
val_unfamiliar among {neg max-softmax, NN distance, mean kNN distance};
threshold by Youden's J on validation only; both frozen; test evaluated
once. No test-informed changes afterwards.

## Metrics

Known macro-F1, balanced accuracy, per-class recall, retrieval Recall@3,
unknown AUROC/AUPRC, false-accept (unfamiliar), false-reject (known),
risk–coverage at review rates 0/10/20/30/50%, median single-image CPU
latency, failure examples. Uncertainty: sample-clustered bootstrap
(resample test samples with replacement, 1,000 replicates) for macro-F1,
unknown AUROC and false-accept rate.

## Comparison rule

SYKE v1 (image-level) and SMHI v2 (new-sample) differ in dataset, classes,
instrument era and split unit. The gap is reported descriptively as
"performance under a stricter, deployment-like split on a different
library", never as a pure split-effect estimate.

## Known limitations, stated in advance

Adjacent cruise samples are correlated, so sample-grouping is necessary
but not full independence. Two withheld classes per stage cannot represent
all unseen taxa. IFCB134/Baltic–Skagerrak only; no claim for other
instruments or regions.
