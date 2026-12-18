# PlanktonTriage evaluation protocol (frozen before model selection)

Date frozen: 2026-12-18. This protocol was written after the dataset audit
and class selection, before any embedding, training, or threshold selection.

## Data
- SYKE-plankton_IFCB_2022, B2SHARE DOI 10.23728/b2share.abf913e5a6ad47e6baa273ae0ed6617a,
  CC BY 4.0. Zip MD5 verified: 7fadc894fa922a4e770937c9fb2ac08e.
- Audit: 63,074 images, 50 classes, grayscale (mode L), 2,477 distinct
  dimensions, zero exact-duplicate MD5 hashes in the full dataset.
- Filenames are sequential per class (e.g. `Chaetoceros_sp_123.png`) and carry
  no acquisition date/sample metadata, so acquisition-group splitting is NOT
  possible from the released files. Claims are therefore image-level
  generalisation within this dataset, not deployment generalisation.

## Classes and caps
8 known (cap 450 each), 2 validation-only unfamiliar (cap 250 each),
2 test-only unfamiliar (cap 250 each). See `class_selection.json` for the
list and taxonomic rationale. Total selected <= 4,600 images.

## Splits
- Exact-hash deduplication first (one representative per MD5).
- Known classes: seeded shuffle (seed 20261218), 60% train / 20% val / 20% test.
- Unfamiliar validation classes: validation only.
- Unfamiliar test classes: test only.
- Unfamiliar classes never appear in training or retrieval references.
- Split manifest frozen in `split_manifest.json`; all splits pairwise
  hash-disjoint (asserted in `scripts/build_split.py`).

## Model (fixed in advance)
- Frozen ResNet18 (ImageNet weights, already cached locally), 128x128
  aspect-preserving white-pad input, 512-d embeddings.
- Multinomial logistic regression head (L2 = 1.0, LBFGS), standardisation
  fitted on train embeddings only.
- Cosine nearest-neighbour retrieval against train references only.

## Unfamiliarity selection (validation only)
Candidate scorers: negative max-softmax, NN distance (1 - top-1 cosine),
mean kNN distance (k=5). The scorer with best validation AUROC
(val_known vs val_unfamiliar) is chosen; its review threshold is set by
Youden's J on validation scores. Both are then frozen.

## Test evaluation (once)
- Known: macro-F1, balanced accuracy, accuracy, per-class recall.
- Retrieval: Recall@3 (same class in top-3 references) on test_known.
- Unknown detection: AUROC, AUPRC (test_known vs test_unfamiliar),
  false-accept rate (unfamiliar below threshold), false-reject rate
  (known at/above threshold).
- Risk-coverage at review rates 0/10/20/30/50% over combined test.
- Latency: median single-image embed+head time on CPU.
- Failures published: most confident wrong known predictions and accepted
  unfamiliar examples.

## Honesty constraints
- Softmax outputs are uncalibrated scores, not probabilities of correctness.
- Two withheld test classes cannot represent all unseen taxa; report them
  as withheld image classes.
- No threshold, scorer, or hyperparameter changes after seeing test results
  in this cycle.
