# PlanktonTriage

**Identify. Compare. Know when to ask an expert.**

AI-assisted marine microscopy prototype: identifies plankton from 8 known
classes, retrieves the closest reference specimens, and flags specimens that
look unfamiliar for human review instead of forcing a label.

**Live demo:** https://graenvao-planktontriage.streamlit.app/

**Honest headline (curated benchmark only):** 0.987 macro-F1 across 8
selected, capped SMHI IFCB134 classes on held-out acquisition samples; the
frozen review rule flagged 130/145 images from 2 withheld test classes while
referring 13.0% of known images. Unknown AUROC was 0.939 on the test
withheld pair vs 0.791 on the validation withheld pair — the test pair
appears easier, so the test number must not be read alone.

## Why open-set?

Most image classifiers must always answer. In marine monitoring, the
interesting specimen is often the one the model has never learned.
PlanktonTriage is evaluated around that moment: in each benchmark two
classes were withheld entirely for validation and two different classes
withheld entirely for the final test, so "unfamiliar" is measured, not
asserted. Both benchmarks are curated subsets (selected classes, per-class
and per-sample caps), not the full libraries.

## Method

Frozen ResNet18 (ImageNet) embeddings at 128×128 (aspect-preserving white
pad), multinomial logistic regression head (seeded init), cosine
nearest-neighbour retrieval against training references only.
Unfamiliarity scorer and review threshold selected on validation only,
then frozen; test evaluated once. Embedding caches and model artifacts
carry manifest fingerprints / run IDs and are rejected on mismatch; the
app fails closed if the evaluated configuration is missing or mismatched.
AUPRC is tie-grouped average precision. "Same-class Hit@3" is the fraction
of known test images with at least one same-class reference in the top 3.

---

## Benchmark A: SMHI v2 — held-out water samples

[SMHI IFCB Plankton Image Reference Library v7](https://doi.org/10.17044/SCILIFELAB.25883455)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). **IFCB134
only** (2022–2026, RV Svea; 2016 IFCB110 excluded because instrument is
confounded with era/source). Whole water samples assigned 60/20/20 to
train/val/test (395/131/132 samples, stratified by year, one global
assignment). Caps: ≤10 images per class per sample; ≤270/90/90 per known
class. Protocol: `results/smhi_evaluation_protocol.md`; frozen manifest:
`results/smhi_split_manifest.json` (included; do not regenerate).

- Known (8): Mesodinium rubrum, Nodularia spumigena filament,
  Dactyliosolen fragilissimus, Octactis speculum, Aphanizomenon flosaquae
  filament, Snowella–Woronichinia, Skeletonema spp., Heterocapsa rotundata
- Withheld validation (2): Oocystis spp., Cerataulina pelagica
- Withheld test (2): Pseudosolenia calcar-avis, Chaetoceros danicus
- Counts: train 2,160 images / 380 samples, val_known 695 / 124,
  test_known 678 / 127, val_unfamiliar 101 / 34, test_unfamiliar 145 / 35
- Identity audit: all 3,779 selected images have unique file SHA256 and
  unique decoded-pixel SHA256; zero cross-split exact duplicates;
  filename ↔ metadata object_id correspondence asserted
  (`results/smhi_identity_audit.json`).

Results (single frozen test evaluation; validation AUROC beside test):

| Metric | Value |
|---|---|
| Known macro-F1 | 0.987 (678 images, 127 samples) |
| Known balanced accuracy | 0.987 |
| Same-class Hit@3 | 0.991 |
| Unknown AUROC | 0.791 validation pair → 0.939 test pair |
| Unknown AUPRC (tie-grouped) | 0.738 |
| Unfamiliar false-accept | 10.3% (15/145) |
| Known false-reject to review | 13.0% |
| Median single-image latency (CPU, this machine) | 0.08 s |

Joint sample-clustered bootstrap (1,000 reps; union of test sample IDs
resampled once per replicate, shared-sample multiplicity preserved) 95%
CIs: macro-F1 0.977–0.995, unknown AUROC 0.914–0.964, false-accept
4.8–16.0%.

Per withheld class (false-accept at frozen threshold):
validation Oocystis spp. 14/52 (26.9%), Cerataulina pelagica 26/49
(53.1%); test Pseudosolenia calcar-avis 13/79 (16.5%), Chaetoceros
danicus 2/66 (3.0%). Macro false-accept: validation 40.0%, test 9.7%.
Only 3,779 selected PNGs were range-fetched from the 1.30 GB archive.

Risk–coverage: the frozen-threshold policy reviews 218/823 (26.5%),
accepts 15 unfamiliar, accepted overall accuracy 0.974 (accepted known
accuracy 0.998). Review-rate policies are separate rows in the results
JSON with workload/yield; e.g. reviewing the 20% most unfamiliar accepts
26 unfamiliar at accepted overall accuracy 0.959.

## Benchmark B: SYKE v1 — image-level split

[SYKE-plankton_IFCB_2022](https://doi.org/10.23728/b2share.abf913e5a6ad47e6baa273ae0ed6617a)
(Kraft et al. 2022, B2SHARE, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
zip MD5 verified). 63,074 images, 50 classes, zero exact duplicates, but
no acquisition metadata, so only an image-level hash-disjoint split was
possible (4,567 curated/capped images: 8 known, 2+2 withheld;
`results/evaluation_protocol.md`). Same-sample leakage beyond exact
duplicates cannot be ruled out for this benchmark.

Results (single frozen test evaluation):

| Metric | Value |
|---|---|
| Known macro-F1 | 0.971 (720 images) |
| Known balanced accuracy | 0.971 |
| Same-class Hit@3 | 0.981 |
| Unknown AUROC | 0.900 validation pair → 0.841 test pair |
| Unknown AUPRC (tie-grouped) | 0.714 |
| Unfamiliar false-accept | 23.1% (108/467) |
| Known false-reject to review | 23.1% |
| Median single-image latency (CPU, this machine) | 0.50 s |

Per withheld test class: Dinophysis acuminata 0/217 false-accepted
(AUROC vs known pool 0.953), Thalassiosira levanderi 108/250 (43.2%,
AUROC 0.744); macro false-accept 21.6%. The pooled 23.1% hides this
split entirely — one withheld class was fully caught, the other mostly
accepted. Validation: Mesodinium rubrum 21/250, Oocystis sp. 13/250.

The two benchmarks differ in library, classes, instrument era, caps and
split unit. They are reported separately and are **not** a controlled
comparison; no improvement claim is made from one to the other, and
latency figures are machine/run-specific, not compared.

## Limitations

- Curated subsets: 8 known classes per benchmark; two withheld test
  classes cannot represent all unseen taxa.
- Adjacent cruise samples are correlated: sample-grouping is necessary
  but not full independence. A temporal holdout is the next axis.
- IFCB134, Baltic/Skagerrak/Kattegat imagery only; no claim for other
  instruments or regions without local annotated data.
- Softmax scores are uncalibrated (confident wrong predictions observed);
  the Youden threshold is a starting operating point, not a deployment
  policy — choose by review capacity.
- Scorer choice was not stable across benchmarks (SYKE: NN distance;
  SMHI: max-softmax by 0.011 AUROC on 101 validation unfamiliar images).

## Bundled examples and attribution

`examples/` (SMHI, current app): known Mesodinium rubrum and Skeletonema
spp. test images; withheld Pseudosolenia calcar-avis flagged for review
and a genuine withheld accepted-failure example, kept on purpose.
`examples/syke-v1/` (archived): known Chaetoceros/Skeletonema, withheld
Dinophysis flagged, withheld Thalassiosira accepted-failure.

SMHI images: Torstensson, Skjevik, Mohlin, Karlberg, Karlson et al.,
*SMHI IFCB Plankton Image Reference Library* v7,
https://doi.org/10.17044/SCILIFELAB.25883455 — CC BY 4.0.

SYKE images: Kraft, K. et al. (2022). *SYKE-plankton_IFCB_2022* [Data set].
B2SHARE. https://doi.org/10.23728/b2share.abf913e5a6ad47e6baa273ae0ed6617a —
CC BY 4.0. Article: Kraft et al. (2022), *Frontiers in Marine Science* 9,
doi:10.3389/fmars.2022.867695.

## Reproduce (clean clone)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/prepare_smhi.py       # metadata TSVs + zip directory via range requests; creates dirs
.venv/bin/python scripts/fetch_smhi_images.py  # range-fetch frozen-manifest PNGs only
.venv/bin/python scripts/audit_smhi_identity.py
.venv/bin/python scripts/train_eval_smhi.py    # embed (fingerprinted cache), train, evaluate once
# SYKE v1: download phytoplankton_labeled.zip from the DOI into data/raw/
.venv/bin/python scripts/audit_dataset.py
.venv/bin/python scripts/build_split.py
.venv/bin/python scripts/train_eval.py
.venv/bin/python -m pytest -q                  # data-independent tests run anywhere;
                                               # split/app tests need manifests/artifacts
.venv/bin/streamlit run app.py                 # local instrument UI (SMHI)
```

Datasets and embedding caches are gitignored. The frozen SMHI serving
artifacts (logistic head, reference embeddings, bundled examples and
reference thumbnails) ship in `assets/` as base85 text with SHA-256
checksums in `assets/manifest.json`, decoded and verified by the app at
startup, so the demo runs from a clean clone without the dataset.
Corrected statistics from frozen artifacts:
`scripts/recompute_corrected_stats.py`.
