# SMHI grouped-split feasibility + naming audit

Date: 2026-12-19 (Asia/Shanghai). No publish/push/deploy/post. No retraining.
Update same day: project renamed to **PlanktonTriage** and moved to
`~/workspace/planktontriage/`; the former name appears below only where the
collision itself is discussed.

## Verdict

**Add SMHI as a v2 grouped evaluation before publishing; do not throw away the SYKE MVP.**
The SMHI library makes a true water-sample-grouped held-out split possible, which is
exactly the weakness the SYKE MVP has to disclose. Keep SYKE results as the v1
image-level benchmark, run the same pipeline on SMHI with whole samples held out,
and publish both numbers side by side. That contrast (random-image vs new-sample
performance) is a stronger scientific story than either alone. Rename before
publishing: top candidate **PlanktonTriage**.

## 1. SMHI IFCB Plankton Image Reference Library

- DOI: 10.17044/SCILIFELAB.25883455; current version **7**
  (README dated 2026-10-30; Figshare API published_date 2026-11-02).
- Licence: **CC BY 4.0** (Figshare API `license` field and README inside the
  archive both state it; MD5s below).
- Authors: Torstensson, Skjevik, Mohlin, Karlberg, Karlson (SMHI).
- Content v7: **92,751 annotated images, 165 classes**, Skagerrak/Kattegat/Baltic
  Proper, 2016–2026. From v6 the three sources (RV Svea Baltic Proper 2022–2026,
  RV Svea Skagerrak–Kattegat 2022–2026, Tångesund 2016) are merged into one set.
- Files (Figshare article 25883455):
  - `README.md` 10,455 B, md5 `cc5207557fd7e0034bd13ec237fe2a68` (downloaded, matches)
  - `MANIFEST.txt` 130 B, md5 `55056f802b207c173c867f8f36084741` (downloaded, matches)
  - `smhi_ifcb_annotated_images.zip` **1,297,432,203 B (1.30 GB)**,
    md5 `83300848415eef45cae4b34eae507c2a`
  - `smhi_ifcb_matlab_files.zip` **9,477,860,837 B (9.48 GB)** — raw .roi/.hdr/.adc
    + .mat; not needed for grouped splitting, do not download.

### Metadata-only route (used here, no 1.3 GB download)

Figshare's downloader supports HTTP range requests (206 Partial Content verified).
I fetched only the zip central directory (~9.5 MB) plus the 167 metadata entries
(165 TSVs + internal README/MANIFEST) via range requests: **33 MB total** in
`data/smhi/` (now gitignored). The same trick can later fetch only the PNGs of
chosen classes/samples, so even v2 training may not need the full archive.

Zip structure: 93,083 entries = 165 class folders, each with PNGs plus one
`ecotaxa_<class>.tsv`. All 165 TSVs share one header:

`img_file_name, object_id, object_date, object_time,
object_annotation_status, object_annotation_person_name,
object_annotation_category, object_aphiaid, object_annotation_hierarchy,
object_roi_number` (row 2 is an EcoTaxa `[t]/[f]` type row).

Validation of extracted TSVs:
- 92,751 data rows = exactly the PNG count; per-class row counts match PNG
  counts for all 165 classes.
- All rows `validated`; annotators Mohlin 40,120 / Skjevik 26,676 /
  Torstensson 25,368 / ifcb.u 587.
- Zero duplicate `object_id`s.
- **Sample grouping is encoded in every filename/object_id**:
  `D20221021T180312_IFCB134_00859` = sample `D20221021T180312_IFCB134`
  (date+time+instrument serial) + ROI number. All 92,751 parse; zero failures.
  This matches the iRfcb DwC-A tutorial's sample-event grouping (theirs uses the
  MATLAB files; the annotated-image filenames carry the same sample key).

### Sample statistics

- **1,617 distinct samples**; images/sample median 9, mean 57.4, max 2,954
  (heavy skew: a few bloom samples dominate). Median 3 classes per sample.
- Instruments/eras: IFCB110 = 42,982 images, all 2016 (Tångesund);
  IFCB134 = 49,769 images, 2022–2026 (RV Svea). Instrument is perfectly
  confounded with era/source, so splits must be stratified within instrument,
  or restricted to one instrument.
- Class eligibility (whole dataset): ≥30 samples & ≥300 images: **32 classes**;
  ≥20 & ≥200: 45; ≥50 & ≥300: 27. But 21 classes have a single sample and
  32 classes get >50% of images from one sample — class choice matters.
- Restricting to IFCB134 only (removes instrument shortcut): 31 classes with
  ≥30 samples & ≥150 images. Plenty for 8 known + 2 + 2 withheld.

Top classes by distinct samples (images/samples): Mesodinium_rubrum 1941/359,
Strombidium-like 2493/343, Chaetoceros_spp_chain 6200/234,
Scrippsiella_group 12682/229, Dinophyceae_smaller_than_30 10078/220,
Cryptophyta 9848/205, Prorocentrum_micans 1078/196,
Nodularia_spumigena_filament 1909/192, Octactis_speculum 642/189,
Lingulaulax_polyedra 3201/172 (but 3200/171 of that is IFCB110-2016).

### Proposed v2 split design (IFCB134-only, sample-grouped)

Known 8 (IFCB134 images/samples): Mesodinium_rubrum 918/217,
Nodularia_spumigena_filament 1909/192, Dactyliosolen_fragilissimus 1215/135,
Octactis_speculum 563/131, Aphanizomenon_flosaquae_filament 4584/129,
Snowella_Woronichinia 954/126, Skeletonema_spp 2498/106,
Heterocapsa_rotundata 1802/72.
Withheld-validation 2: Oocystis_spp 337/83, Cerataulina_pelagica 347/69.
Withheld-test 2: Pseudosolenia_calcar-avis 669/81, Chaetoceros_danicus 244/92.
(Broad catch-alls and same-species morphs excluded: no Cryptophyta,
Dinophyceae_*, Scrippsiella_group, Aphanizomenon bundle alongside filament, etc.)

Protocol:
1. Assign **whole samples** to train/val/test (e.g. 60/20/20 of samples),
   stratified by year, before touching images; a sample's images never cross
   splits, for known and withheld classes alike.
2. Cap images per class per split and cap per-sample contribution (bloom
   samples up to 2,954 images would otherwise dominate); report caps.
3. Threshold/scorer chosen on validation samples + validation-withheld classes,
   frozen, test once — same discipline as SYKE v1.
4. Report sample-clustered uncertainty (bootstrap over samples, not images).
5. Optional second axis: temporal holdout (train 2022–2024, test 2025–2026
   samples) as a deployment-realism check.

### vs current SYKE MVP

| | SYKE v1 (built) | SMHI v2 (proposed) |
|---|---|---|
| Images/classes | 63,074 / 50 | 92,751 / 165 |
| Licence | CC BY 4.0 | CC BY 4.0 |
| Sample metadata | none; sequential filenames | sample key in every filename + TSV |
| Split | image-level, hash-disjoint | whole-sample grouped |
| Claim supported | image-level generalisation | new-water-sample generalisation |
| Known macro-F1 / unknown AUROC | 0.971 / 0.841 (measured) | unknown until run; expect lower |

Recommendation: **v2 grouped evaluation, keep SYKE.** Switching entirely would
discard a finished, honest v1; keeping SYKE only leaves the headline number
vulnerable to the exact criticism raised. Publishing both, with the gap
quantified, turns the weakness into the finding. Effort: reuse pipeline;
selective PNG fetch via range requests keeps download to the chosen subset.

Blockers: none for feasibility. Caveats: sample = one IFCB run timestamp;
adjacent runs on a cruise are correlated, so grouped-by-sample is necessary but
not fully independent — year-stratification and the temporal holdout mitigate.
Class taxonomy includes morph/group classes; the proposed set avoids the worst.

Local artefacts: `data/smhi/` (gitignored): article_latest.json, versions.json,
README.md, MANIFEST.txt, zip_central_directory.json,
per_class_sample_counts.json, metadata/ (165 TSVs + internal README/MANIFEST).

## 2. Naming

Collision confirmed: `lacoscope/PlanktonScope` exists on GitHub (low-cost
fluidic microscope, created 2021, homepage planktoscope.org), and
**PlanktoScope** is a well-known open imaging platform (fairscope/PlanktoScope,
96 stars, active Dec 2026; Pollina et al. 2022). "PlanktonScope" is one letter
from PlanktoScope — rename before publishing.

GitHub repo-name search (exact-name matches, 2026-12-19) for 8 candidates:

| Candidate | Exact GitHub repos | Notes |
|---|---|---|
| **PlanktonTriage** | 0 | identify → compare → route to expert; clinical triage metaphor fits review queue |
| **PlanktonSecondLook** | 0 | "second look" = human review; memorable, plain English |
| **UnknownPlankton** | 0 | names the differentiator directly; strong hook |
| PlanktonReview | 0 | clear but generic |
| PlanktonAtlas | 0 | emphasises reference retrieval; weaker on review |
| OpenPlankton | 0 | "open-set" pun; vague alone |
| PlanktonUnseen | 0 | evocative; slightly negative |
| PlanktonLens | 0 on GitHub, but a PlanktonLens smartphone-microscope initiative exists (Cameroon, Oct 2026) — avoid |

(DriftScope checked and rejected: ≥5 exact repos. PlanktonID: no exact repo
but near-identical names exist.)

Top 3 recommendation:
1. **PlanktonTriage** — most distinctive, describes the actual workflow
   (auto-identify the familiar, route the unfamiliar to an expert), no
   collisions found.
2. **PlanktonSecondLook** — friendliest for LinkedIn/Instagram storytelling.
3. **UnknownPlankton** — best hook if leading with the open-set angle.

No files renamed yet, per instructions.
