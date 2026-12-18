"""Freeze the SMHI v2 sample-grouped split manifest BEFORE any modelling.

Design (from results/smhi_and_naming_audit.md):
- SMHI IFCB Plankton Image Reference Library v7, CC BY 4.0,
  DOI 10.17044/SCILIFELAB.25883455. Metadata TSVs in data/smhi/metadata/.
- IFCB134 only (2022-2026, RV Svea): instrument is perfectly confounded
  with era/source in the full library, so IFCB110/2016 is excluded.
- Whole water samples are assigned 60/20/20 to train/val/test, stratified
  by year, with ONE global assignment: a sample id appears in exactly one
  split across all classes, known and withheld alike.
- Known classes contribute train/val/test images from their samples in each
  split. Withheld-validation classes contribute only from val samples;
  withheld-test classes only from test samples. Their images in other
  splits are unused, so unfamiliar classes never enter training or the
  retrieval reference set.
- Caps: at most PER_SAMPLE_CAP images per class per sample, and per-class
  split caps matching the SYKE v1 budget (270/90/90 known, 250 unfamiliar).
  Selection is round-robin across samples to maximise sample diversity.
"""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/smhi/metadata"
MANIFEST = ROOT / "results/smhi_split_manifest.json"
SEED = 20261219
PER_SAMPLE_CAP = 10
CAPS = {"train": 270, "val_known": 90, "test_known": 90,
        "val_unfamiliar": 250, "test_unfamiliar": 250}

KNOWN = ["Mesodinium_rubrum", "Nodularia_spumigena_filament",
         "Dactyliosolen_fragilissimus", "Octactis_speculum",
         "Aphanizomenon_flosaquae_filament", "Snowella_Woronichinia",
         "Skeletonema_spp", "Heterocapsa_rotundata"]
UNFAMILIAR_VAL = ["Oocystis_spp", "Cerataulina_pelagica"]
UNFAMILIAR_TEST = ["Pseudosolenia_calcar-avis", "Chaetoceros_danicus"]

SAMPLE_RE = re.compile(r"^(D(\d{4})\d{4}T\d{6}_IFCB134)_\d+$")


def load_class(cls: str):
    """Return {sample_id: [img_file_name, ...]} for IFCB134 images of a class."""
    tsvs = list((METADATA / cls).glob("*.tsv"))
    assert len(tsvs) == 1, (cls, tsvs)
    by_sample = defaultdict(list)
    with open(tsvs[0], newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))[1:]  # skip EcoTaxa type row
    for r in rows:
        m = SAMPLE_RE.match(r["object_id"])
        if m:
            by_sample[m.group(1)].append(r["img_file_name"])
    for files in by_sample.values():
        files.sort()
    return dict(by_sample)


def assign_samples(sample_ids, rng: random.Random):
    """60/20/20 whole-sample assignment, stratified by year."""
    by_year = defaultdict(list)
    for sid in sample_ids:
        by_year[sid[1:5]].append(sid)
    assignment = {}
    for year, ids in sorted(by_year.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_train = round(n * 0.6)
        n_val = round(n * 0.2)
        for sid in ids[:n_train]:
            assignment[sid] = "train"
        for sid in ids[n_train:n_train + n_val]:
            assignment[sid] = "val"
        for sid in ids[n_train + n_val:]:
            assignment[sid] = "test"
    return assignment


def select_images(by_sample, sample_ids, cap, rng: random.Random):
    """Round-robin across samples; <=PER_SAMPLE_CAP per sample; <=cap total."""
    pools = {}
    for sid in sample_ids:
        files = list(by_sample[sid])
        rng.shuffle(files)
        pools[sid] = files[:PER_SAMPLE_CAP]
    order = list(sample_ids)
    rng.shuffle(order)
    chosen = []
    depth = 0
    while len(chosen) < cap:
        progressed = False
        for sid in order:
            if depth < len(pools[sid]) and len(chosen) < cap:
                chosen.append({"file": pools[sid][depth], "sample": sid})
                progressed = True
        if not progressed:
            break
        depth += 1
    return chosen


def main():
    rng = random.Random(SEED)
    roles = {**{c: "known" for c in KNOWN},
             **{c: "unfamiliar_val" for c in UNFAMILIAR_VAL},
             **{c: "unfamiliar_test" for c in UNFAMILIAR_TEST}}
    class_samples = {cls: load_class(cls) for cls in roles}

    pool = sorted({sid for by_sample in class_samples.values() for sid in by_sample})
    assignment = assign_samples(pool, rng)

    splits = {s: [] for s in CAPS}
    class_stats = {}
    for cls, role in roles.items():
        by_sample = class_samples[cls]
        stats = {"role": role,
                 "ifcb134_images": sum(len(v) for v in by_sample.values()),
                 "ifcb134_samples": len(by_sample), "selected": {}}
        if role == "known":
            targets = [("train", "train"), ("val", "val_known"), ("test", "test_known")]
        elif role == "unfamiliar_val":
            targets = [("val", "val_unfamiliar")]
        else:
            targets = [("test", "test_unfamiliar")]
        for assign_key, split in targets:
            sids = [s for s in by_sample if assignment[s] == assign_key]
            chosen = select_images(by_sample, sids, CAPS[split], rng)
            for item in chosen:
                item = {"path": f"{cls}/{item['file']}", "class": cls,
                        "sample": item["sample"], "year": item["sample"][1:5]}
                splits[split].append(item)
            stats["selected"][split] = {
                "images": len(chosen),
                "samples": len({i["sample"] for i in chosen}),
                "available_samples": len(sids),
            }
        class_stats[cls] = stats

    # --- assertions: the grouped-split guarantees
    sample_sets = {s: {i["sample"] for i in items} for s, items in splits.items()}
    # train/val/test sample universes must be pairwise disjoint
    universes = {"train": sample_sets["train"],
                 "val": sample_sets["val_known"] | sample_sets["val_unfamiliar"],
                 "test": sample_sets["test_known"] | sample_sets["test_unfamiliar"]}
    for a in universes:
        for b in universes:
            if a < b:
                assert not (universes[a] & universes[b]), (a, b)
    train_classes = {i["class"] for i in splits["train"]}
    assert train_classes == set(KNOWN), train_classes
    for split, expected in [("val_unfamiliar", set(UNFAMILIAR_VAL)),
                            ("test_unfamiliar", set(UNFAMILIAR_TEST))]:
        assert {i["class"] for i in splits[split]} == expected
    paths = [i["path"] for items in splits.values() for i in items]
    assert len(paths) == len(set(paths)), "duplicate image selected"
    for split, items in splits.items():
        per_class_sample = Counter((i["class"], i["sample"]) for i in items)
        assert max(per_class_sample.values()) <= PER_SAMPLE_CAP
        per_class = Counter(i["class"] for i in items)
        assert max(per_class.values()) <= CAPS[split]

    manifest = {
        "seed": SEED,
        "dataset": "SMHI IFCB Plankton Image Reference Library v7",
        "doi": "10.17044/SCILIFELAB.25883455",
        "licence": "CC BY 4.0",
        "instrument": "IFCB134 only (2022-2026)",
        "assignment": "whole water samples 60/20/20, stratified by year, "
                      "one global assignment across all classes",
        "per_sample_cap": PER_SAMPLE_CAP,
        "caps": CAPS,
        "config": {"known": KNOWN, "unfamiliar_val": UNFAMILIAR_VAL,
                   "unfamiliar_test": UNFAMILIAR_TEST},
        "sample_pool": len(pool),
        "sample_assignment_counts": dict(Counter(assignment.values())),
        "split_counts": {s: len(v) for s, v in splits.items()},
        "split_sample_counts": {s: len(v) for s, v in sample_sets.items()},
        "class_stats": class_stats,
        "splits": splits,
    }
    manifest["total_selected"] = sum(manifest["split_counts"].values())
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in
                      ["sample_pool", "sample_assignment_counts", "split_counts",
                       "split_sample_counts", "total_selected"]}, indent=2))
    for cls, st in class_stats.items():
        print(cls, st["role"], st["selected"])


if __name__ == "__main__":
    main()
