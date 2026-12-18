"""Freeze the MVP split manifest BEFORE any model selection.

Reads results/class_selection.json (chosen classes + caps), deduplicates by
exact MD5 hash (one representative per hash), caps per class with a fixed
seed, and splits known classes train/val/test by hash group (trivially
disjoint after dedup). Unfamiliar val/test classes are never in training or
retrieval references.
"""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRACT = ROOT / "data/raw/extracted"
CONFIG = ROOT / "results/class_selection.json"
MANIFEST = ROOT / "results/split_manifest.json"
SEED = 20261218


def class_dir(name: str) -> Path:
    matches = [p for p in EXTRACT.rglob(name) if p.is_dir()]
    if len(matches) != 1:
        raise SystemExit(f"class dir {name!r}: found {len(matches)} matches {matches}")
    return matches[0]


def collect(name: str, cap: int, rng: random.Random):
    files = sorted(p for p in class_dir(name).rglob("*")
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    seen_hashes = {}
    unique = []
    for p in files:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes[h] = p
        unique.append((str(p.relative_to(EXTRACT)), h))
    rng.shuffle(unique)
    return unique[:cap], len(files), len(unique)


def main():
    config = json.loads(CONFIG.read_text())
    rng = random.Random(SEED)
    manifest = {"seed": SEED, "config": config, "splits": {}, "class_stats": {}}
    # known: 60/20/20 train/val/test
    for role in ["known", "unfamiliar_val", "unfamiliar_test"]:
        cap = config["caps"][role]
        for name in config[role]:
            items, total, unique_n = collect(name, cap, rng)
            manifest["class_stats"][name] = {"role": role, "total_files": total,
                                             "unique_hashes": unique_n, "selected": len(items)}
            if role == "known":
                n = len(items)
                n_train, n_val = int(n * 0.6), int(n * 0.2)
                parts = {"train": items[:n_train], "val_known": items[n_train:n_train + n_val],
                         "test_known": items[n_train + n_val:]}
            elif role == "unfamiliar_val":
                parts = {"val_unfamiliar": items}
            else:
                parts = {"test_unfamiliar": items}
            for split, part in parts.items():
                manifest["splits"].setdefault(split, []).extend(
                    {"path": p, "md5": h, "class": name} for p, h in part)
    # disjointness assertions
    hash_sets = {s: {i["md5"] for i in items} for s, items in manifest["splits"].items()}
    splits = list(hash_sets)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = hash_sets[splits[i]] & hash_sets[splits[j]]
            assert not overlap, f"{splits[i]} vs {splits[j]}: {len(overlap)} shared hashes"
    manifest["split_counts"] = {s: len(v) for s, v in manifest["splits"].items()}
    manifest["total_selected"] = sum(manifest["split_counts"].values())
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["split_counts"], indent=2))
    print("total", manifest["total_selected"])
    print(json.dumps(manifest["class_stats"], indent=2))


if __name__ == "__main__":
    main()
