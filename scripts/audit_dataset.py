"""Inventory the extracted SYKE dataset: classes, counts, dims, duplicates."""
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/raw/phytoplankton_labeled.zip"
OUT = ROOT / "results/data_audit.json"
EXTRACT = ROOT / "data/raw/extracted"


def main():
    if not EXTRACT.exists():
        with zipfile.ZipFile(ZIP) as zf:
            zf.extractall(EXTRACT)
    files = [p for p in EXTRACT.rglob("*") if p.is_file()]
    print(f"extracted files: {len(files)}")
    for p in files[:5]:
        print(" ", p.relative_to(EXTRACT))
    images = [p for p in files if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}]
    print(f"images: {len(images)}")
    # class = parent folder name
    by_class = defaultdict(list)
    for p in images:
        by_class[p.parent.name].append(p)
    print(f"classes: {len(by_class)}")
    for name in sorted(by_class):
        print(f"  {name}: {len(by_class[name])}")

    hashes = {}
    dims = Counter()
    modes = Counter()
    name_patterns = Counter()
    for p in images:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        hashes.setdefault(h, []).append(str(p.relative_to(EXTRACT)))
        with Image.open(p) as im:
            dims[im.size] += 1
            modes[im.mode] += 1
        # filename pattern: replace digit runs
        name_patterns[re.sub(r"\d+", "#", p.name)] += 1
    dup_groups = {h: v for h, v in hashes.items() if len(v) > 1}
    cross_class = {h: v for h, v in dup_groups.items()
                   if len({Path(x).parent.name for x in v}) > 1}
    audit = {
        "total_images": len(images),
        "n_classes": len(by_class),
        "class_counts": {k: len(v) for k, v in sorted(by_class.items())},
        "unique_hashes": len(hashes),
        "duplicate_groups": len(dup_groups),
        "duplicate_images_extra": sum(len(v) - 1 for v in dup_groups.values()),
        "cross_class_duplicate_groups": len(cross_class),
        "cross_class_examples": list(cross_class.values())[:10],
        "dimension_top20": [[list(k), v] for k, v in dims.most_common(20)],
        "n_distinct_dimensions": len(dims),
        "modes": dict(modes),
        "filename_patterns_top10": name_patterns.most_common(10),
        "sample_filenames": [p.name for p in images[:10]],
    }
    OUT.write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: audit[k] for k in
                      ["total_images", "n_classes", "unique_hashes", "duplicate_groups",
                       "duplicate_images_extra", "cross_class_duplicate_groups",
                       "n_distinct_dimensions", "modes"]}, indent=2))
    print("dims top:", dims.most_common(5))
    print("patterns:", name_patterns.most_common(5))
    print("samples:", audit["sample_filenames"])


if __name__ == "__main__":
    main()
