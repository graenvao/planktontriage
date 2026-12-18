"""Cross-split image identity audit for SMHI v2 selected images.

File SHA256 + decoded-pixel SHA256 (mode, size, raw bytes) for every
manifest image; any exact duplicate spanning splits is reported.
Also asserts filename <-> metadata object_id correspondence:
img_file_name stem must equal object_id, and every manifest path must
appear in its class TSV with matching sample key.
"""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "results/smhi_split_manifest.json").read_text())
IMAGES = ROOT / "data/smhi/images"
METADATA = ROOT / "data/smhi/metadata"


def main():
    # filename/object_id correspondence from class TSVs
    tsv_index = {}
    for cls in {i["class"] for items in MANIFEST["splits"].values() for i in items}:
        tsvs = list((METADATA / cls).glob("*.tsv"))
        assert len(tsvs) == 1, (cls, tsvs)
        with open(tsvs[0], newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))[1:]
        for r in rows:
            assert Path(r["img_file_name"]).stem == r["object_id"], r
            tsv_index[f"{cls}/{r['img_file_name']}"] = r["object_id"]

    file_hashes, pixel_hashes = defaultdict(list), defaultdict(list)
    n = 0
    for split, items in MANIFEST["splits"].items():
        for item in items:
            path = IMAGES / item["path"]
            assert item["path"] in tsv_index, item["path"]
            object_id = tsv_index[item["path"]]
            assert object_id.rsplit("_", 1)[0] == item["sample"], (item, object_id)
            raw = path.read_bytes()
            file_hashes[hashlib.sha256(raw).hexdigest()].append((split, item["path"]))
            with Image.open(path) as im:
                im.load()
                pixel = hashlib.sha256(
                    f"{im.mode}|{im.size}|".encode() + im.tobytes()).hexdigest()
            pixel_hashes[pixel].append((split, item["path"]))
            n += 1

    def cross_split(hashes):
        return {h: v for h, v in hashes.items()
                if len({s for s, _ in v}) > 1}

    def any_dup(hashes):
        return {h: v for h, v in hashes.items() if len(v) > 1}

    report = {
        "images_audited": n,
        "unique_file_sha256": len(file_hashes),
        "unique_pixel_sha256": len(pixel_hashes),
        "cross_split_file_duplicates": cross_split(file_hashes),
        "cross_split_pixel_duplicates": cross_split(pixel_hashes),
        "within_split_file_duplicates": any_dup(file_hashes),
        "within_split_pixel_duplicates": any_dup(pixel_hashes),
        "filename_object_id_correspondence": "asserted for all manifest paths",
    }
    (ROOT / "results/smhi_identity_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: (len(v) if isinstance(v, dict) else v)
                      for k, v in report.items()}, indent=2))
    assert not report["cross_split_file_duplicates"]
    assert not report["cross_split_pixel_duplicates"]


if __name__ == "__main__":
    main()
