import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "results/smhi_split_manifest.json").read_text())
SPLITS = MANIFEST["splits"]


def samples(split):
    return {i["sample"] for i in SPLITS[split]}


def test_no_sample_overlap_train_val_test():
    universes = {
        "train": samples("train"),
        "val": samples("val_known") | samples("val_unfamiliar"),
        "test": samples("test_known") | samples("test_unfamiliar"),
    }
    for a in universes:
        for b in universes:
            if a < b:
                assert not (universes[a] & universes[b]), (a, b)


def test_unfamiliar_classes_isolated_from_train():
    known = set(MANIFEST["config"]["known"])
    assert {i["class"] for i in SPLITS["train"]} == known
    assert {i["class"] for i in SPLITS["val_unfamiliar"]} == \
        set(MANIFEST["config"]["unfamiliar_val"])
    assert {i["class"] for i in SPLITS["test_unfamiliar"]} == \
        set(MANIFEST["config"]["unfamiliar_test"])
    assert not (known & set(MANIFEST["config"]["unfamiliar_val"]))
    assert not (known & set(MANIFEST["config"]["unfamiliar_test"]))


def test_caps_respected():
    for split, items in SPLITS.items():
        per_class_sample = Counter((i["class"], i["sample"]) for i in items)
        assert max(per_class_sample.values()) <= MANIFEST["per_sample_cap"]
        per_class = Counter(i["class"] for i in items)
        assert max(per_class.values()) <= MANIFEST["caps"][split]


def test_ifcb134_only_and_unique_paths():
    paths = [i["path"] for items in SPLITS.values() for i in items]
    assert len(paths) == len(set(paths))
    for items in SPLITS.values():
        for i in items:
            assert "_IFCB134_" in i["path"]
            assert i["sample"] in i["path"]


def test_rename_completeness():
    """Former name survives only in the historical naming audit."""
    offenders = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or "data" in path.parts:
            continue
        if path.suffix not in {".py", ".md", ".json", ".txt"}:
            continue
        if path.name == "smhi_and_naming_audit.md":
            continue
        if "plankton" + "scope" in path.read_text(errors="ignore").lower():
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders
