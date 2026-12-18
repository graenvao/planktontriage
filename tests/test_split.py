import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "results/split_manifest.json").read_text())


def test_splits_hash_disjoint():
    hash_sets = {s: {i["md5"] for i in items} for s, items in MANIFEST["splits"].items()}
    names = list(hash_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (hash_sets[names[i]] & hash_sets[names[j]]), (names[i], names[j])


def test_unfamiliar_classes_never_in_train():
    known = set(MANIFEST["config"]["known"])
    train_classes = {i["class"] for i in MANIFEST["splits"]["train"]}
    assert train_classes == known
    for split in ["val_unfamiliar", "test_unfamiliar"]:
        classes = {i["class"] for i in MANIFEST["splits"][split]}
        assert not (classes & known)


def test_val_and_test_unfamiliar_classes_disjoint():
    val = {i["class"] for i in MANIFEST["splits"]["val_unfamiliar"]}
    test = {i["class"] for i in MANIFEST["splits"]["test_unfamiliar"]}
    assert not (val & test)


def test_total_within_cpu_budget():
    assert MANIFEST["total_selected"] <= 5000
