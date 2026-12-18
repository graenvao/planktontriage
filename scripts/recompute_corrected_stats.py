"""Recompute corrected statistics from FROZEN embeddings/head/references.

No retraining, no threshold/scorer reselection on test: the frozen
scorer+threshold from the original validation selection are read from
the existing results and verified to reproduce from validation scores.
Corrections (Astra P0, 2026-12-19): tie-grouped AUPRC, joint
sample-clustered bootstrap (SMHI), per-unfamiliar-class breakdowns,
risk-coverage with overall accepted accuracy + frozen-threshold row,
artifact run IDs / cache fingerprints.

Existing unfingerprinted embedding caches are stamped only after the
frozen head reproduces the original validation scorer/threshold and
test headline metrics from them; future loads reject mismatches.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from planktontriage import metrics as M
from planktontriage.artifacts import (artifact_metadata, check_compatible,
                                      compute_run_id, load_embedding_cache,
                                      manifest_fingerprint, save_embedding_cache)
from planktontriage.model import LogisticHead, cosine_topk, l2_normalise, unfamiliarity_scores

BENCHMARKS = [
    {"name": "syke_v1", "manifest": "results/split_manifest.json",
     "results": "results/heldout_results.json",
     "cache": "data/processed/embeddings.npz",
     "head": "models/logistic_head.npz", "refs": "models/references.npz",
     "bootstrap": False},
    {"name": "smhi_v2", "manifest": "results/smhi_split_manifest.json",
     "results": "results/smhi_heldout_results.json",
     "cache": "data/processed/smhi_embeddings.npz",
     "head": "models/smhi_logistic_head.npz", "refs": "models/smhi_references.npz",
     "bootstrap": True},
]
SCORERS = ["neg_max_softmax", "nn_distance", "mean_knn_distance"]


def process(cfg):
    manifest = json.loads((ROOT / cfg["manifest"]).read_text())
    results = json.loads((ROOT / cfg["results"]).read_text())
    known = manifest["config"]["known"]
    class_to_idx = {c: i for i, c in enumerate(known)}
    cache_path = ROOT / cfg["cache"]
    try:
        emb = load_embedding_cache(cache_path, manifest)
        cache_state = "fingerprinted"
    except ValueError:
        raw = np.load(cache_path)
        emb = {k: raw[k] for k in manifest["splits"]}
        for split, items in manifest["splits"].items():
            assert emb[split].shape == (len(items), 512), (split, emb[split].shape)
        cache_state = "legacy-unfingerprinted (stamped after reproduction check)"
    head = LogisticHead.load(ROOT / cfg["head"])
    refs = np.load(ROOT / cfg["refs"], allow_pickle=False)
    ref_norm = l2_normalise(refs["embeddings"])
    assert [str(c) for c in refs["classes"]] == known
    assert np.array_equal(refs["embeddings"], emb["train"]), "references != train embeddings"

    def analyse(split):
        probs = head.predict_proba(emb[split])
        return probs, unfamiliarity_scores(probs, l2_normalise(emb[split]), ref_norm)

    def labels(split):
        return np.array([class_to_idx[i["class"]] for i in manifest["splits"][split]])

    # Verify frozen scorer/threshold reproduce from validation only.
    _, svk = analyse("val_known")
    _, svu = analyse("val_unfamiliar")
    val_auroc = {n: M.auroc(np.concatenate([svk[n], svu[n]]),
                            np.array([0] * len(svk[n]) + [1] * len(svu[n])))
                 for n in SCORERS}
    chosen = results["validation"]["chosen_scorer"]
    threshold = results["validation"]["threshold"]
    assert max(val_auroc, key=val_auroc.get) == chosen, (val_auroc, chosen)
    assert abs(M.select_threshold(svk[chosen], svu[chosen]) - threshold) < 1e-12
    for n in SCORERS:
        assert abs(val_auroc[n] - results["validation"]["auroc_by_scorer"][n]) < 1e-9

    probs_tk, stk = analyse("test_known")
    probs_tu, stu = analyse("test_unfamiliar")
    y_test, pred_test = labels("test_known"), probs_tk.argmax(1)
    # Headline reproduction (pre-correction definitions unchanged here).
    assert abs(M.macro_f1(y_test, pred_test, len(known))
               - results["test"]["known_macro_f1"]) < 1e-9
    s_test = np.concatenate([stk[chosen], stu[chosen]])
    lab_test = np.array([0] * len(stk[chosen]) + [1] * len(stu[chosen]))
    assert abs(M.auroc(s_test, lab_test) - results["test"]["unknown_auroc"]) < 1e-9

    run_id = compute_run_id(manifest, head.weight, refs["embeddings"], refs["labels"])
    meta = artifact_metadata(run_id, manifest, {
        "benchmark": cfg["name"], "chosen_scorer": chosen, "threshold": threshold,
        "known_classes": known})
    check_compatible(meta, meta)

    # Stamp cache + artifacts with run compatibility metadata.
    save_embedding_cache(cache_path, emb, manifest)
    head.save(ROOT / cfg["head"], metadata=meta)
    np.savez_compressed(ROOT / cfg["refs"], embeddings=refs["embeddings"],
                        labels=refs["labels"], paths=refs["paths"],
                        classes=refs["classes"],
                        metadata_json=np.array(json.dumps(meta)))

    correct = np.concatenate([pred_test == y_test,
                              np.zeros(len(stu[chosen]), dtype=bool)])
    results["artifact"] = {**meta, "cache_state_before_stamp": cache_state}
    results["test"]["unknown_auprc"] = M.auprc(s_test, lab_test)
    results["test"]["unknown_auprc_definition"] = "tie-grouped average precision"
    results["test"]["risk_coverage"] = M.risk_coverage(
        s_test, correct, lab_test.astype(bool), frozen_threshold=threshold)
    results["per_unfamiliar_class"] = {
        "validation": M.per_unfamiliar_class(
            manifest["splits"]["val_unfamiliar"], svu[chosen],
            analyse("val_unfamiliar")[0].argmax(1), known, threshold, svk[chosen]),
        "test": M.per_unfamiliar_class(
            manifest["splits"]["test_unfamiliar"], stu[chosen],
            probs_tu.argmax(1), known, threshold, stk[chosen]),
    }
    if cfg["bootstrap"]:
        results["sample_clustered_bootstrap"] = M.joint_clustered_bootstrap(
            y_test, pred_test, stk[chosen], stu[chosen],
            [i["sample"] for i in manifest["splits"]["test_known"]],
            [i["sample"] for i in manifest["splits"]["test_unfamiliar"]],
            threshold, len(known))
    (ROOT / cfg["results"]).write_text(json.dumps(results, indent=2))
    print(cfg["name"], "run_id", run_id, "auprc", results["test"]["unknown_auprc"])
    print(json.dumps(results["per_unfamiliar_class"], indent=2))
    if cfg["bootstrap"]:
        print(json.dumps(results["sample_clustered_bootstrap"], indent=2))
    return results


if __name__ == "__main__":
    for cfg in BENCHMARKS:
        process(cfg)
