"""SMHI v2: embed, train logistic head, select threshold on validation,
evaluate test once. Protocol frozen in results/smhi_evaluation_protocol.md.

Same model family as SYKE v1 for comparability. Retrieval references =
train split only. Scorer + threshold chosen on val_known vs
val_unfamiliar, frozen, test evaluated once. Uncertainty by
sample-clustered bootstrap over test samples.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from planktontriage import metrics as M
from planktontriage.artifacts import (artifact_metadata, compute_run_id,
                                      load_embedding_cache, save_embedding_cache)
from planktontriage.model import (Embedder, LogisticHead, cosine_topk,
                                  l2_normalise, time_single_inference,
                                  unfamiliarity_scores)

IMAGES_DIR = ROOT / "data/smhi/images"
IMAGES = IMAGES_DIR
MANIFEST = json.loads((ROOT / "results/smhi_split_manifest.json").read_text())
KNOWN = MANIFEST["config"]["known"]
CLASS_TO_IDX = {c: i for i, c in enumerate(KNOWN)}
EMB_CACHE = ROOT / "data/processed/smhi_embeddings.npz"
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261219


def split_items(name):
    return MANIFEST["splits"][name]


def embed_all(embedder):
    if EMB_CACHE.exists():
        return load_embedding_cache(EMB_CACHE, MANIFEST)  # rejects stale cache
    out = {}
    for split in MANIFEST["splits"]:
        items = split_items(split)
        t0 = time.perf_counter()
        out[split] = embedder.embed_paths([IMAGES_DIR / i["path"] for i in items])
        print(split, out[split].shape, f"{time.perf_counter()-t0:.1f}s", flush=True)
    save_embedding_cache(EMB_CACHE, out, MANIFEST)
    return out


def labels(split):
    return np.array([CLASS_TO_IDX[i["class"]] for i in split_items(split)])


def main():
    embedder = Embedder()
    emb = embed_all(embedder)
    y_train = labels("train")
    head = LogisticHead(n_classes=len(KNOWN), l2=1.0).fit(emb["train"], y_train)
    ref_norm = l2_normalise(emb["train"])
    ref_labels = y_train

    def analyse(split):
        probs = head.predict_proba(emb[split])
        scores = unfamiliarity_scores(probs, l2_normalise(emb[split]), ref_norm)
        return probs, scores

    # --- validation: scorer + threshold selection (only place this happens)
    probs_vk, scores_vk = analyse("val_known")
    probs_vu, scores_vu = analyse("val_unfamiliar")
    scorer_names = ["neg_max_softmax", "nn_distance", "mean_knn_distance"]
    val_auroc = {}
    for name in scorer_names:
        s = np.concatenate([scores_vk[name], scores_vu[name]])
        lab = np.array([0] * len(scores_vk[name]) + [1] * len(scores_vu[name]))
        val_auroc[name] = M.auroc(s, lab)
    chosen = max(val_auroc, key=val_auroc.get)
    threshold = M.select_threshold(scores_vk[chosen], scores_vu[chosen])
    print("validation AUROC by scorer:", val_auroc)
    print("chosen scorer:", chosen, "threshold:", threshold)
    run_id = compute_run_id(MANIFEST, head.weight, emb["train"], ref_labels)
    meta = artifact_metadata(run_id, MANIFEST, {"benchmark": "smhi_v2",
        "chosen_scorer": chosen, "threshold": threshold, "known_classes": KNOWN})
    head.save(ROOT / "models/smhi_logistic_head.npz", metadata=meta)
    np.savez_compressed(ROOT / "models/smhi_references.npz", embeddings=emb["train"],
        labels=ref_labels, paths=np.array([i["path"] for i in split_items("train")]),
        classes=np.array(KNOWN), metadata_json=np.array(json.dumps(meta)))

    # --- test: evaluated once, frozen scorer/threshold
    probs_tk, scores_tk = analyse("test_known")
    probs_tu, scores_tu = analyse("test_unfamiliar")
    y_test = labels("test_known")
    pred_test = probs_tk.argmax(axis=1)
    idx, _ = cosine_topk(l2_normalise(emb["test_known"]), ref_norm, k=3)
    retrieved_labels = ref_labels[idx]
    s_test = np.concatenate([scores_tk[chosen], scores_tu[chosen]])
    lab_test = np.array([0] * len(scores_tk[chosen]) + [1] * len(scores_tu[chosen]))
    correct = np.concatenate([pred_test == y_test,
                              np.zeros(len(scores_tu[chosen]), dtype=bool)])
    rc = M.risk_coverage(s_test, correct, lab_test.astype(bool), frozen_threshold=threshold)

    wrong = np.where(pred_test != y_test)[0]
    wrong_sorted = wrong[np.argsort(-probs_tk[wrong].max(axis=1))][:10]
    accepted_unfamiliar = np.where(scores_tu[chosen] < threshold)[0]
    flagged_unfamiliar = np.where(scores_tu[chosen] >= threshold)[0]
    failures = {
        "confident_wrong_known": [
            {"path": split_items("test_known")[i]["path"],
             "sample": split_items("test_known")[i]["sample"],
             "true": KNOWN[y_test[i]], "predicted": KNOWN[pred_test[i]],
             "score": float(probs_tk[i].max())} for i in wrong_sorted],
        "accepted_unfamiliar_count": int(len(accepted_unfamiliar)),
        "accepted_unfamiliar_examples": [
            {"path": split_items("test_unfamiliar")[i]["path"],
             "sample": split_items("test_unfamiliar")[i]["sample"],
             "true": split_items("test_unfamiliar")[i]["class"],
             "predicted": KNOWN[int(probs_tu[i].argmax())],
             "unfamiliarity": float(scores_tu[chosen][i])}
            for i in accepted_unfamiliar[:10]],
        "flagged_unfamiliar_examples": [
            {"path": split_items("test_unfamiliar")[i]["path"],
             "sample": split_items("test_unfamiliar")[i]["sample"],
             "true": split_items("test_unfamiliar")[i]["class"],
             "predicted": KNOWN[int(probs_tu[i].argmax())],
             "unfamiliarity": float(scores_tu[chosen][i])}
            for i in flagged_unfamiliar[:10]],
    }

    bootstrap = M.joint_clustered_bootstrap(
        y_test, pred_test, scores_tk[chosen], scores_tu[chosen],
        [i["sample"] for i in split_items("test_known")],
        [i["sample"] for i in split_items("test_unfamiliar")], threshold,
        len(KNOWN), reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)

    sample_path = IMAGES / split_items("test_known")[0]["path"]
    with Image.open(sample_path) as im:
        latency = time_single_inference(embedder, head, im.copy())

    results = {
        "dataset": MANIFEST["dataset"], "doi": MANIFEST["doi"],
        "split_unit": "whole water sample (IFCB134 only)",
        "known_classes": KNOWN,
        "unfamiliar_val_classes": MANIFEST["config"]["unfamiliar_val"],
        "unfamiliar_test_classes": MANIFEST["config"]["unfamiliar_test"],
        "split_counts": MANIFEST["split_counts"],
        "split_sample_counts": MANIFEST["split_sample_counts"],
        "validation": {
            "auroc_by_scorer": val_auroc,
            "chosen_scorer": chosen,
            "threshold": threshold,
            "known_macro_f1": M.macro_f1(labels("val_known"), probs_vk.argmax(1), len(KNOWN)),
        },
        "test": {
            "known_macro_f1": M.macro_f1(y_test, pred_test, len(KNOWN)),
            "known_balanced_accuracy": M.balanced_accuracy(y_test, pred_test, len(KNOWN)),
            "known_accuracy": float(np.mean(pred_test == y_test)),
            "per_class_recall": {KNOWN[i]: r for i, r in
                                 enumerate(M.per_class_recall(y_test, pred_test, len(KNOWN)))},
            "per_class_test_images": {KNOWN[i]: int(np.sum(y_test == i))
                                      for i in range(len(KNOWN))},
            "retrieval_recall_at_3": M.recall_at_k(retrieved_labels, y_test, k=3),
            "unknown_auroc": M.auroc(s_test, lab_test),
            "unknown_auprc": M.auprc(s_test, lab_test),
            "false_accept_rate_unfamiliar": float(np.mean(scores_tu[chosen] < threshold)),
            "false_reject_rate_known": float(np.mean(scores_tk[chosen] >= threshold)),
            "risk_coverage": rc,
        },
        "sample_clustered_bootstrap": bootstrap,
        "failures": failures,
        "latency_median_s_single_image": latency,
        "model": {"backbone": "ResNet18 ImageNet frozen",
                  "head": "multinomial logistic regression",
                  "image_size": 128, "embedding_dim": 512},
    }
    results["artifact"] = meta
    results["test"]["unknown_auprc_definition"] = "tie-grouped average precision"
    results["per_unfamiliar_class"] = {
        "validation": M.per_unfamiliar_class(split_items("val_unfamiliar"),
            scores_vu[chosen], probs_vu.argmax(1), KNOWN, threshold, scores_vk[chosen]),
        "test": M.per_unfamiliar_class(split_items("test_unfamiliar"),
            scores_tu[chosen], probs_tu.argmax(1), KNOWN, threshold, scores_tk[chosen])}
    (ROOT / "results/smhi_heldout_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["validation"], indent=2))
    print(json.dumps(results["test"], indent=2))
    print(json.dumps(bootstrap, indent=2))
    print("latency median s:", latency)


if __name__ == "__main__":
    main()
