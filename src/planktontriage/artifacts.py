"""Embedding-cache fingerprints and artifact run compatibility.

A cache/artifact is only valid for the exact ordered manifest
(paths, labels, samples per split), backbone and preprocessing it was
computed from. Any mismatch is rejected, never silently reused.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_CONFIG = {
    "backbone": "ResNet18 ImageNet frozen (torchvision ResNet18_Weights.DEFAULT)",
    "image_size": 128,
    "preprocessing": "aspect-preserving white pad, bilinear resize, ImageNet mean/std",
    "embedding_dim": 512,
    "head": "multinomial logistic regression, L2=1.0, torch LBFGS",
}


def _hash(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def manifest_fingerprint(manifest: dict) -> str:
    """Hash ordered paths/labels/samples per split + config + model config.

    Order matters: permuting items with identical counts changes the
    fingerprint, because embedding rows are positional.
    """
    ordered = {
        split: [[i["path"], i["class"], i.get("sample")] for i in items]
        for split, items in sorted(manifest["splits"].items())
    }
    return _hash({"splits": ordered, "config": manifest.get("config"),
                  "model": MODEL_CONFIG})


def array_hash(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()
                          + str(a.dtype).encode()).hexdigest()


def compute_run_id(manifest: dict, head_weight: np.ndarray,
                   ref_embeddings: np.ndarray, ref_labels: np.ndarray) -> str:
    return _hash({
        "manifest_fingerprint": manifest_fingerprint(manifest),
        "head_weight": array_hash(head_weight),
        "references": array_hash(ref_embeddings),
        "reference_labels": array_hash(ref_labels),
    })[:16]


def save_embedding_cache(path: Path, embeddings: dict, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, **embeddings,
        __fingerprint__=np.array(manifest_fingerprint(manifest)))


def load_embedding_cache(path: Path, manifest: dict) -> dict:
    """Load cache or raise ValueError if stale/mismatched/unfingerprinted."""
    data = np.load(path)
    stored = str(data["__fingerprint__"]) if "__fingerprint__" in data.files else None
    expected = manifest_fingerprint(manifest)
    if stored != expected:
        raise ValueError(
            f"stale embedding cache {path}: fingerprint {stored!r} != "
            f"manifest {expected!r}; delete the cache to recompute")
    out = {}
    for split, items in manifest["splits"].items():
        arr = data[split]
        if arr.shape != (len(items), MODEL_CONFIG["embedding_dim"]):
            raise ValueError(f"cache split {split} shape {arr.shape} != "
                             f"({len(items)}, {MODEL_CONFIG['embedding_dim']})")
        out[split] = arr
    return out


def artifact_metadata(run_id: str, manifest: dict, extra: dict | None = None) -> dict:
    meta = {"run_id": run_id,
            "manifest_fingerprint": manifest_fingerprint(manifest),
            "model": MODEL_CONFIG}
    if extra:
        meta.update(extra)
    return meta


def check_compatible(*metadatas: dict) -> str:
    """All artifacts must carry the same run_id + fingerprint. Returns run_id."""
    run_ids = {m.get("run_id") for m in metadatas}
    fps = {m.get("manifest_fingerprint") for m in metadatas}
    if None in run_ids or len(run_ids) != 1:
        raise ValueError(f"artifact run_id mismatch/missing: {run_ids}")
    if None in fps or len(fps) != 1:
        raise ValueError(f"artifact manifest fingerprint mismatch/missing: {fps}")
    return run_ids.pop()
