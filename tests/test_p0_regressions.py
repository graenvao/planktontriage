"""P0 regression tests (Astra review 2026-12-19). Data-independent
except the identity-audit report check, which skips without data."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from planktontriage import metrics as M
from planktontriage.artifacts import (check_compatible, load_embedding_cache,
                                      manifest_fingerprint, save_embedding_cache)


def test_auprc_ties_permutation_invariant():
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    labels = np.array([1, 1, 0, 1, 0])
    base = M.auprc(scores, labels)
    rng = np.random.default_rng(0)
    for _ in range(20):
        perm = rng.permutation(len(scores))
        assert M.auprc(scores[perm], labels[perm]) == pytest.approx(base)


def test_auprc_all_equal_is_prevalence():
    scores = np.full(6, 0.5)
    labels = np.array([1, 1, 0, 0, 0, 0])
    assert M.auprc(scores, labels) == pytest.approx(2 / 6)


def test_auprc_tie_grouped_value():
    # Threshold 0.5 group: tp=2, fp=1 -> precision 2/3 at recall 1.
    scores = np.array([0.5, 0.5, 0.5])
    labels = np.array([1, 0, 1])
    assert M.auprc(scores, labels) == pytest.approx(2 / 3)


def test_joint_bootstrap_shared_sample_multiplicity():
    # One shared sample S in both known+unfamiliar; if resampled
    # independently, AUROC/FAR would vary differently. With a single
    # union sample, every replicate is identical up to multiplicity.
    y = np.array([0, 1]); pred = np.array([0, 1])
    s_k = np.array([0.1, 0.2]); s_u = np.array([0.9])
    out = M.joint_clustered_bootstrap(
        y, pred, s_k, s_u, ["S", "S"], ["S"], threshold=0.5,
        n_classes=2, reps=50, seed=1)
    assert out["n_union_samples"] == 1
    assert out["unknown_auroc"]["ci95"] == [1.0, 1.0]
    assert out["false_accept_rate_unfamiliar"]["ci95"] == [0.0, 0.0]
    assert out["known_macro_f1"]["ci95"] == [1.0, 1.0]


def test_joint_bootstrap_deterministic_seed():
    args = (np.array([0, 1, 0, 1]), np.array([0, 1, 0, 0]),
            np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.8, 0.9]),
            ["A", "A", "B", "B"], ["A", "C"], 0.5, 2)
    a = M.joint_clustered_bootstrap(*args, reps=100, seed=7)
    b = M.joint_clustered_bootstrap(*args, reps=100, seed=7)
    assert a == b


def _manifest():
    return {"config": {"known": ["A", "B"]},
            "splits": {"train": [{"path": "A/1.png", "class": "A", "sample": "S1"},
                                 {"path": "B/2.png", "class": "B", "sample": "S2"}],
                       "test_known": [{"path": "A/3.png", "class": "A", "sample": "S3"}]}}


def test_cache_fingerprint_rejects_permuted_manifest(tmp_path):
    manifest = _manifest()
    emb = {"train": np.zeros((2, 512), dtype=np.float32),
           "test_known": np.zeros((1, 512), dtype=np.float32)}
    cache = tmp_path / "emb.npz"
    save_embedding_cache(cache, emb, manifest)
    assert load_embedding_cache(cache, manifest)["train"].shape == (2, 512)
    permuted = copy.deepcopy(manifest)
    permuted["splits"]["train"] = permuted["splits"]["train"][::-1]
    assert manifest_fingerprint(permuted) != manifest_fingerprint(manifest)
    with pytest.raises(ValueError, match="stale embedding cache"):
        load_embedding_cache(cache, permuted)


def test_cache_rejects_unfingerprinted(tmp_path):
    cache = tmp_path / "emb.npz"
    np.savez(cache, train=np.zeros((2, 512)), test_known=np.zeros((1, 512)))
    with pytest.raises(ValueError, match="stale"):
        load_embedding_cache(cache, _manifest())


def test_artifact_compatibility():
    a = {"run_id": "x", "manifest_fingerprint": "f"}
    assert check_compatible(a, dict(a)) == "x"
    with pytest.raises(ValueError):
        check_compatible(a, {"run_id": "y", "manifest_fingerprint": "f"})
    with pytest.raises(ValueError):
        check_compatible(a, {})


def test_risk_coverage_overall_and_frozen_row():
    rows = M.risk_coverage(
        unfamiliarity=np.array([0.9, 0.8, 0.1, 0.2]),
        correct=np.array([False, False, True, True]),
        is_unfamiliar=np.array([True, True, False, False]),
        review_rates=(0.0, 0.5), frozen_threshold=0.85)
    assert rows[0]["accepted_overall_accuracy"] == 0.5  # unfamiliar = errors
    frozen = rows[-1]
    assert frozen["policy"] == "frozen_threshold"
    assert frozen["reviewed"] == 1 and frozen["unfamiliar_accepted"] == 1
    assert frozen["review_yield_unfamiliar_fraction"] == 1.0
    assert rows[1]["policy"] == "review_rate_0.5"


def test_per_unfamiliar_class():
    items = [{"class": "X", "sample": "S1"}, {"class": "X", "sample": "S2"},
             {"class": "Y", "sample": "S3"}]
    out = M.per_unfamiliar_class(
        items, np.array([0.9, 0.1, 0.2]), np.array([0, 0, 1]),
        ["A", "B"], threshold=0.5, known_scores=np.array([0.0, 0.1]))
    assert out["X"]["false_accept_count"] == 1
    assert out["X"]["n_samples"] == 2
    assert out["Y"]["top_wrong_known_class"] == "B"
    assert out["_macro_false_accept_rate"] == pytest.approx(0.75)


def test_app_has_no_fallback_scorer_or_threshold():
    src = (ROOT / "app.py").read_text()
    assert "else 0.5" not in src
    assert 'else "mean_knn_distance"' not in src
    assert "check_compatible" in src
    assert "Same-class Hit@3" in src
    assert "Recall@3" not in src


def test_identity_audit_report_clean():
    report = ROOT / "results/smhi_identity_audit.json"
    if not report.exists():
        pytest.skip("identity audit not run")
    data = json.loads(report.read_text())
    assert data["cross_split_file_duplicates"] == {}
    assert data["cross_split_pixel_duplicates"] == {}
    assert data["images_audited"] == data["unique_file_sha256"]
